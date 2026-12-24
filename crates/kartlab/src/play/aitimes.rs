//! The best lap of the AI on each circuit, for the menu. Each one is a few laps of simulation,
//! so another thread drives them and the menu asks how it is going.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::SystemTime;

use kart_core::timetrial::Signature;
use kart_core::track::Track;
use kart_train::run::RunPaths;

use super::rival::{self, Stop};
use super::{goals, pilots};
use crate::paths::Paths;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Answer {
    /// Still driving.
    Pending,
    Lap {
        /// Its best one (s).
        time: f64,
        /// It does the turbos of the goals, so they can be done there.
        turbos: bool,
    },
    /// No AI drives it without leaving the road: where the one that races stops, if there is
    /// one.
    Lost(Option<Stop>),
}

/// A circuit and who drives it: the AI that races on any circuit and those that have learned
/// this one. With another version of any of them it is another question.
#[derive(PartialEq)]
struct Question {
    track: Signature,
    usual: Option<(PathBuf, Option<SystemTime>)>,
    learned: Option<SystemTime>,
}

struct Job {
    index: usize,
    paths: Paths,
    track: Arc<Track>,
    usual: Option<RunPaths>,
}

fn changed(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

/// The way to the thread that drives, and back.
type Worker = (Sender<Job>, Receiver<(usize, Answer)>);

/// Every circuit asked about in this session. Nothing is worked out twice.
#[derive(Default)]
pub struct AiTimes {
    asked: Vec<(Question, Answer)>,
    /// `None` until the first question.
    worker: Option<Worker>,
}

impl AiTimes {
    /// Ask for the best lap on `track` of the AI to beat there, as [`rival::find`] finds it.
    /// What it returns is for [`AiTimes::answer`]; `None` if there is no AI at all.
    pub fn ask(
        &mut self,
        paths: &Paths,
        track: &Arc<Track>,
        usual: Option<&RunPaths>,
    ) -> Option<usize> {
        let question = Question {
            track: Signature::of(track),
            usual: usual.map(|run| (run.root.clone(), changed(&run.best_model()))),
            learned: changed(&pilots::folder(paths, track)),
        };
        if question.usual.is_none() && question.learned.is_none() {
            return None;
        }
        if let Some(index) = self.asked.iter().position(|(asked, _)| *asked == question) {
            return Some(index);
        }
        let index = self.asked.len();
        self.asked.push((question, Answer::Pending));
        let (jobs, _) = self.worker.get_or_insert_with(start);
        let job = Job {
            index,
            paths: paths.clone(),
            track: Arc::clone(track),
            usual: usual.cloned(),
        };
        if jobs.send(job).is_err() {
            self.asked[index].1 = Answer::Lost(None);
        }
        Some(index)
    }

    pub fn answer(&mut self, index: usize) -> Answer {
        if let Some((_, answers)) = &self.worker {
            for (index, answer) in answers.try_iter() {
                self.asked[index].1 = answer;
            }
        }
        self.asked[index].1
    }

    /// Wait for everything asked: without a player, a frame cannot depend on the clock.
    pub fn wait(&mut self) {
        let Some((_, answers)) = &self.worker else {
            return;
        };
        while self.asked.iter().any(|(_, a)| *a == Answer::Pending) {
            let Ok((index, answer)) = answers.recv() else {
                return;
            };
            self.asked[index].1 = answer;
        }
    }
}

/// The thread that drives. It ends when the menu does.
fn start() -> Worker {
    let (jobs, todo) = channel::<Job>();
    let (done, answers) = channel();
    std::thread::spawn(move || {
        for job in todo {
            let usual = job.usual.as_ref();
            let answer = match rival::find(&job.paths, &job.track, usual) {
                Some((_, laps)) => Answer::Lap {
                    time: laps.best().lap_time,
                    turbos: laps.turbos >= goals::TURBOS,
                },
                None => Answer::Lost(usual.and_then(|run| rival::stop(run, &job.track))),
            };
            if done.send((job.index, answer)).is_err() {
                return;
            }
        }
    });
    (jobs, answers)
}
