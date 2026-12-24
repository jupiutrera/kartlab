//! The duel: an AI that knows nothing starts to learn the circuit at the same time as the player
//! starts to race on it. On every lap it is one generation further on, and it has to be beaten
//! again.
//!
//! The training is a real one, in its own process, and it is over long before the race: its
//! generations wait here for their lap. After the last one comes the best AI there already was.
//! With the same circuit they are always the same ones, so how far a player gets can be compared.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime};

use kart_core::env::EnvConfig;
use kart_core::io::write_atomic;
use kart_core::kart::DT;
use kart_core::timetrial::Record;
use kart_core::track::Track;
use kart_train::config::TrainConfig;
use kart_train::run::RunPaths;
use serde_json::{Value, json};

use super::drivers::{Event, PolicyDriver, Version};
use super::pilots::{self, Circuit, Plan, Trainer};
use super::rival::{self, LapRecorder};
use super::training::{Folders, TrainingJob};
use super::versions::load_best_version;
use crate::paths::Paths;

/// Laps the player can lose.
pub const LIVES: u32 = 3;
/// Steps of the training of a duel: some twenty seconds.
pub const TOTAL_STEPS: u64 = 1_000_000;
/// A generation races only if it is this much faster than the one before (s).
const STRIDE: f64 = 0.3;
/// Karts of the first generation: the ones that do not know how to drive yet.
const BEGINNERS: usize = 4;
/// Up to these steps an AI that leaves the road is one of them.
const BEGINNER_STEPS: u64 = 64_000;
/// Where the beginners start, to the left of the player (m).
const BEGINNER_SIDES: [f64; BEGINNERS] = [2.0, -2.0, 3.6, -3.6];
/// An AI drives this many laps from the line without leaving the road to be raced against.
const CLEAN_LAPS: usize = 3;
/// It has the laps at this average speed to do it (m/s).
const SLOWEST: f64 = 6.0;
const LOOK_EVERY: Duration = Duration::from_millis(50);
/// When the player gets to a place on the first lap: what the start costs (s), and the speed
/// from there (m/s).
const PLAYER_OFF: f64 = 2.0;
const PLAYER_SPEED: f64 = 23.0;
/// A beginner ends this long before the player gets there (s).
const SEEN_FOR: f64 = 1.2;
pub const BUSY: &str = "Ya hay un entrenamiento en marcha";

/// How long it takes to practise some steps at the wheel: `9 min`, `2,8 h`, `222 h`.
pub fn practice(steps: u64) -> String {
    let minutes = steps as f64 * EnvConfig::default().action_repeat as f64 * DT / 60.0;
    if minutes < 60.0 {
        format!("{minutes:.0} min")
    } else if minutes < 600.0 {
        format!("{:.1} h", minutes / 60.0).replace('.', ",")
    } else {
        format!("{:.0} h", minutes / 60.0)
    }
}

/// The AI after some training, and what it does on the circuit.
#[derive(Clone, Debug)]
pub struct Generation {
    pub steps: u64,
    /// Its best flying lap or, if it is a beginner, how it left the road.
    pub drive: Record,
    pub beginner: bool,
    /// It has not learned in this duel: it is the best there was.
    pub veteran: bool,
}

impl Generation {
    /// Where a beginner ended.
    pub fn wreck(&self) -> (f64, f64) {
        let (x, y, _) = self.drive.pose_at(self.drive.lap_time);
        (x, y)
    }

    pub fn lap_time(&self) -> f64 {
        self.drive.lap_time
    }

    /// How long before the player a beginner sets off (s). They are slow: leaving together, all
    /// that happens to them would happen behind. This way each one ends just ahead.
    pub fn head_start(&self) -> f64 {
        let distance = self.drive.samples().iter().map(|s| s.d).fold(0.0, f64::max);
        let arrival = PLAYER_OFF + distance / PLAYER_SPEED;
        self.lap_time() - arrival + SEEN_FOR
    }
}

/// See what `version` does from the line, starting `side` metres to the left of the middle.
/// `None` if it is neither a beginner nor able to drive clean laps.
pub fn try_out(
    version: Version,
    track: &Arc<Track>,
    config: &EnvConfig,
    side: f64,
) -> Option<Generation> {
    let steps = version.steps;
    let mut driver = PolicyDriver::new(version, Arc::clone(track), config).ok()?;
    let room = (track.half_width - 1.5).max(0.0);
    driver.place(0.0, side.clamp(-room, room));
    let limit = track.half_width + config.off_track_tolerance;
    let mut recorder = LapRecorder::default();
    recorder.begin(driver.racer());
    let generation = |drive, beginner| Generation {
        steps,
        drive,
        beginner,
        veteran: false,
    };
    let mut laps: Vec<Record> = Vec::new();
    while laps.len() < CLEAN_LAPS {
        let restarted = driver.step() == Some(Event::Restart);
        let racer = driver.racer();
        let patience = CLEAN_LAPS as f64 * track.length / SLOWEST;
        if restarted || racer.position.lateral.abs() > limit || racer.time > patience {
            let beginner = laps.is_empty() && steps <= BEGINNER_STEPS;
            return beginner.then(|| generation(recorder.so_far(racer), true));
        }
        laps.extend(recorder.update(racer));
    }
    // The first one was from standstill.
    let best = laps
        .drain(1..)
        .min_by(|a, b| a.lap_time.total_cmp(&b.lap_time))?;
    Some(generation(best, false))
}

/// The generations worth racing against, each clearly faster than the one before.
#[derive(Clone, Debug, Default)]
pub struct Ladder {
    pub beginners: Vec<Generation>,
    pub rungs: Vec<Generation>,
    /// No more are coming.
    pub complete: bool,
}

impl Ladder {
    /// Take a generation, in the order they learned, if it adds something.
    pub fn offer(&mut self, generation: Generation) {
        if generation.beginner {
            if self.rungs.is_empty() && self.beginners.len() < BEGINNERS {
                self.beginners.push(generation);
            }
            return;
        }
        let faster = |last: &Generation| generation.lap_time() <= last.lap_time() - STRIDE;
        if self.rungs.last().is_none_or(faster) {
            self.rungs.push(generation);
        }
    }

    /// How many generations there are, with the beginners as the first one.
    pub fn count(&self) -> u32 {
        self.rungs.len() as u32 + 1
    }
}

enum News {
    /// The training has got to these steps.
    Learned(u64),
    Generation(Box<Generation>),
    Over,
    Failed(String),
}

/// The AI that learns: its trainer, and a thread that tries out what comes out of it, so that no
/// frame has to wait. Dropping it ends both and leaves nothing on the disk.
struct Pupil {
    news: Receiver<News>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Pupil {
    fn start(
        paths: &Paths,
        circuit: &Circuit,
        plan: &Plan,
        veteran: Option<RunPaths>,
    ) -> Result<Self, String> {
        let trainer = Trainer::start_duel(paths, circuit, plan)?;
        let (sender, news) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let lesson = Lesson {
            trainer,
            track: Arc::clone(&circuit.track),
            paths: paths.clone(),
            veteran,
            stop: Arc::clone(&stop),
            sender,
        };
        let thread = std::thread::Builder::new()
            .name("duelo".to_owned())
            .spawn(move || lesson.follow())
            .map_err(|error| error.to_string())?;
        Ok(Self {
            news,
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Pupil {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What the thread of a [`Pupil`] works with.
struct Lesson {
    trainer: Trainer,
    track: Arc<Track>,
    paths: Paths,
    /// The AI of the menu, if one is chosen.
    veteran: Option<RunPaths>,
    stop: Arc<AtomicBool>,
    sender: Sender<News>,
}

impl Lesson {
    fn follow(mut self) {
        let news = match self.generations() {
            Ok(()) => News::Over,
            Err(problem) => News::Failed(problem),
        };
        // If nobody is listening any more, it does not matter.
        let _ = self.sender.send(news);
        let folder = pilots::duel_folder(&self.paths, &self.track);
        drop(self.trainer);
        let _ = fs::remove_dir_all(folder);
    }

    /// Send every generation as soon as it is saved, and after them the best AI there was.
    fn generations(&mut self) -> Result<(), String> {
        let (run, config) = loop {
            let ended = self.trainer.finished();
            if let Some(found) = self.trainer.run().and_then(|run| {
                let config = TrainConfig::load(&run.config()).ok()?;
                Some((run, config))
            }) {
                break found;
            }
            if ended.is_some() || self.stopped() {
                return Err(self.trainer.log_tail(3).join(" "));
            }
            std::thread::sleep(LOOK_EVERY);
        };
        let (env, _) = config.env_config()?;
        let mut beginners = BEGINNER_SIDES.into_iter();
        for steps in pilots::planned_attempts(&run)? {
            let file = run.checkpoint(steps.next_multiple_of(config.n_envs as u64));
            while !file.exists() {
                // Asked before looking again, so that the last file is not missed.
                let ended = self.trainer.finished();
                if self.stopped() {
                    return Ok(());
                }
                if ended.is_some() && !file.exists() {
                    return Err(self.trainer.log_tail(3).join(" "));
                }
                std::thread::sleep(LOOK_EVERY);
            }
            let _ = self.sender.send(News::Learned(steps));
            let side = if steps <= BEGINNER_STEPS {
                beginners.next().unwrap_or_default()
            } else {
                0.0
            };
            let version = Version::load(&file)?;
            if let Some(generation) = try_out(version, &self.track, &env, side) {
                let _ = self.sender.send(News::Generation(Box::new(generation)));
            }
        }
        if let Some((run, laps)) = rival::find(&self.paths, &self.track, self.veteran.as_ref())
            && let Ok(version) = load_best_version(&run)
        {
            let veteran = Generation {
                steps: version.steps,
                drive: laps.best().clone(),
                beginner: false,
                veteran: true,
            };
            let _ = self.sender.send(News::Generation(Box::new(veteran)));
        }
        Ok(())
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

/// What a lap of the player decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The generation is beaten: the next one comes.
    Beaten,
    /// It was faster: one life less, and it comes again.
    Lost,
    /// The next one has not learned enough yet: the lap does not count.
    Waiting,
    /// There is nobody left to beat.
    Won,
    /// No lives left.
    Over,
}

/// A lap of the duel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuelLap {
    pub generation: u32,
    pub mine: f64,
    /// `None`: it did not finish it.
    pub ai: Option<f64>,
    pub won: bool,
}

pub struct Duel {
    pub ladder: Ladder,
    pupil: Option<Pupil>,
    /// Steps it has practised so far, and all there will be.
    pub learned: u64,
    pub total_steps: u64,
    pub lives: u32,
    /// Generations beaten.
    pub beaten: u32,
    pub laps: Vec<DuelLap>,
    /// The most generations ever beaten on this circuit, before this duel.
    pub mark: u32,
    mark_file: PathBuf,
    /// Why the AI could not learn.
    pub problem: Option<String>,
    over: bool,
}

/// How to start a duel.
pub struct DuelOptions {
    pub circuit: Circuit,
    /// This same program, to train in its own process.
    pub program: PathBuf,
    pub total_steps: u64,
    /// `None`: as many as the trainer chooses.
    pub threads: Option<u16>,
    /// The AI chosen in the menu, to be the last one if it is the best.
    pub veteran: Option<RunPaths>,
}

impl DuelOptions {
    pub fn new(circuit: Circuit, program: PathBuf) -> Self {
        Self {
            circuit,
            program,
            total_steps: TOTAL_STEPS,
            threads: None,
            veteran: None,
        }
    }
}

impl Duel {
    /// The AI begins to learn now. The error is why it cannot, in words for the player.
    pub fn start(paths: &Paths, options: &DuelOptions) -> Result<Self, String> {
        let folders = Folders::in_root(&paths.root);
        if TrainingJob::adopt(&folders, SystemTime::now()).is_some() {
            return Err(BUSY.to_owned());
        }
        let plan = Plan {
            program: &options.program,
            total_steps: options.total_steps,
            threads: options.threads,
        };
        let pupil = Pupil::start(paths, &options.circuit, &plan, options.veteran.clone())?;
        let mut duel = Self::against(Ladder::default(), mark_file(paths, &options.circuit.track));
        duel.pupil = Some(pupil);
        duel.total_steps = options.total_steps;
        Ok(duel)
    }

    /// Against generations that have already learned. `mark_file` is where the mark is kept.
    pub fn against(ladder: Ladder, mark_file: PathBuf) -> Self {
        Self {
            ladder,
            pupil: None,
            learned: 0,
            total_steps: TOTAL_STEPS,
            lives: LIVES,
            beaten: 0,
            laps: Vec::new(),
            mark: load_mark(&mark_file),
            mark_file,
            problem: None,
            over: false,
        }
    }

    /// Take what the AI has learned since the last time.
    pub fn follow(&mut self) {
        while let Some(pupil) = &self.pupil {
            let Ok(news) = pupil.news.try_recv() else {
                break;
            };
            self.hear(news);
        }
    }

    /// Wait until it has learned everything: without a window nothing goes on in the background.
    pub fn wait(&mut self) {
        while let Some(pupil) = &self.pupil {
            let news = pupil.news.recv();
            self.hear(news.unwrap_or(News::Over));
        }
    }

    fn hear(&mut self, news: News) {
        match news {
            News::Learned(steps) => self.learned = steps,
            News::Generation(generation) => self.ladder.offer(*generation),
            News::Over => self.graduate(),
            News::Failed(problem) => {
                self.problem = Some(problem);
                self.graduate();
            }
        }
    }

    fn graduate(&mut self) {
        self.ladder.complete = true;
        self.pupil = None;
    }

    pub fn learning(&self) -> bool {
        self.pupil.is_some()
    }

    /// The number of the generation on the track, from 1.
    pub fn number(&self) -> u32 {
        self.beaten + 1
    }

    /// Who races on this lap. `None` on the first one, which is for the beginners, and while the
    /// next one is still learning.
    pub fn rival(&self) -> Option<&Generation> {
        self.ladder.rungs.get(self.beaten.checked_sub(1)? as usize)
    }

    /// The beginners, while it is their lap.
    pub fn beginners(&self) -> &[Generation] {
        if self.beaten == 0 && self.laps.is_empty() {
            &self.ladder.beginners
        } else {
            &[]
        }
    }

    pub fn is_over(&self) -> bool {
        self.over
    }

    /// The player has completed a lap. A tie is theirs, in hundredths, as it reads on screen.
    pub fn on_lap(&mut self, mine: f64) -> Verdict {
        if self.over {
            return Verdict::Over;
        }
        let ai = self.rival().map(Generation::lap_time);
        if ai.is_none() && (self.beaten > 0 || self.problem.is_some()) {
            if self.ladder.complete && self.problem.is_none() {
                self.over = true;
                return Verdict::Won;
            }
            return Verdict::Waiting;
        }
        let hundredths = |time: f64| (time * 100.0).round() as i64;
        let won = ai.is_none_or(|ai| hundredths(mine) <= hundredths(ai));
        self.laps.push(DuelLap {
            generation: self.number(),
            mine,
            ai,
            won,
        });
        if won {
            self.beaten += 1;
            if self.ladder.complete && self.beaten >= self.ladder.count() {
                self.over = true;
                return Verdict::Won;
            }
            return Verdict::Beaten;
        }
        self.lives -= 1;
        self.over = self.lives == 0;
        if self.over {
            Verdict::Over
        } else {
            Verdict::Lost
        }
    }

    pub fn is_record(&self) -> bool {
        self.beaten > self.mark
    }

    /// Keep the mark if it is the best on this circuit. `false` if the disk refuses.
    pub fn save_mark(&self) -> bool {
        if !self.is_record() {
            return true;
        }
        let text = format!("{}\n", json!({ "beaten": self.beaten }));
        let folder = self.mark_file.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(folder).is_ok() && write_atomic(&self.mark_file, text.as_bytes()).is_ok()
    }

    /// Again from the first generation, against what it has already learned.
    pub fn restart(&mut self) {
        self.mark = load_mark(&self.mark_file);
        self.lives = LIVES;
        self.beaten = 0;
        self.laps.clear();
        self.over = false;
    }
}

/// Beside the specialists of the circuit: if the circuit changes, so does the folder.
pub fn mark_file(paths: &Paths, track: &Track) -> PathBuf {
    pilots::folder(paths, track).join("duelo.json")
}

fn load_mark(file: &Path) -> u32 {
    fs::read_to_string(file)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| u32::try_from(value.get("beaten")?.as_u64()?).ok())
        .unwrap_or(0)
}
