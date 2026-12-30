//! The AI as a rival against the clock: the lap it drives on a track, the medals that lap sets
//! and where on the track the player loses time to it.
//!
//! Nothing here is saved. The lap comes out the same every time, and the medal is worked out
//! from the record of the player and that lap.

use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::race::Racer;
use kart_core::timetrial::{Record, Sample, Signature};
use kart_core::track::Track;
use kart_train::run::RunPaths;

use super::drivers::{Event, PolicyDriver, Version};
use super::goals;
use super::pilots;
use super::runs::env_config;
use super::versions::{
    best_generalist_run, built_in, latest_run_with_checkpoints, load_best_version,
};
use crate::paths::Paths;

/// Laps the AI must drive without leaving the road for its times to count: those of a session.
pub const RIVAL_LAPS: u32 = 3;
/// Laps it drives, if it can, to choose the best ones.
const DRIVEN_LAPS: usize = 6;
/// It starts level with the player, who is in the middle of the road, and this far to their
/// left (m): both do the same on the first straight, and one on top of the other they are one kart.
const START_SIDE: f64 = 2.0;
/// It has the laps at this average speed to do it (m/s), as when it is evaluated.
const MIN_AVERAGE_SPEED: f64 = 6.0;
/// One sample every so many physics steps, as in the records.
const SAMPLE_EVERY: u32 = 2;
/// Length of the stretches the laps are compared in (m).
const STRETCH: f64 = 25.0;
/// The most of them in one place where time is lost: some ten seconds.
const ZONE: usize = 10;

/// Follows a kart and keeps every whole lap it drives.
#[derive(Clone, Debug, Default)]
pub struct LapRecorder {
    samples: Vec<Sample>,
    laps: u32,
    tick: u32,
}

impl LapRecorder {
    /// Start with the lap `racer` is beginning: after a restart, and after each lap.
    pub fn begin(&mut self, racer: &Racer) {
        self.samples.clear();
        self.laps = racer.laps();
        self.tick = 0;
        self.sample(racer, racer.lap_time());
    }

    /// Account for one physics step. The lap, if it has just been completed.
    pub fn update(&mut self, racer: &Racer) -> Option<Record> {
        if racer.laps() == self.laps {
            self.tick += 1;
            if self.tick.is_multiple_of(SAMPLE_EVERY) {
                self.sample(racer, racer.lap_time());
            }
            return None;
        }
        let time = *racer.lap_times.last().expect("a lap was completed");
        self.sample(racer, time);
        let lap = Record::from_samples(time, &self.samples, Signature::of(&racer.track));
        self.begin(racer);
        Some(lap)
    }

    /// The lap being driven, as if it ended here.
    pub fn so_far(&self, racer: &Racer) -> Record {
        let mut unfinished = self.clone();
        unfinished.sample(racer, racer.lap_time());
        let signature = Signature::of(&racer.track);
        Record::from_samples(racer.lap_time(), &unfinished.samples, signature)
    }

    fn sample(&mut self, racer: &Racer, t: f64) {
        let kart = &racer.kart;
        let done = f64::from(self.laps) * racer.track.length;
        self.samples.push(Sample {
            t,
            x: kart.x,
            y: kart.y,
            heading: kart.heading,
            d: racer.progress.distance - done,
        });
    }
}

/// The three laps of the AI that the player races against: the first from standstill, like
/// theirs, and then its two best flying laps, the best one last.
#[derive(Clone, Debug, PartialEq)]
pub struct RivalLaps {
    laps: [Record; RIVAL_LAPS as usize],
    /// The big turbos it does in one lap, at the most.
    pub turbos: u32,
}

impl RivalLaps {
    /// From all the laps of a drive, in order. `None` if there are not enough.
    pub fn choose(mut driven: Vec<Record>) -> Option<Self> {
        if driven.len() < RIVAL_LAPS as usize {
            return None;
        }
        let standing = driven.remove(0);
        driven.sort_by(|a, b| b.lap_time.total_cmp(&a.lap_time));
        let best = driven.pop()?;
        Some(Self {
            laps: [standing, driven.pop()?, best],
            turbos: 0,
        })
    }

    /// The one to race against after `done` laps. From the third on it is always the best.
    pub fn after(&self, done: u32) -> &Record {
        &self.laps[done.min(RIVAL_LAPS - 1) as usize]
    }

    /// The fastest flying lap: it sets the medals.
    pub fn best(&self) -> &Record {
        self.after(RIVAL_LAPS)
    }

    /// The time of the three (s).
    pub fn total(&self) -> f64 {
        self.laps.iter().map(|lap| lap.lap_time).sum()
    }
}

/// Where an AI that does not drive a track stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    /// In the world (m).
    pub at: [f64; 2],
    /// It leaves the road there; if not, it gets stuck.
    pub off: bool,
}

/// The laps of `version` if it drives [`RIVAL_LAPS`] from the line, starting from standstill,
/// without leaving the road. It then goes on for a few more, to choose the best of them.
pub fn best_laps(version: &Version, track: &Arc<Track>, config: &EnvConfig) -> Option<RivalLaps> {
    drive(version, track, config).ok()?.ok()
}

/// Where the best version of a run stops on `track`. `None` if it drives it.
pub fn stop(run: &RunPaths, track: &Arc<Track>) -> Option<Stop> {
    let (version, config) = (load_best_version(run).ok()?, env_config(run).ok()?);
    drive(&version, track, &config).ok()?.err()
}

/// The laps of [`best_laps`], or where it stops. The outer error is for a policy that cannot
/// drive in `config`.
fn drive(
    version: &Version,
    track: &Arc<Track>,
    config: &EnvConfig,
) -> Result<Result<RivalLaps, Stop>, String> {
    let mut driver = PolicyDriver::new(version.clone(), Arc::clone(track), config)?;
    driver.place(0.0, START_SIDE);
    let limit = track.half_width + config.off_track_tolerance;
    let mut recorder = LapRecorder::default();
    recorder.begin(driver.racer());
    let mut laps: Vec<Record> = Vec::new();
    let mut turbos = vec![0];
    let mut stop = Stop {
        at: track.points[0],
        off: false,
    };
    while laps.len() < DRIVEN_LAPS {
        let before = driver.drift().copied();
        let event = driver.step();
        if let (Some(before), Some(after)) = (&before, driver.drift()) {
            turbos[laps.len()] += u32::from(goals::is_big_turbo(before, after));
        }
        let racer = driver.racer();
        let off = racer.position.lateral.abs() > limit;
        let expected = (laps.len() + 1).max(RIVAL_LAPS as usize) as f64;
        let patience = expected * track.length / MIN_AVERAGE_SPEED;
        if event == Some(Event::Restart) {
            break; // it is back at the line: it stopped where it was before
        }
        stop = Stop {
            at: [racer.kart.x, racer.kart.y],
            off,
        };
        if off || racer.time > patience {
            break;
        }
        if let Some(lap) = recorder.update(racer) {
            laps.push(lap);
            turbos.push(0);
        }
    }
    let turbos = turbos.into_iter().max().unwrap_or(0);
    Ok(RivalLaps::choose(laps)
        .map(|laps| RivalLaps { turbos, ..laps })
        .ok_or(stop))
}

/// The run whose best version is the fastest on `track`, with its laps. `None` if none of them
/// knows the track.
pub fn rival_among<'a>(
    runs: impl IntoIterator<Item = &'a RunPaths>,
    track: &Arc<Track>,
) -> Option<(&'a RunPaths, RivalLaps)> {
    runs.into_iter()
        .filter_map(|run| {
            let (version, config) = (load_best_version(run).ok()?, env_config(run).ok()?);
            Some((run, best_laps(&version, track, &config)?))
        })
        .min_by(|(_, a), (_, b)| a.total().total_cmp(&b.total()))
}

/// The AI that races when none has been chosen: one that knows circuits in general or, without
/// any, the last that learned one circuit.
pub fn usual(paths: &Paths) -> Option<RunPaths> {
    generalist(paths).or_else(|| pilots::newest(paths))
}

/// [`usual`], but only one that knows circuits in general: the best of the player, if it passed
/// the exam, and if not the one of the game. Without that either, the last of the player.
pub fn generalist(paths: &Paths) -> Option<RunPaths> {
    let runs = paths.runs();
    best_generalist_run(&runs)
        .or_else(|| built_in(paths))
        .or_else(|| latest_run_with_checkpoints(&runs))
}

/// The AI to beat on `track`: the faster of the one that learned this circuit and `usual`, the
/// one of the races.
pub fn find(
    paths: &Paths,
    track: &Arc<Track>,
    chosen: Option<&RunPaths>,
) -> Option<(RunPaths, RivalLaps)> {
    let usual = chosen.cloned().or_else(|| usual(paths));
    let learned = pilots::specialist(paths, track);
    let (run, mut laps) = rival_among(usual.iter().chain(&learned), track)?;
    if laps.turbos < goals::TURBOS
        && let Some(built_in) = built_in(paths).filter(|built_in| built_in.root != run.root)
        && let Some((_, others)) = rival_among([&built_in], track)
    {
        // One that does not drift says nothing of whether it can be done here.
        laps.turbos = others.turbos;
    }
    Some((run.clone(), laps))
}

/// What to tell the player when no AI drives `track`, if there is something to do about it.
pub fn advice(track: &Track) -> Option<&'static str> {
    pilots::refusal(track)
        .is_none()
        .then_some("Enséñale en Entrenar a la IA")
}

/// Who races against the player on `track`: `usual`, unless it does not know the track and
/// there is one that has learned it. And what there is to say about it.
pub fn opponent(
    paths: &Paths,
    track: &Arc<Track>,
    usual: RunPaths,
) -> (RunPaths, Option<&'static str>) {
    if pilots::drives(&usual, track) {
        return (usual, None);
    }
    match pilots::specialist(paths, track) {
        Some(run) => (run, Some("Rival: especialista de este circuito")),
        None if advice(track).is_some() => (
            usual,
            Some("La IA no sabe este circuito: enséñale en Entrenar"),
        ),
        None => (usual, Some("La IA no sabe este circuito")),
    }
}

/// Times are compared as they are read on screen: in hundredths.
pub(super) fn hundredths(seconds: f64) -> i64 {
    (seconds * 100.0).round() as i64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Medal {
    Bronze,
    Silver,
    Gold,
}

impl Medal {
    pub const ALL: [Self; 3] = [Self::Bronze, Self::Silver, Self::Gold];

    pub fn name(self) -> &'static str {
        match self {
            Self::Bronze => "Bronce",
            Self::Silver => "Plata",
            Self::Gold => "Oro",
        }
    }

    /// Across the screen, when it is won.
    pub fn shout(self) -> &'static str {
        match self {
            Self::Bronze => "¡BRONCE!",
            Self::Silver => "¡PLATA!",
            Self::Gold => "¡ORO!",
        }
    }

    /// The slowest lap that gets it, from the lap of the AI: gold is to match it.
    pub fn target(self, ai: f64) -> f64 {
        ai * match self {
            Self::Bronze => 1.12,
            Self::Silver => 1.05,
            Self::Gold => 1.0,
        }
    }

    /// The best medal that a lap gets.
    pub fn of(lap: f64, ai: f64) -> Option<Self> {
        let won = |medal: &Self| hundredths(lap) <= hundredths(medal.target(ai));
        Self::ALL.into_iter().rev().find(won)
    }

    /// The medal to go for with this record: the next one, or `None` with the gold.
    pub fn next(record: Option<f64>, ai: f64) -> Option<Self> {
        match record.and_then(|lap| Self::of(lap, ai)) {
            None => Some(Self::Bronze),
            Some(Self::Bronze) => Some(Self::Silver),
            Some(Self::Silver) => Some(Self::Gold),
            Some(Self::Gold) => None,
        }
    }
}

/// A stretch is lost or won from this difference on (s): closer than that they are even.
pub const LOSS: f64 = 0.05;
pub const WIN: f64 = -0.01;

/// A piece of the track, and the time the player loses to the AI in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretch {
    /// Arc positions (m).
    pub from: f64,
    pub to: f64,
    /// Seconds; negative is time won.
    pub lost: f64,
}

/// Compare two laps of a track in stretches of about 25 m. What is lost in all of them is the
/// difference between the laps.
pub fn compare(mine: &Record, ai: &Record, length: f64) -> Vec<Stretch> {
    let count = (length / STRETCH).round().max(1.0) as usize;
    let at = |k: usize| length * k as f64 / count as f64;
    // Both laps start at zero and end at their time, wherever their last sample is.
    let time = |lap: &Record, k: usize| match k {
        0 => 0.0,
        _ if k == count => lap.lap_time,
        _ => lap.time_at(at(k)),
    };
    let gap = |k: usize| time(mine, k) - time(ai, k);
    (0..count)
        .map(|k| Stretch {
            from: at(k),
            to: at(k + 1),
            lost: gap(k + 1) - gap(k),
        })
        .collect()
}

/// The places where time is lost, the worst first: a corner usually takes several stretches. One
/// who loses all the way round has many, not a single one as long as the lap.
pub fn losses(stretches: &[Stretch]) -> Vec<Stretch> {
    let mut zones: Vec<Stretch> = Vec::new();
    for run in stretches.chunk_by(|a, b| (a.lost > LOSS) == (b.lost > LOSS)) {
        if run[0].lost > LOSS {
            cut(run, &mut zones);
        }
    }
    zones.sort_by(|a, b| b.lost.total_cmp(&a.lost));
    zones
}

/// Cut a run of stretches into zones that are not too long, each one where most time is lost in
/// what is left.
fn cut(run: &[Stretch], zones: &mut Vec<Stretch>) {
    if run.is_empty() {
        return;
    }
    let size = run.len().min(ZONE);
    let lost = |zone: &[Stretch]| zone.iter().map(|stretch| stretch.lost).sum::<f64>();
    // Of those that lose the same, the first one: the last decimal must not choose.
    let steady = |zone: &[Stretch]| (lost(zone) * 1e4).round() as i64;
    let windows = run.windows(size).enumerate().rev();
    let worst = windows.max_by_key(|(_, zone)| steady(zone));
    let Some((at, zone)) = worst else {
        return;
    };
    zones.push(Stretch {
        from: zone[0].from,
        to: zone[size - 1].to,
        lost: lost(zone),
    });
    cut(&run[..at], zones);
    cut(&run[at + size..], zones);
}
