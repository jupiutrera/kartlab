//! The specialists: the AI learns one circuit from nothing, in its own folder of `pilots/`.
//!
//! ```text
//! pilots/<key>/circuito.json    copy of the circuit the trainer reads
//! pilots/<key>/aprende.yaml     how it is trained
//! pilots/<key>/entrenador.log   what the last trainer said
//! pilots/<key>/<run>/           one run folder per training, as in `runs/`
//! ```
//!
//! Nothing here writes in `runs/`, so what the menu calls the latest run never changes.

use std::fs::{self, File};
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kart_core::env::{EnvConfig, KartEnv};
use kart_core::timetrial::record_filename;
use kart_core::track::{Track, TrackParams};
use kart_core::trackfile::{MAX_NAME, TrackSpec, build_track};
use kart_core::tracksets::{EVAL_TRACKS, eval_track, is_eval_seed, showcase_track, train_track};
use kart_train::config::{CurriculumStage, LrSchedule, PpoParams, TrainConfig};
use kart_train::evaluate::evaluate;
use kart_train::network::Activations;
use kart_train::policy::SavedPolicy;
use kart_train::run::{RunPaths, write_yaml};
use serde_yaml_ng::Value;

use super::runs::env_config;
use super::training::trainer_command;
use crate::paths::Paths;

/// Steps of a whole training.
pub const TOTAL_STEPS: u64 = 5_000_000;
/// The checkpoints: each one is an attempt the player sees.
const ATTEMPT_STEPS: [u64; 15] = [
    0,
    8_000,
    16_000,
    32_000,
    64_000,
    128_000,
    250_000,
    500_000,
    750_000,
    1_000_000,
    1_500_000,
    2_000_000,
    3_000_000,
    4_000_000,
    TOTAL_STEPS,
];
/// The seeds to begin with, in order. Until it concentrates on its circuit a training is the
/// same for all of them, and with one seed in four it has not found out by then that drifting
/// is worth it. With these, of the first twelve, it has.
const SEEDS: [u64; 9] = [2, 9, 11, 5, 3, 10, 4, 7, 8];
/// A specialist drives this many laps from the start line without leaving the track.
const CLEAN_LAPS: u32 = 3;
/// An attempt slower than this on average is over (m/s).
const SLOWEST: f64 = 4.0;

pub const EVAL_REFUSAL: &str = "La IA no se entrena en los de evaluación";
pub const CROSSING_REFUSAL: &str = "La IA no aprende circuitos con cruces";

/// A circuit the player chose: how it is drawn (what the trainer reads) and the track itself
/// (where every attempt and the specialist are tried).
#[derive(Clone, Debug)]
pub struct Circuit {
    pub spec: TrackSpec,
    pub track: Arc<Track>,
}

impl Circuit {
    pub fn new(spec: TrackSpec, track: Arc<Track>) -> Self {
        Self { spec, track }
    }

    /// A circuit as the settings and the command line name it: `harbor`, `eval:3`, a training
    /// seed, or a `.json` file (with or without `file:`, relative to the project folder).
    pub fn from_choice(paths: &Paths, choice: &str) -> Result<Self, String> {
        let choice = choice.strip_prefix("file:").unwrap_or(choice);
        if choice.to_lowercase().ends_with(".json") {
            let mut path = PathBuf::from(choice);
            if !path.exists() {
                path = paths.root.join(choice);
            }
            let spec =
                TrackSpec::load(&path).map_err(|error| format!("Circuito no válido:\n{error}"))?;
            return Self::from_spec(spec);
        }
        if let (Some(spec), Some(track)) =
            (TrackSpec::from_showcase(choice), showcase_track(choice))
        {
            return Ok(Self::new(spec, track));
        }
        if let Ok(seed) = choice.parse() {
            return Self::from_seed(seed);
        }
        // What is left is an evaluation track or a mistake, and `resolve_track` words both.
        kart_core::tracksets::resolve_track(choice)?;
        Err(EVAL_REFUSAL.to_owned())
    }

    /// A procedural circuit of the training range, exported as a design.
    pub fn from_seed(seed: u64) -> Result<Self, String> {
        if is_eval_seed(seed) {
            return Err(EVAL_REFUSAL.to_owned());
        }
        let track = train_track(seed, &TrackParams::default())?;
        let mut spec = TrackSpec::from_seed(seed)?;
        spec.name = track.name.chars().take(MAX_NAME).collect();
        Ok(Self::new(spec, track))
    }

    fn from_spec(spec: TrackSpec) -> Result<Self, String> {
        let track = build_track(&spec).map_err(|error| format!("Circuito no válido:\n{error}"))?;
        Ok(Self::new(spec, track))
    }

    /// Why the AI cannot learn it, if it cannot.
    pub fn refusal(&self) -> Option<&'static str> {
        refusal(&self.track)
    }
}

/// Why the AI cannot learn `track`: the selector shows these circuits disabled.
pub fn refusal(track: &Track) -> Option<&'static str> {
    if !track.crossings.is_empty() {
        return Some(CROSSING_REFUSAL);
    }
    is_evaluation(track).then_some(EVAL_REFUSAL)
}

/// Whether it is an evaluation track, also after exporting it to a file or renaming it: they
/// are never trained on, so the shape is what counts.
fn is_evaluation(track: &Track) -> bool {
    if track.seed.is_some_and(is_eval_seed) {
        return true;
    }
    // Generating them takes a while, and a selector asks once per circuit.
    static RESERVED: LazyLock<Vec<Arc<Track>>> = LazyLock::new(|| {
        (0..EVAL_TRACKS)
            .filter_map(|i| eval_track(i).ok())
            .collect()
    });
    RESERVED.iter().any(|reserved| {
        let close = |a: f64, b: f64| (a - b).abs() < 3.0;
        close(reserved.length, track.length)
            && (0..4).all(|k| close(reserved.bounds[k], track.bounds[k]))
            && track.points.iter().step_by(20).all(|point| {
                let near =
                    |other: &[f64; 2]| (other[0] - point[0]).hypot(other[1] - point[1]) < 2.0;
                reserved.points.iter().any(near)
            })
    })
}

/// The folder of the specialists of a circuit: the name its record has.
pub fn folder(paths: &Paths, track: &Track) -> PathBuf {
    let file = record_filename(track);
    paths
        .pilots()
        .join(file.strip_suffix(".json").unwrap_or(&file))
}

/// Where the AI of a duel learns. Not among the specialists: it is not one, and it is deleted
/// when the duel ends.
pub fn duel_folder(paths: &Paths, track: &Track) -> PathBuf {
    folder(paths, track).join("duelo")
}

/// The run folders of a circuit, newest first. Trainings of the same minute are told apart by
/// a number, which is not in alphabetical order.
fn runs(folder: &Path) -> Vec<RunPaths> {
    let mut found: Vec<((String, u32), PathBuf)> = fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            path.join("config.yaml").exists().then_some(())?;
            let name = path.file_name()?.to_str()?.to_owned();
            let order = match name.rsplit_once('-') {
                Some((stem, number)) if stem.ends_with("aprende") => {
                    (stem.to_owned(), number.parse().ok()?)
                }
                _ => (name, 1),
            };
            Some((order, path))
        })
        .collect();
    found.sort();
    found
        .into_iter()
        .rev()
        .map(|(_, root)| RunPaths { root })
        .collect()
}

/// The lap times of three clean laps from the start line, or `None` if it leaves the track or
/// gets stuck.
pub fn clean_laps(
    policy: &SavedPolicy,
    track: &Arc<Track>,
    config: &EnvConfig,
) -> Option<Vec<f64>> {
    let tracks = [(track.name.clone(), Arc::clone(track))];
    let result = evaluate(&policy.policy, &tracks, config, CLEAN_LAPS).ok()?;
    let result = result.tracks.into_iter().next()?;
    result.success.then_some(result.lap_times)
}

/// Whether the best model of a run is a specialist of `track`.
pub fn drives(run: &RunPaths, track: &Arc<Track>) -> bool {
    let (Ok(policy), Ok(config)) = (SavedPolicy::load(&run.best_model()), env_config(run)) else {
        return false;
    };
    clean_laps(&policy, track, &config).is_some()
}

/// The newest run of a circuit whose best model drives it.
pub fn specialist(paths: &Paths, track: &Arc<Track>) -> Option<RunPaths> {
    runs(&folder(paths, track))
        .into_iter()
        .find(|run| drives(run, track))
}

/// The newest specialist of any circuit.
pub fn newest(paths: &Paths) -> Option<RunPaths> {
    fs::read_dir(paths.pilots())
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter_map(|folder| {
            runs(&folder)
                .into_iter()
                .find(|run| run.best_model().exists())
        })
        .max_by(|a, b| a.root.file_name().cmp(&b.root.file_name()))
}

/// The attempts a run was asked to save.
pub fn planned_attempts(run: &RunPaths) -> Result<Vec<u64>, String> {
    let config = TrainConfig::load(&run.config())?;
    let mut steps = config.checkpoint_at;
    steps.retain(|&at| at <= config.total_steps);
    steps.sort_unstable();
    Ok(steps)
}

/// Where an attempt was at some moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    /// Arc position along the centerline and distance to its left (m).
    pub s: f64,
    pub lateral: f64,
    /// Net metres driven since the start line.
    pub distance: f64,
    /// In the middle of a drift.
    pub drifting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// It completed the lap, in this many seconds.
    Lap(f64),
    OffTrack,
    /// It stopped making progress, or ran out of time.
    Stuck,
}

/// One drive of a model from the start line, without exploring, until it leaves the track,
/// gets stuck or completes a lap.
#[derive(Clone, Debug, PartialEq)]
pub struct Attempt {
    /// Training steps of the model.
    pub steps: u64,
    pub path: Vec<Point>,
    pub outcome: Outcome,
    /// Fraction of a lap it got to.
    pub reached: f64,
}

impl Attempt {
    /// The stretches driven drifting, as ranges of `path`.
    pub fn drifts(&self) -> Vec<Range<usize>> {
        let mut found: Vec<Range<usize>> = Vec::new();
        for (index, point) in self.path.iter().enumerate() {
            if !point.drifting {
                continue;
            }
            match found.last_mut() {
                Some(last) if last.end == index => last.end += 1,
                _ => found.push(index..index + 1),
            }
        }
        found
    }
}

pub fn attempt(
    policy: &SavedPolicy,
    track: &Arc<Track>,
    config: &EnvConfig,
) -> Result<Attempt, String> {
    let config = EnvConfig {
        random_start: false,
        terminate_off_track: true,
        max_laps: Some(1),
        max_seconds: track.length / SLOWEST,
        ..config.clone()
    };
    policy.policy.check(&config)?;
    let mut seen = vec![0.0; config.observation_len()];
    let mut env = KartEnv::new(config, Some(Arc::clone(track)), 0)?;
    let mut acts = Activations::default();
    let here = |env: &KartEnv| Point {
        s: env.racer.position.s,
        lateral: env.racer.position.lateral,
        distance: env.racer.progress.distance,
        drifting: env.drift.active,
    };
    let mut path = vec![here(&env)];
    let last = loop {
        env.observe(&mut seen);
        let step = env.step(policy.policy.act(&seen, &mut acts));
        path.push(here(&env));
        if step.terminated || step.truncated {
            break step;
        }
    };
    let racer = &env.racer;
    let outcome = match racer.lap_times.first() {
        Some(&lap) => Outcome::Lap(lap),
        None if last.off_track => Outcome::OffTrack,
        None => Outcome::Stuck,
    };
    let reached = match outcome {
        Outcome::Lap(_) => 1.0,
        _ => (racer.progress.distance / track.length).clamp(0.0, 1.0),
    };
    Ok(Attempt {
        steps: policy.steps,
        path,
        outcome,
        reached,
    })
}

/// How to start a training.
pub struct Plan<'a> {
    /// This same program.
    pub program: &'a Path,
    pub total_steps: u64,
    /// `None`: as many as the trainer chooses.
    pub threads: Option<u16>,
}

/// The configuration of a training of `circuit`, read back from `track_file`.
fn recipe(track_file: &Path, seed: u64, total_steps: u64) -> Result<TrainConfig, String> {
    let file = track_file
        .to_str()
        .ok_or("la ruta del circuito no se puede escribir en aprende.yaml")?;
    let range = |low: f64, high: f64| Value::Sequence(vec![low.into(), high.into()]);
    let mut checkpoint_at = ATTEMPT_STEPS.to_vec();
    checkpoint_at.retain(|&at| at <= total_steps);
    // First it learns to drift on all kinds of tracks: on one alone it never finds out that it
    // is worth it. Then it concentrates on its own.
    let focus = total_steps * 2 / 5;
    Ok(TrainConfig {
        name: "aprende".to_owned(),
        seed,
        total_steps,
        n_envs: 32,
        env: [
            ("track", file.into()),
            ("drift", true.into()),
            ("mirror", true.into()),
            ("start_drifting", 0.4.into()),
            ("start_speed", 24.0.into()),
            ("start_heading", 0.6.into()),
            ("turbo_value", 10.0.into()),
            ("lap_bonus", 0.0.into()),
            ("par_speed", 14.0.into()),
            ("off_track_penalty", 10.0.into()),
            ("stuck_penalty", 10.0.into()),
            ("practice", 1.0.into()),
            ("track_length", range(700.0, 1400.0)),
            ("track_width", range(8.0, 15.0)),
            ("track_curviness", range(0.2, 1.0)),
        ]
        .map(|(name, value): (&str, Value)| (name.into(), value))
        .into_iter()
        .collect(),
        ppo: PpoParams {
            n_steps: 256,
            batch_size: 2048,
            n_epochs: 10,
            learning_rate: 1e-3,
            lr_schedule: LrSchedule::Linear,
            log_std_end: Some(-2.3),
            settle_from: focus,
            ..PpoParams::default()
        },
        curriculum: vec![CurriculumStage {
            from_steps: focus,
            track_length: None,
            track_width: None,
            track_curviness: None,
            practice: Some(0.2),
        }],
        checkpoint_at,
        checkpoint_every: TOTAL_STEPS,
        eval_every: 100_000,
        eval_tracks: vec![file.to_owned()],
        eval_laps: CLEAN_LAPS,
        ..TrainConfig::default()
    })
}

/// The attempts a duel looks at: beginners, and then one every little while.
fn duel_checkpoints(total_steps: u64) -> Vec<u64> {
    let beginners = [0, 16_000, 32_000, 64_000];
    let later = (2..).map(|k| k * 50_000);
    beginners
        .into_iter()
        .chain(later.take_while(|&at| at < total_steps))
        .chain([total_steps])
        .filter(|&at| at <= total_steps)
        .collect()
}

/// The configuration of the AI of a duel. It only sees its circuit and has no drift: that way it
/// drives whole laps after a few seconds, and what is left is a race lap by lap. Always the same
/// seed, so that the generations of a circuit are always the same.
fn duel_recipe(track_file: &Path, total_steps: u64) -> Result<TrainConfig, String> {
    let file = track_file
        .to_str()
        .ok_or("la ruta del circuito no se puede escribir en aprende.yaml")?;
    let mut checkpoint_at = duel_checkpoints(total_steps);
    checkpoint_at.dedup();
    Ok(TrainConfig {
        name: "duelo".to_owned(),
        seed: 0,
        total_steps,
        n_envs: 8,
        env: [("track", file.into())]
            .map(|(name, value): (&str, Value)| (name.into(), value))
            .into_iter()
            .collect(),
        ppo: PpoParams {
            batch_size: 1024,
            ..PpoParams::default()
        },
        checkpoint_at,
        checkpoint_every: total_steps,
        eval_every: total_steps,
        eval_tracks: vec![file.to_owned()],
        eval_laps: 1,
        ..TrainConfig::default()
    })
}

/// The seed of the next training of a circuit: one it has not had with this recipe, so that
/// trying again is not the same training again.
fn next_seed(folder: &Path) -> u64 {
    let used: Vec<u64> = runs(folder)
        .iter()
        .filter_map(|run| TrainConfig::load(&run.config()).ok())
        .filter(|config| config.env.contains_key("practice"))
        .map(|config| config.seed)
        .collect();
    SEEDS
        .into_iter()
        .chain(12..)
        .find(|seed| !used.contains(seed))
        .expect("there is always another number")
}

/// The trainer of a circuit: `kartlab train` as a child that dies with its owner.
///
/// Dropping it kills it. If the game is closed or crashes without dropping it, the child sees
/// its standard input close and ends on its own.
pub struct Trainer {
    child: Child,
    folder: PathBuf,
    log: PathBuf,
    stop: PathBuf,
}

impl Trainer {
    /// Train a specialist.
    pub fn start(paths: &Paths, circuit: &Circuit, plan: &Plan) -> Result<Self, String> {
        let folder = folder(paths, &circuit.track);
        Self::launch(paths, circuit, plan, &folder, |track_file| {
            recipe(track_file, next_seed(&folder), plan.total_steps)
        })
    }

    /// Train the AI of a duel, in a folder that is emptied first: what is in it is what a duel
    /// that was cut short left behind.
    pub fn start_duel(paths: &Paths, circuit: &Circuit, plan: &Plan) -> Result<Self, String> {
        let folder = duel_folder(paths, &circuit.track);
        let _ = fs::remove_dir_all(&folder);
        Self::launch(paths, circuit, plan, &folder, |track_file| {
            duel_recipe(track_file, plan.total_steps)
        })
    }

    fn launch(
        paths: &Paths,
        circuit: &Circuit,
        plan: &Plan,
        folder: &Path,
        recipe: impl FnOnce(&Path) -> Result<TrainConfig, String>,
    ) -> Result<Self, String> {
        if let Some(refusal) = circuit.refusal() {
            return Err(refusal.to_owned());
        }
        let folder = std::path::absolute(folder).map_err(|error| error.to_string())?;
        let write = |error: io::Error| format!("no se puede escribir en pilots/: {error}");
        fs::create_dir_all(&folder).map_err(write)?;
        let track_file = folder.join("circuito.json");
        circuit.spec.save(&track_file).map_err(write)?;
        let config = folder.join("aprende.yaml");
        write_yaml(&config, &recipe(&track_file)?)?;

        let since_1970 = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let stop = folder.join(format!("parar-{}.stop", since_1970.as_nanos()));
        let log = folder.join("entrenador.log");
        // A file, never a pipe: it cannot fill up.
        let output = File::create(&log).map_err(write)?;
        let errors = output.try_clone().map_err(write)?;
        let mut command = trainer_command(plan.program, &config, &folder, &stop);
        if let Some(threads) = plan.threads {
            command.args(["--threads", &threads.to_string()]);
        }
        let child = command
            .arg("--die-with-parent")
            .current_dir(&paths.root)
            .stdin(Stdio::piped())
            .stdout(output)
            .stderr(errors)
            .spawn()
            .map_err(|error| format!("no se pudo lanzar el entrenador: {error}"))?;
        Ok(Self {
            child,
            folder,
            log,
            stop,
        })
    }

    /// `None` while it trains, then whether it ended well.
    pub fn finished(&mut self) -> Option<bool> {
        match self.child.try_wait() {
            Ok(status) => status.map(|status| status.success()),
            Err(_) => Some(false),
        }
    }

    /// Wait for the end, at most `limit`: without a window nothing happens in the background.
    pub fn wait(&mut self, limit: Duration) -> bool {
        let start = std::time::Instant::now();
        loop {
            if let Some(well) = self.finished() {
                return well;
            }
            if start.elapsed() > limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The run folder, once the trainer has said which one it is.
    pub fn run(&self) -> Option<RunPaths> {
        let text = fs::read_to_string(&self.log).ok()?;
        let line = text
            .split_inclusive('\n')
            .filter(|line| line.ends_with('\n'))
            .find_map(|line| line.strip_prefix("Run:"))?;
        let name = Path::new(line.trim()).file_name()?;
        Some(RunPaths {
            root: self.folder.join(name),
        })
    }

    /// The last lines it wrote.
    pub fn log_tail(&self, lines: usize) -> Vec<String> {
        let bytes = fs::read(&self.log).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        let all: Vec<&str> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        all[all.len().saturating_sub(lines)..]
            .iter()
            .map(|&line| line.trim().to_owned())
            .collect()
    }

    /// Held by the trainer for as long as it is alive.
    pub fn lock_file(&self) -> PathBuf {
        self.stop.with_extension("lock")
    }
}

impl Drop for Trainer {
    fn drop(&mut self) {
        // Its files are written atomically: ending it at any moment leaves nothing half done.
        // Both fail if it has already ended, which is fine.
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(self.lock_file());
        let _ = fs::remove_file(&self.stop);
    }
}
