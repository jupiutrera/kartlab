//! Trainings started from the menu, as a separate process of this same program.
//!
//! The menu never trains by itself: [`TrainingJob::start`] is only called when the player asks
//! for it. The trainer is an ordinary `kartlab train` process (so closing the game does not
//! stop it), its output goes to a file in `logs/` (never a pipe, which would fill up and block
//! it) and "Parar" creates a stop file that the trainer watches.
//!
//! A trainer outlives the game, so `logs/current-training.json` records it and the next
//! session can [`TrainingJob::adopt`] it. While it runs, the trainer holds a lock on the file
//! next to its stop file ([`hold_lock`]): the system releases it however the process ends,
//! which tells a live trainer from a dead one without asking about process ids.

use std::fs::{self, File, TryLockError};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kart_core::io::write_atomic;
use kart_core::tracksets::EVAL_TRACKS;
use kart_train::config::TrainConfig;
use kart_train::exam;
use kart_train::run::RunPaths;
use serde::{Deserialize, Serialize};

use crate::paths::BUILT_IN;

/// Speed of the trainer, for the estimate: measured on the target laptop with 4 threads.
const STEPS_PER_SECOND: f64 = 70_000.0;
/// Beyond this the menu asks twice.
pub const LONG_MINUTES: u64 = 30;
/// A trainer that ignores the stop file this long is ended.
pub const STOP_WAIT: Duration = Duration::from_secs(25);
/// A trainer holds its lock this soon after it is launched, however busy the computer is.
const START_WAIT: Duration = Duration::from_secs(2);
/// `metrics.csv` touched this recently: a training is running.
const ALIVE: Duration = Duration::from_secs(60);
pub const JOB_FILE_NAME: &str = "current-training.json";
/// Format of the job file (1 was the first version of the program, whose trainers hold no
/// lock and are left alone).
const JOB_FORMAT: u32 = 2;

/// What a configuration or its run is called, for the player. Theirs keep the name they have.
pub fn player_name(name: &str) -> &str {
    match name {
        "random-tracks" => "Todos los circuitos",
        "fixed-track" => "Un circuito",
        "demo-live" => "Demostración",
        BUILT_IN => "IA de serie",
        name => name,
    }
}

/// How long a training of `total_steps` takes, rounded so as not to promise too much.
pub fn estimate_text(total_steps: u64) -> String {
    let seconds = total_steps as f64 / STEPS_PER_SECOND;
    if seconds < 10.0 {
        "unos segundos".into()
    } else if seconds < 60.0 {
        "menos de un minuto".into()
    } else {
        format!("unos {} min", estimate_minutes(total_steps))
    }
}

/// Minutes, rounded up and at least 1.
pub fn estimate_minutes(total_steps: u64) -> u64 {
    ((total_steps as f64 / STEPS_PER_SECOND / 60.0).ceil() as u64).max(1)
}

/// A file of `configs/`, usable or not.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigInfo {
    pub path: PathBuf,
    pub name: String,
    pub total_steps: u64,
    /// First comment line of the file.
    pub comment: String,
    /// Why the file cannot be used.
    pub error: Option<String>,
}

impl ConfigInfo {
    pub fn estimate(&self) -> String {
        estimate_text(self.total_steps)
    }

    pub fn is_long(&self) -> bool {
        estimate_minutes(self.total_steps) > LONG_MINUTES
    }
}

/// The first `# ...` line of a YAML file, without the marker.
pub fn first_comment(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let first = text.lines().map(str::trim).find(|line| !line.is_empty());
    first
        .filter(|line| line.starts_with('#'))
        .map_or_else(String::new, |line| {
            line.trim_start_matches('#').trim().to_owned()
        })
}

/// One useful line for a configuration that does not load: where it breaks and why.
fn describe(error: &str) -> String {
    let line = error.lines().next().unwrap_or_default();
    let place = line.split_once(" at line ").and_then(|(reason, rest)| {
        let (row, rest) = rest.split_once(" column ")?;
        let column: String = rest.chars().take_while(char::is_ascii_digit).collect();
        Some(format!("línea {row}, columna {column}: {reason}"))
    });
    place.unwrap_or_else(|| line.to_owned())
}

/// The configuration of a file, with a message for the player if it cannot be used.
pub fn load_config(path: &Path) -> Result<TrainConfig, String> {
    let text = fs::read_to_string(path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            format!("{}: no existe el fichero", path.display())
        } else {
            format!("{}: no se puede leer ({error})", path.display())
        }
    })?;
    TrainConfig::parse(&text).map_err(|error| {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        format!("{name}: configuración no válida\n{}", describe(&error))
    })
}

/// Every `*.yaml` of `configs_dir`. An invalid one is still listed, with its error.
pub fn list_configs(configs_dir: &Path) -> Vec<ConfigInfo> {
    let mut paths: Vec<PathBuf> = fs::read_dir(configs_dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "yaml"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .map(|path| {
            let comment = first_comment(&path);
            let (name, total_steps, error) = match load_config(&path) {
                Ok(config) => (config.name, config.total_steps, None),
                Err(error) => {
                    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                    (stem.into_owned(), 0, Some(error))
                }
            };
            ConfigInfo {
                path,
                name,
                total_steps,
                comment,
                error,
            }
        })
        .collect()
}

/// The last `limit` bytes of a file, as text.
fn tail(path: &Path, limit: u64) -> String {
    let read = || {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        file.seek(SeekFrom::Start(size.saturating_sub(limit)))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        io::Result::Ok(bytes)
    };
    String::from_utf8_lossy(&read().unwrap_or_default()).into_owned()
}

/// Steps of the last row of `metrics.csv` (0 if there is none yet).
pub fn last_metrics_steps(path: &Path) -> u64 {
    tail(path, 2048)
        .lines()
        .rev()
        .find_map(|line| line.split(',').next()?.parse().ok())
        .unwrap_or(0)
}

/// `3:12`.
pub fn format_clock(time: Duration) -> String {
    let seconds = time.as_secs();
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// The latest run if its `metrics.csv` changed in the last minute: a training is going on,
/// started from here or from a terminal. A run with `summary.yaml` has finished (it is
/// written last, also when stopped).
pub fn live_run(runs_dir: &Path, now: SystemTime) -> Option<RunPaths> {
    let run = RunPaths::latest(runs_dir)?;
    if run.summary().exists() {
        return None;
    }
    let touched = fs::metadata(run.metrics()).ok()?.modified().ok()?;
    let age = now.duration_since(touched).unwrap_or_default();
    (age <= ALIVE).then_some(run)
}

fn lock_path(stop_file: &Path) -> PathBuf {
    stop_file.with_extension("lock")
}

/// What a trainer does first when it has a stop file: hold the lock that says it is alive,
/// for as long as the returned file is kept.
pub fn hold_lock(stop_file: &Path) -> io::Result<File> {
    let file = File::create(lock_path(stop_file))?;
    file.lock()?;
    Ok(file)
}

fn lock_is_held(stop_file: &Path) -> bool {
    File::open(lock_path(stop_file))
        .is_ok_and(|file| matches!(file.try_lock(), Err(TryLockError::WouldBlock)))
}

/// Where the trainer and its files are.
#[derive(Clone, Debug)]
pub struct Folders {
    /// The working folder of the trainer.
    pub root: PathBuf,
    pub logs: PathBuf,
    pub runs: PathBuf,
}

impl Folders {
    /// `logs/` and `runs/` inside `root`.
    pub fn in_root(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
            logs: root.join("logs"),
            runs: root.join("runs"),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct JobFile {
    format: u32,
    pid: u32,
    /// Milliseconds since 1970.
    started_at: u64,
    name: String,
    total_steps: u64,
    config: PathBuf,
    log: PathBuf,
    stop: PathBuf,
    runs_dir: PathBuf,
    run: Option<PathBuf>,
}

/// The command that trains `config`, at low priority and on its own, away from the game.
pub fn trainer_command(program: &Path, config: &Path, runs: &Path, stop: &Path) -> Command {
    let mut command = Command::new(program);
    command.arg("train").arg(config);
    command.arg("--runs-dir").arg(runs);
    command.arg("--stop-file").arg(stop);
    command.stdin(Stdio::null());
    detach(&mut command);
    command
}

#[cfg(windows)]
fn detach(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
    command
        .creation_flags(BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
}

#[cfg(unix)]
fn detach(command: &mut Command) {
    std::os::unix::process::CommandExt::process_group(command, 0);
}

/// End a process that is not our child.
fn kill(pid: u32) {
    let mut command = if cfg!(windows) {
        let mut command = Command::new("taskkill");
        command.args(["/F", "/PID"]);
        command
    } else {
        Command::new("kill")
    };
    command.arg(pid.to_string());
    command.stdout(Stdio::null()).stderr(Stdio::null());
    // If it fails there is nothing left to do: the job goes on showing as stopping.
    let _ = command.status();
}

/// How a training ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// To its end, or stopped by the player.
    Finished,
    /// It failed or was ended from outside, with this exit code if there is one to know.
    Broken(Option<i32>),
}

/// One training process, launched by this session or adopted from an earlier one.
pub struct TrainingJob {
    job: JobFile,
    job_path: PathBuf,
    root: PathBuf,
    /// None for an adopted trainer.
    child: Option<Child>,
    stop_requested_at: Option<SystemTime>,
    terminated: bool,
    /// Its files have been cleaned up.
    forgotten: bool,
}

impl TrainingJob {
    /// Launch `program` (this same one: `std::env::current_exe`) to train `config_path`.
    pub fn start(
        program: &Path,
        config_path: &Path,
        folders: &Folders,
        now: SystemTime,
    ) -> Result<Self, String> {
        let config = load_config(config_path)?;
        let since_1970 = now.duration_since(UNIX_EPOCH).unwrap_or_default();
        let started_at = since_1970.as_millis() as u64;
        let stem = folders.logs.join(format!("train-{started_at}"));
        let (log, stop) = (stem.with_extension("log"), stem.with_extension("stop"));
        let launch = |error: io::Error| format!("No se pudo lanzar el entrenamiento: {error}");
        fs::create_dir_all(&folders.logs).map_err(launch)?;
        let _ = fs::remove_file(&stop);
        // A file, never a pipe: it cannot fill up.
        let output = File::create(&log).map_err(launch)?;
        let errors = output.try_clone().map_err(launch)?;
        let child = trainer_command(program, config_path, &folders.runs, &stop)
            .current_dir(&folders.root)
            .stdout(output)
            .stderr(errors)
            .spawn()
            .map_err(launch)?;
        let job = Self {
            job: JobFile {
                format: JOB_FORMAT,
                pid: child.id(),
                started_at,
                name: config.name,
                total_steps: config.total_steps,
                config: config_path.to_owned(),
                log,
                stop,
                runs_dir: folders.runs.clone(),
                run: None,
            },
            job_path: folders.logs.join(JOB_FILE_NAME),
            root: folders.root.clone(),
            child: Some(child),
            stop_requested_at: None,
            terminated: false,
            forgotten: false,
        };
        job.save();
        Ok(job)
    }

    /// The trainer an earlier session launched, if it is still running. The files of one
    /// that has ended are removed.
    pub fn adopt(folders: &Folders, now: SystemTime) -> Option<Self> {
        let job_path = folders.logs.join(JOB_FILE_NAME);
        let text = fs::read(&job_path).ok()?;
        let data: serde_json::Value = serde_json::from_slice(&text).unwrap_or_default();
        if data.get("format").and_then(|format| format.as_u64()) == Some(1) {
            return None;
        }
        let Ok(job) = serde_json::from_value::<JobFile>(data) else {
            let _ = fs::remove_file(&job_path); // corrupt: nothing to adopt
            return None;
        };
        let stopping = job.stop.exists().then_some(now);
        let mut job = Self {
            job,
            job_path,
            root: folders.root.clone(),
            child: None,
            stop_requested_at: stopping,
            terminated: false,
            forgotten: false,
        };
        if job.job.format != JOB_FORMAT || !job.takes_the_lock(now) {
            job.forget();
            return None;
        }
        Some(job)
    }

    /// Whether the trainer is alive. One launched a moment ago may still be on its way to
    /// taking its lock.
    fn takes_the_lock(&self, now: SystemTime) -> bool {
        let started = UNIX_EPOCH + Duration::from_millis(self.job.started_at);
        let age = now.duration_since(started).unwrap_or_default();
        let deadline = Instant::now() + START_WAIT.saturating_sub(age);
        loop {
            if lock_is_held(&self.job.stop) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn save(&self) {
        // The training does not depend on this file.
        if let Ok(text) = serde_json::to_vec_pretty(&self.job) {
            let _ = write_atomic(&self.job_path, &text);
        }
    }

    /// The trainer ended: its job, stop and lock files are not needed any more. The job file
    /// may be by now that of a training launched from another window, which has to stay.
    fn forget(&mut self) {
        self.forgotten = true;
        let _ = fs::remove_file(&self.job.stop);
        let _ = fs::remove_file(lock_path(&self.job.stop));
        let saved = fs::read(&self.job_path).ok();
        let saved = saved.and_then(|text| serde_json::from_slice::<JobFile>(&text).ok());
        if saved.is_some_and(|saved| {
            (saved.pid, saved.started_at) == (self.job.pid, self.job.started_at)
        }) {
            let _ = fs::remove_file(&self.job_path);
        }
    }

    pub fn name(&self) -> &str {
        &self.job.name
    }

    pub fn total_steps(&self) -> u64 {
        self.job.total_steps
    }

    pub fn log_path(&self) -> &Path {
        &self.job.log
    }

    pub fn stop_path(&self) -> &Path {
        &self.job.stop
    }

    pub fn running(&mut self) -> bool {
        match &mut self.child {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => lock_is_held(&self.job.stop),
        }
    }

    /// How it ended, once it has. An adopted trainer leaves no exit code to this session, but
    /// the last thing they all do is to write their summary.
    pub fn outcome(&mut self) -> Option<Outcome> {
        if self.running() {
            return None;
        }
        let status = self.child.as_mut().and_then(|child| child.try_wait().ok()?);
        let finished = match status {
            Some(status) => status.success(),
            None => self.run().is_some_and(|run| run.summary().exists()),
        };
        let code = status.and_then(|status| status.code());
        Some(if finished {
            Outcome::Finished
        } else {
            Outcome::Broken(code)
        })
    }

    pub fn stopping(&mut self) -> bool {
        self.stop_requested_at.is_some() && self.running()
    }

    /// The run folder: the `Run: ...` line the trainer prints first or, failing that, the
    /// newest run created after the launch.
    pub fn run(&mut self) -> Option<RunPaths> {
        if let Some(root) = &self.job.run {
            return Some(RunPaths { root: root.clone() });
        }
        let mut head = Vec::new();
        if let Ok(file) = File::open(&self.job.log) {
            let _ = file.take(4096).read_to_end(&mut head);
        }
        let head = String::from_utf8_lossy(&head);
        let printed = head
            .split_inclusive('\n')
            .filter(|line| line.ends_with('\n'))
            .find_map(|line| Some(self.root.join(line.strip_prefix("Run:")?.trim())))
            .filter(|folder| folder.is_dir());
        let found = printed.or_else(|| {
            let run = RunPaths::latest(&self.job.runs_dir)?;
            let made = fs::metadata(&run.root).ok()?.modified().ok()?;
            (made >= self.started() - Duration::from_secs(2)).then_some(run.root)
        })?;
        self.job.run = Some(found.clone());
        if !self.forgotten {
            self.save(); // a later session needs to know the run too
        }
        Some(RunPaths { root: found })
    }

    /// Steps trained so far.
    pub fn steps(&mut self) -> u64 {
        self.run()
            .map_or(0, |run| last_metrics_steps(&run.metrics()))
    }

    pub fn elapsed(&self, now: SystemTime) -> Duration {
        now.duration_since(self.started()).unwrap_or_default()
    }

    fn started(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_millis(self.job.started_at)
    }

    /// How much of it is done, from 0 to 1.
    pub fn progress(&mut self) -> f64 {
        let total = self.job.total_steps.max(1);
        (self.steps() as f64 / total as f64).min(1.0)
    }

    /// «Entrenando: Demostración, 30 %, 3:12».
    pub fn status_line(&mut self, now: SystemTime) -> String {
        let name = player_name(&self.job.name).to_owned();
        if self.stopping() {
            return format!("Parando: {name}…");
        }
        match self.outcome() {
            Some(Outcome::Finished) => match self.run().and_then(|run| exam::grade(&run)) {
                // The player expects to race against it: say why not yet.
                Some(completed) if completed < exam::PASS => {
                    format!("{name}: acaba {completed} de {EVAL_TRACKS}, aún no corre")
                }
                _ => format!("Entrenamiento terminado: {name}"),
            },
            Some(Outcome::Broken(Some(code))) => format!("{name}: error ({code})"),
            Some(Outcome::Broken(None)) => format!("{name}: se cortó antes de acabar"),
            None => format!(
                "Entrenando: {name}, {:.0} %, {}",
                (100.0 * self.progress()).floor(),
                format_clock(self.elapsed(now))
            ),
        }
    }

    pub fn log_tail(&self, lines: usize) -> Vec<String> {
        let text = tail(&self.job.log, 1024);
        let all: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        all[all.len().saturating_sub(lines)..]
            .iter()
            .map(|&line| line.to_owned())
            .collect()
    }

    /// Ask the trainer to stop cleanly: it saves a checkpoint and the summary first.
    pub fn request_stop(&mut self, now: SystemTime) {
        if !self.running() || self.stop_requested_at.is_some() {
            return;
        }
        if fs::write(&self.job.stop, "stop\n").is_ok() {
            self.stop_requested_at = Some(now);
        }
    }

    /// Once in a while: end a trainer that ignores the stop file for too long, and clean up
    /// after one that has ended.
    pub fn update(&mut self, now: SystemTime) {
        if !self.running() {
            if !self.forgotten {
                self.forget();
            }
            return;
        }
        let overdue = self.stop_requested_at.is_some_and(|asked| {
            now.duration_since(asked)
                .is_ok_and(|waited| waited > STOP_WAIT)
        });
        if overdue && !self.terminated {
            match &mut self.child {
                // It may have just ended: then there is nothing to end.
                Some(child) => drop(child.kill()),
                None => kill(self.job.pid),
            }
            self.terminated = true;
        }
    }
}
