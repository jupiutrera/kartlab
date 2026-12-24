//! What every page of the menu shares: settings, runs, the training and the way out.

use std::time::SystemTime;

use kart_core::rng::Rng;
use kart_core::tracksets::sample_train_seed;
use kart_train::run::RunPaths;

use super::dialog::{Act, Dialog};
use super::entries::{ENTRIES, Entry, Flow, Group, Launch};
use super::launch::{Deferred, Pending};
use super::{MenuOptions, Opener, tracks};
use crate::paths::Paths;
use crate::play::aitimes::AiTimes;
use crate::play::runs::checkpoints;
use crate::play::settings::{Game, Settings};
use crate::play::training::{Folders, TrainingJob, live_run};
use crate::play::versions::built_in;
use crate::play::{pilots, rival};

/// How long what was read from `runs/` is trusted (s).
const CACHE_SECONDS: f64 = 2.0;
/// How long the menu keeps showing that a training has finished (s).
const ENDED_SECONDS: f64 = 30.0;
/// The status line reads files of the training: not on every frame (s).
const STATUS_SECONDS: f64 = 0.25;
pub const NO_RUN_REASON: &str = "Entrena una IA primero";

/// Where a page wants to go.
pub enum Nav {
    /// One step back, or to the list.
    Back,
    /// The step is done: on to the next.
    Advance,
    /// Open the entry with this index.
    Open(usize),
    /// Show a submenu of the list.
    Into(Group),
    /// The last game again.
    Resume,
    /// Leave the program, asking about a training first.
    Leave,
    /// Leave the program without asking.
    Quit,
}

/// Something read from the disk, and when.
struct Cached<T>(Option<(f64, T)>);

impl<T> Cached<T> {
    fn get(&mut self, now: f64, read: impl FnOnce() -> T) -> &T {
        if self
            .0
            .as_ref()
            .is_none_or(|(at, _)| now - at > CACHE_SECONDS)
        {
            self.0 = None;
        }
        &self.0.get_or_insert_with(|| (now, read())).1
    }
}

pub struct Hub {
    pub paths: Paths,
    pub settings: Settings,
    pub trainer: std::path::PathBuf,
    pub opener: Opener,
    pub random: Rng,
    /// The random circuit on offer: the same one until the player asks for another.
    pub random_seed: u64,
    /// The evaluation circuit on offer.
    pub eval: usize,
    /// The clock of the menu: it stands still while a game is on screen.
    pub t: f64,
    /// Last known position of the mouse on the canvas.
    pub mouse: (i32, i32),
    /// The window of this session: the command line wins over the settings until the player
    /// changes them.
    pub scale: Option<u32>,
    pub fullscreen: bool,
    /// Whether there is sound in this session: `--mute` is not a setting.
    pub sound: bool,
    pub dialog: Option<Dialog>,
    pub nav: Option<Nav>,
    pub flow: Option<Flow>,
    /// The last game, if it can still be played, and what it is.
    pub last_game: Option<(Flow, String)>,
    pub ai_times: AiTimes,
    /// Without a player, what the AI does on each circuit is waited for.
    pub waits: bool,
    pub pending: Option<Deferred>,
    pub job: Option<TrainingJob>,
    /// "Parar y salir": leave once the trainer has saved.
    pub exit_when_stopped: bool,
    job_ended_at: Option<f64>,
    status: Option<(f64, String)>,
    runs: Cached<Vec<RunPaths>>,
    live: Cached<Option<RunPaths>>,
    latest: Cached<Option<RunPaths>>,
    /// Whether the AI has learned any circuit.
    pilots: Cached<bool>,
}

impl Hub {
    pub fn new(paths: Paths, options: MenuOptions) -> Self {
        let settings = Settings::load(&paths.settings());
        let mut random = Rng::new(options.seed);
        Self {
            scale: options.scale.or(settings.scale),
            fullscreen: options.fullscreen || settings.fullscreen,
            sound: settings.sound,
            settings,
            paths,
            trainer: options.trainer,
            opener: options.opener,
            random_seed: sample_train_seed(&mut random),
            random,
            eval: 0,
            t: 0.0,
            mouse: (-1, -1),
            dialog: None,
            nav: None,
            flow: None,
            last_game: None,
            ai_times: AiTimes::default(),
            waits: false,
            pending: None,
            job: None,
            exit_when_stopped: false,
            job_ended_at: None,
            status: None,
            runs: Cached(None),
            live: Cached(None),
            latest: Cached(None),
            pilots: Cached(None),
        }
    }

    pub fn save_settings(&self) {
        self.settings.save(&self.paths.settings());
    }

    pub fn folders(&self) -> Folders {
        Folders::in_root(&self.paths.root)
    }

    pub fn say(&mut self, title: &str, text: impl Into<String>) {
        self.dialog = Some(Dialog::message(title, &text.into()));
    }

    pub fn defer(&mut self, what: Pending) {
        self.pending = Some(Deferred { what, shown: false });
    }

    /// Forget what was read from the disk.
    pub fn invalidate(&mut self) {
        self.runs = Cached(None);
        self.live = Cached(None);
        self.latest = Cached(None);
        self.pilots = Cached(None);
        self.status = None;
    }

    // -- the last game ---------------------------------------------------------------------

    /// `flow` has started: it is what "Seguir" opens from now on, if it is a game.
    pub fn remember(&mut self, flow: &Flow) {
        if flow.entry.group == Some(Group::Play) && flow.against.is_none() {
            self.settings.last_game = Some(Game {
                mode: flow.entry.key.to_owned(),
                track: flow.track.clone(),
            });
            self.save_settings();
        }
    }

    /// Look whether the last game can still be played: its circuit may be gone, or its AI.
    pub fn find_last_game(&mut self) {
        self.last_game = self.settings.last_game.clone().and_then(|game| {
            let entry = ENTRIES.iter().find(|entry| {
                entry.key == game.mode && entry.group == Some(Group::Play) && entry.launch.is_some()
            })?;
            if self.disabled_reason(entry).is_some() {
                return None;
            }
            let track = tracks::resolve(&game.track, &self.paths, &mut self.random).ok()?;
            let flow = Flow {
                index: entry.steps.len(),
                track: game.track,
                ..Flow::new(entry)
            };
            Some((flow, format!("{} en {}", entry.short(), track.name)))
        });
    }

    // -- runs ------------------------------------------------------------------------------

    /// The runs with a saved version, newest first, and the AI of the game at the end.
    pub fn runs(&mut self) -> &[RunPaths] {
        let folder = self.paths.runs();
        let paths = &self.paths;
        self.runs.get(self.t, || {
            let mut found: Vec<RunPaths> = std::fs::read_dir(folder)
                .into_iter()
                .flatten()
                .filter_map(|entry| {
                    Some(RunPaths {
                        root: entry.ok()?.path(),
                    })
                })
                .filter(|run| run.config().exists() && !checkpoints(run).is_empty())
                .collect();
            found.sort_by(|a, b| b.root.cmp(&a.root));
            found.extend(built_in(paths));
            found
        })
    }

    pub fn run_names(&mut self) -> Vec<String> {
        self.runs().iter().map(name_of).collect()
    }

    /// The run chosen in the options, if it still has versions.
    pub fn chosen_run(&mut self) -> Option<RunPaths> {
        let wanted = self.settings.last_run.clone();
        self.runs()
            .iter()
            .find(|run| name_of(run) == wanted)
            .cloned()
    }

    /// The run the AI modes show: the chosen one, else the latest.
    pub fn current_run(&mut self) -> Option<RunPaths> {
        self.chosen_run().or_else(|| self.runs().first().cloned())
    }

    /// The run that races against the player: the chosen one, else the usual one.
    pub fn opponent(&mut self) -> Option<RunPaths> {
        self.chosen_run().or_else(|| rival::usual(&self.paths))
    }

    pub fn disabled_reason(&mut self, entry: &Entry) -> Option<&'static str> {
        if !entry.needs_run || self.current_run().is_some() {
            return None;
        }
        // One that has only learned a circuit can race too.
        let races = entry.launch == Some(Launch::Versus) && self.has_pilot();
        (!races).then_some(NO_RUN_REASON)
    }

    fn has_pilot(&mut self) -> bool {
        let paths = &self.paths;
        *self.pilots.get(self.t, || pilots::newest(paths).is_some())
    }

    /// A run being written right now, by a training of this menu or of anyone else.
    pub fn live_training(&mut self) -> Option<RunPaths> {
        let folder = self.paths.runs();
        self.live
            .get(self.t, || live_run(&folder, SystemTime::now()))
            .clone()
    }

    pub fn latest_run(&mut self) -> Option<RunPaths> {
        let folder = self.paths.runs();
        self.latest
            .get(self.t, || RunPaths::latest(&folder))
            .clone()
    }

    // -- the training ----------------------------------------------------------------------

    pub fn job_running(&mut self) -> bool {
        self.job.as_mut().is_some_and(TrainingJob::running)
    }

    pub fn training_alive(&mut self) -> bool {
        self.job_running() || self.live_training().is_some()
    }

    /// The line that says how the training goes; empty if there is nothing to say.
    pub fn status_line(&mut self) -> String {
        if let Some((at, line)) = &self.status
            && self.t - at < STATUS_SECONDS
        {
            return line.clone();
        }
        let ended_lately = self
            .job_ended_at
            .is_some_and(|at| self.t - at < ENDED_SECONDS);
        let ours = self.job.as_mut().and_then(|job| {
            (job.running() || ended_lately).then(|| job.status_line(SystemTime::now()))
        });
        let line = ours.unwrap_or_else(|| match self.live_training() {
            Some(_) => "Entrenando".to_owned(),
            None => String::new(),
        });
        self.status = Some((self.t, line.clone()));
        line
    }

    /// Say something new about the training at once.
    pub fn refresh_status(&mut self) {
        self.status = None;
    }

    /// Follow the training. True when the program can close after "Parar y salir".
    pub fn update(&mut self) -> bool {
        let Some(job) = &mut self.job else {
            return self.exit_when_stopped;
        };
        job.update(SystemTime::now());
        let running = job.running();
        if running {
            self.job_ended_at = None;
        } else if self.job_ended_at.is_none() {
            self.job_ended_at = Some(self.t);
            self.invalidate(); // a finished run has versions to show
        }
        self.exit_when_stopped && !running
    }

    /// Whether the program can close now. With a training of ours running, ask first.
    pub fn may_leave(&mut self) -> bool {
        if self.exit_when_stopped || !self.job_running() {
            return true;
        }
        let line = self
            .job
            .as_mut()
            .map_or_else(String::new, |job| job.status_line(SystemTime::now()));
        self.dialog = Some(Dialog::choice(
            "Entrenamiento en marcha",
            &format!("{line}\n¿Parar o dejar corriendo?"),
            &[
                ("Parar y salir", Some(Act::StopAndExit)),
                ("Dejar corriendo", Some(Act::LeaveRunning)),
                ("Cancelar", None),
            ],
        ));
        false
    }

    /// What the player answered in a dialog.
    pub fn act(&mut self, action: Act) {
        match action {
            Act::StopAndExit => {
                if let Some(job) = &mut self.job {
                    job.request_stop(SystemTime::now());
                    self.exit_when_stopped = true;
                    self.refresh_status();
                }
            }
            Act::LeaveRunning => self.nav = Some(Nav::Quit),
            Act::Train(config) => super::train::start(self, &config),
        }
    }
}

pub fn name_of(run: &RunPaths) -> String {
    let name = run.root.file_name().unwrap_or_default();
    name.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chosen_run_is_used_and_the_latest_is_the_default() {
        let folder = std::env::temp_dir().join(format!("kartlab-hub-{}", std::process::id()));
        for name in [
            "2026-01-01_0000_a",
            "2026-02-01_0000_b",
            "2026-03-01_0000_empty",
        ] {
            let checkpoints = folder.join("runs").join(name).join("checkpoints");
            std::fs::create_dir_all(&checkpoints).unwrap();
            std::fs::write(
                folder.join("runs").join(name).join("config.yaml"),
                "name: a\n",
            )
            .unwrap();
            if !name.ends_with("empty") {
                std::fs::write(checkpoints.join("model_000000000000.json"), "").unwrap();
            }
        }
        let mut hub = Hub::new(Paths::new(&folder), MenuOptions::default());
        let mut shown = |wanted: &str| {
            hub.settings.last_run = wanted.to_owned();
            name_of(&hub.current_run().unwrap())
        };
        assert_eq!(shown(""), "2026-02-01_0000_b");
        assert_eq!(shown("2026-01-01_0000_a"), "2026-01-01_0000_a");
        // One that is gone: the latest.
        assert_eq!(shown("borrado"), "2026-02-01_0000_b");
        std::fs::remove_dir_all(folder).unwrap();
    }
}
