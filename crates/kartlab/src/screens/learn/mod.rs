//! «La IA aprende tu circuito»: a training from nothing watched as a map, one attempt per
//! checkpoint, each getting a bit further until it drives the whole lap.
//!
//! The trainer runs on its own and does not wait: its attempts queue up and are drawn at the
//! same pace whether it has finished or not.

mod picture;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use kart_core::env::EnvConfig;
use kart_render::surface::Surface;
use kart_train::config::TrainConfig;
use kart_train::policy::SavedPolicy;
use kart_train::run::RunPaths;

use crate::app::{Activity, Context, Event, Key, MouseButton};
use crate::panels::map::CircuitMap;
use crate::paths::Paths;
use crate::play::pilots::{self, Attempt, Circuit, Plan, TOTAL_STEPS, Trainer};
use crate::play::rival;
use crate::play::runs::env_config;
use crate::play::settings::Settings;
use crate::play::training::{Folders, TrainingJob};
use crate::play::versions::load_best_version;
use crate::screens::menu::MenuScreen;
use crate::screens::viewer::{Mode, ViewerOptions, ViewerScreen};
use crate::sound::{Cue, Music};

pub const BUSY: &str = "Ya hay un entrenamiento en marcha";

/// Every attempt takes this long to draw, however long the training took (s).
const ATTEMPT_SECONDS: f64 = 1.2;
/// The last attempt stays this long before the verdict (s).
const HOLD_SECONDS: f64 = 0.8;
/// How often the checkpoint folder is looked at (s).
const LOOK_SECONDS: f64 = 0.2;
/// Without a window the screen waits for the trainer, but not for ever.
const PATIENCE: Duration = Duration::from_secs(600);

pub struct LearnOptions {
    pub circuit: Circuit,
    /// This same program, to train in its own process.
    pub program: PathBuf,
    pub total_steps: u64,
    /// `None`: as many as the trainer chooses.
    pub threads: Option<u16>,
}

impl LearnOptions {
    pub fn new(circuit: Circuit) -> Self {
        Self {
            circuit,
            program: std::env::current_exe().unwrap_or_else(|_| PathBuf::from("kartlab")),
            total_steps: TOTAL_STEPS,
            threads: None,
        }
    }
}

/// What the player is looking at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// It already knows the circuit: see how, learn again or leave.
    Known,
    /// The attempts, one after another.
    Learning,
    /// The verdict.
    Over { learned: bool },
    /// It could not be done.
    Failed,
}

/// What the finished training gave.
struct Verdict {
    /// Lap times of the best model's three clean laps.
    laps: Option<Vec<f64>>,
    /// The best model's own drive, the one highlighted at the end.
    best: Option<Attempt>,
}

pub struct LearnScreen {
    paths: Paths,
    options: LearnOptions,
    stage: Stage,
    /// The «stop learning?» box, with its chosen button.
    stopping: Option<usize>,
    /// Chosen button of the «it already knows it» box.
    choice: usize,
    trainer: Option<Trainer>,
    run: Option<RunPaths>,
    /// The environment and number of environments of the run.
    config: Option<(EnvConfig, usize)>,
    /// Steps of every attempt the training will leave.
    planned: Vec<u64>,
    attempts: Vec<Attempt>,
    verdict: Option<Verdict>,
    /// The reference model on this circuit: what there was before. Its first lap, as in every
    /// attempt, and the best of three, as in the verdict.
    before: Option<(Attempt, Option<f64>)>,
    /// The attempt on screen and how long it has been there (s).
    shown: usize,
    age: f64,
    since_look: f64,
    error: Vec<String>,
    map: CircuitMap,
}

/// The best of some laps.
fn fastest(laps: &[f64]) -> Option<f64> {
    laps.iter().copied().reduce(f64::min)
}

impl LearnScreen {
    /// An error is why the circuit cannot be learned, in words for the player.
    pub fn new(paths: &Paths, options: LearnOptions) -> Result<Self, String> {
        let mut screen = Self::blank(paths, options);
        screen.prepare()?;
        Ok(screen)
    }

    /// Like [`Self::new`], but the error is a box on the screen: for whoever opens it on top
    /// of another screen.
    pub fn open(paths: &Paths, options: LearnOptions) -> Self {
        let mut screen = Self::blank(paths, options);
        if let Err(error) = screen.prepare() {
            screen.fail(error.lines().map(str::to_owned).collect());
        }
        screen
    }

    fn blank(paths: &Paths, options: LearnOptions) -> Self {
        let map = CircuitMap::new(&options.circuit.track, picture::FIELD);
        Self {
            paths: paths.clone(),
            options,
            stage: Stage::Learning,
            stopping: None,
            choice: 0,
            trainer: None,
            run: None,
            config: None,
            planned: Vec::new(),
            attempts: Vec::new(),
            verdict: None,
            before: None,
            shown: 0,
            age: 0.0,
            since_look: 0.0,
            error: Vec::new(),
            map,
        }
    }

    fn prepare(&mut self) -> Result<(), String> {
        if let Some(refusal) = self.options.circuit.refusal() {
            return Err(refusal.to_owned());
        }
        self.before = self.reference();
        match pilots::specialist(&self.paths, &self.options.circuit.track) {
            Some(run) => {
                self.run = Some(run);
                self.stage = Stage::Known;
                Ok(())
            }
            None => self.train(),
        }
    }

    /// How the model of the races does here, if there is one.
    fn reference(&self) -> Option<(Attempt, Option<f64>)> {
        let run = rival::generalist(&self.paths)?;
        let version = load_best_version(&run).ok()?;
        let config = env_config(&run).ok()?;
        let track = &self.options.circuit.track;
        let first = pilots::attempt(&version.policy, track, &config).ok()?;
        let laps = pilots::clean_laps(&version.policy, track, &config);
        Some((first, laps.and_then(|laps| fastest(&laps))))
    }

    fn train(&mut self) -> Result<(), String> {
        let folders = Folders::in_root(&self.paths.root);
        if TrainingJob::adopt(&folders, SystemTime::now()).is_some() {
            return Err(BUSY.to_owned());
        }
        let plan = Plan {
            program: &self.options.program,
            total_steps: self.options.total_steps,
            threads: self.options.threads,
        };
        self.trainer = Some(Trainer::start(&self.paths, &self.options.circuit, &plan)?);
        self.run = None;
        self.config = None;
        self.planned.clear();
        self.attempts.clear();
        self.verdict = None;
        self.rewind();
        Ok(())
    }

    fn rewind(&mut self) {
        self.stage = Stage::Learning;
        self.shown = 0;
        self.age = 0.0;
        self.since_look = LOOK_SECONDS;
    }

    fn fail(&mut self, lines: Vec<String>) {
        self.trainer = None;
        self.stopping = None;
        self.error = lines;
        self.stage = Stage::Failed;
    }

    /// Drive the checkpoints that are ready, at most `limit` of them.
    fn gather(&mut self, limit: usize) {
        if self.run.is_none() {
            self.run = self.trainer.as_ref().and_then(Trainer::run);
        }
        let Some(run) = self.run.clone() else { return };
        if self.config.is_none() {
            // The trainer writes it as soon as it has made the folder.
            let Ok(config) = TrainConfig::load(&run.config()) else {
                return;
            };
            let Ok((env, _)) = config.env_config() else {
                return;
            };
            self.planned = pilots::planned_attempts(&run).unwrap_or_default();
            self.config = Some((env, config.n_envs));
        }
        let Some((env, envs)) = &self.config else {
            return;
        };
        for _ in 0..limit {
            let Some(&steps) = self.planned.get(self.attempts.len()) else {
                break;
            };
            let file = run.checkpoint(steps.next_multiple_of(*envs as u64));
            let driven = SavedPolicy::load(&file)
                .and_then(|policy| pilots::attempt(&policy, &self.options.circuit.track, env));
            match driven {
                Ok(attempt) => self.attempts.push(attempt),
                Err(_) => break,
            }
        }
    }

    /// The training is over: drive what is left and see whether the best model is up to it.
    fn judge(&mut self) {
        self.gather(usize::MAX);
        self.planned.truncate(self.attempts.len());
        let track = &self.options.circuit.track;
        let best = self.run.as_ref().zip(self.config.as_ref());
        let best = best.and_then(|(run, (env, _))| {
            let policy = SavedPolicy::load(&run.best_model()).ok()?;
            let laps = pilots::clean_laps(&policy, track, env);
            let drive = pilots::attempt(&policy, track, env).ok();
            Some(Verdict { laps, best: drive })
        });
        match best {
            Some(verdict) if !self.attempts.is_empty() => self.verdict = Some(verdict),
            _ => self.fail(vec!["El entrenamiento no dejó ningún modelo.".to_owned()]),
        }
    }

    /// See what the trainer has done since the last frame.
    fn follow(&mut self, ctx: &Context) {
        let Some(trainer) = &mut self.trainer else {
            // Seeing how it learned: a couple of attempts a frame, so that nothing stops.
            if self.stage == Stage::Learning && self.verdict.is_none() {
                let driven = self.attempts.len();
                if ctx.interactive {
                    self.gather(2);
                }
                let all = self.attempts.len() == self.planned.len();
                if !ctx.interactive || all || self.attempts.len() == driven {
                    self.judge();
                }
            }
            return;
        };
        if !ctx.interactive {
            trainer.wait(PATIENCE);
        }
        match trainer.finished() {
            None => {
                self.since_look += ctx.dt;
                if self.since_look >= LOOK_SECONDS {
                    self.since_look = 0.0;
                    self.gather(1);
                }
            }
            Some(true) => {
                if self.run.is_none() {
                    self.run = trainer.run();
                }
                self.judge();
                self.trainer = None;
                self.stopping = None;
            }
            Some(false) => {
                let tail = trainer.log_tail(5);
                self.fail(tail);
            }
        }
    }

    /// Time passes on the map.
    fn animate(&mut self, dt: f64) {
        if self.stage != Stage::Learning || self.attempts.is_empty() {
            return;
        }
        let last = self.shown + 1 >= self.planned.len();
        if self.shown >= self.attempts.len() {
            return;
        }
        self.age += dt;
        if self.age >= ATTEMPT_SECONDS && self.shown + 1 < self.attempts.len() {
            self.shown += 1;
            self.age = 0.0;
        } else if last && self.age >= ATTEMPT_SECONDS + HOLD_SECONDS {
            self.conclude();
        }
    }

    fn conclude(&mut self) {
        if let Some(verdict) = &self.verdict {
            self.shown = self.attempts.len().saturating_sub(1);
            self.age = ATTEMPT_SECONDS;
            self.stage = Stage::Over {
                learned: verdict.laps.is_some(),
            };
        }
    }

    /// Intro while learning: show what there is, without the drawing.
    fn skip(&mut self) {
        self.gather(usize::MAX);
        if self.trainer.is_none() && self.verdict.is_none() {
            self.judge();
        }
        self.shown = self.attempts.len().saturating_sub(1);
        self.age = ATTEMPT_SECONDS;
        self.conclude();
    }

    fn accept_choice(&mut self, choice: usize, ctx: &mut Context) {
        match choice {
            0 => self.rewind(),
            1 => {
                if let Err(error) = self.train() {
                    self.fail(vec![error]);
                }
            }
            _ => ctx.close(),
        }
    }

    fn accept_stop(&mut self, button: usize, ctx: &mut Context) {
        self.stopping = None;
        if button == 1 {
            // Dropping the trainer ends it.
            self.trainer = None;
            ctx.close();
        }
    }

    /// The specialist at the wheel.
    fn watch(&mut self, ctx: &mut Context) {
        let Some(run) = self.run.clone() else {
            return;
        };
        let settings = Settings::load(&self.paths.settings());
        let track = Arc::clone(&self.options.circuit.track);
        let options = ViewerOptions {
            mode: Some(Mode::Watch),
            embedded: true,
            variant: settings.light,
            tempo: settings.tempo.factor(),
            shakes: settings.shake,
            ..ViewerOptions::new(run, track)
        };
        match ViewerScreen::new(options) {
            Ok(screen) => ctx.open(Box::new(screen)),
            Err(error) => self.fail(vec![error]),
        }
    }

    fn race(&self, ctx: &mut Context) {
        if let Some(run) = self.run.clone() {
            let track = Arc::clone(&self.options.circuit.track);
            let menu = MenuScreen::race_against(self.paths.clone(), run, track);
            ctx.open(Box::new(menu));
        }
    }

    fn key(&mut self, key: Key, ctx: &mut Context) {
        if let Some(button) = self.stopping {
            match key {
                Key::Escape => self.stopping = None,
                Key::Left | Key::Right | Key::Up | Key::Down | Key::Tab => {
                    self.stopping = Some(1 - button);
                }
                key if key.is_accept() => self.accept_stop(button, ctx),
                _ => {}
            }
            return;
        }
        match self.stage {
            Stage::Known => match key {
                Key::Escape => ctx.close(),
                Key::Up | Key::Left => self.choice = (self.choice + 2) % 3,
                Key::Down | Key::Right | Key::Tab => self.choice = (self.choice + 1) % 3,
                key if key.is_accept() => self.accept_choice(self.choice, ctx),
                _ => {}
            },
            Stage::Learning => match key {
                Key::Escape if self.trainer.is_some() => self.stopping = Some(0),
                Key::Escape => ctx.close(),
                key if key.is_accept() => self.skip(),
                _ => {}
            },
            Stage::Over { learned } => match key {
                Key::Escape => ctx.close(),
                Key::Char('r') => self.rewind(),
                Key::Char('c') if learned => self.race(ctx),
                key if key.is_accept() && learned => self.watch(ctx),
                key if key.is_accept() => {
                    if let Err(error) = self.train() {
                        self.fail(vec![error]);
                    }
                }
                _ => {}
            },
            Stage::Failed => {
                if key == Key::Escape || key.is_accept() {
                    ctx.close();
                }
            }
        }
    }

    /// The buttons of the box on screen, if there is one.
    fn buttons(&self) -> &'static [&'static str] {
        if self.stopping.is_some() {
            &["Seguir", "Parar"]
        } else if self.stage == Stage::Known {
            &["Ver cómo aprendió", "Aprender otra vez", "Cancelar"]
        } else {
            &[]
        }
    }

    fn pointer(&mut self, pos: (i32, i32), clicked: bool, ctx: &mut Context) {
        let buttons = self.buttons();
        let under = picture::buttons(buttons.len())
            .take(buttons.len())
            .position(|rect| rect.contains(pos));
        let Some(under) = under else { return };
        if self.stopping.is_some() {
            self.stopping = Some(under);
            if clicked {
                self.accept_stop(under, ctx);
            }
        } else {
            self.choice = under;
            if clicked {
                self.accept_choice(under, ctx);
            }
        }
    }

    pub fn stage(&self) -> Stage {
        self.stage
    }

    /// Attempts driven so far.
    pub fn attempts(&self) -> &[Attempt] {
        &self.attempts
    }

    /// The attempt on the map, counting from 0.
    pub fn shown(&self) -> usize {
        self.shown
    }

    /// The run of the specialist, or of the training under way.
    pub fn run(&self) -> Option<&RunPaths> {
        self.run.as_ref()
    }

    /// The file the trainer holds a lock on while it lives.
    pub fn trainer_lock(&self) -> Option<PathBuf> {
        self.trainer.as_ref().map(Trainer::lock_file)
    }

    pub fn error(&self) -> &[String] {
        &self.error
    }
}

impl Activity for LearnScreen {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        let before = (self.stage, self.stopping, self.choice);
        match *event {
            Event::KeyDown(key) => self.key(key, ctx),
            Event::MouseMove(pos) => self.pointer(pos, false, ctx),
            Event::MouseDown(pos, MouseButton::Left) => self.pointer(pos, true, ctx),
            _ => {}
        }
        let now = (self.stage, self.stopping, self.choice);
        if *event == Event::KeyDown(Key::Escape) {
            ctx.sound.play(Cue::Back);
        } else if now.0 != before.0 {
            ctx.sound.play(Cue::Accept);
        } else if now != before {
            ctx.sound.play(Cue::Move);
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        ctx.sound.music(Music::Calm);
        let stage = self.stage;
        self.follow(ctx);
        // Time stands still behind a question.
        if self.stopping.is_none() {
            self.animate(ctx.dt);
        }
        if self.stage != stage && self.stage == (Stage::Over { learned: true }) {
            ctx.sound.play(Cue::Record);
        }
        self.paint(canvas, ctx.now);
    }
}
