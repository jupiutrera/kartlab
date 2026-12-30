//! A whole training: collect experience, learn from it, and keep a record in a run folder.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use kart_core::env::{EnvConfig, KartEnv};
use kart_core::rng::Rng;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use rayon::prelude::*;
use serde::Serialize;

use crate::config::{LrSchedule, TrainConfig};
use crate::evaluate::{EvalResult, eval_tracks, evaluate};
use crate::exam;
use crate::policy::{Policy, SavedPolicy};
use crate::ppo::{Learner, UpdateStats};
use crate::rollout::{Episode, Experience, RewardScaler, Rollout, Worker, moments};
use crate::run::{RunPaths, write_yaml};
use crate::system::lower_priority;

/// The averages in `metrics.csv` are over this many finished episodes.
const RECENT_EPISODES: usize = 100;

pub struct Options<'a> {
    pub runs_dir: &'a Path,
    /// Stop when this file exists (the menu's button creates it).
    pub stop_file: Option<&'a Path>,
    /// Stop when this becomes true (Ctrl+C).
    pub interrupted: &'a AtomicBool,
    pub threads: usize,
    pub quiet: bool,
}

/// Train as `config` says and return the folder with the results.
///
/// The result depends on the configuration and its seed, not on the number of threads.
pub fn train(config: &TrainConfig, options: &Options) -> Result<RunPaths, String> {
    if config.low_priority {
        lower_priority();
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map_err(|error| format!("no se pueden crear los hilos: {error}"))?
        .install(|| Training::new(config, options)?.run())
}

#[derive(Clone, Copy, Serialize)]
struct FirstLap {
    steps: u64,
    seconds: f64,
}

#[derive(Serialize)]
struct Summary {
    steps: u64,
    seconds: f64,
    interrupted: bool,
    first_lap: Option<FirstLap>,
    best_eval: Option<BestEval>,
}

#[derive(Serialize)]
struct BestEval {
    success_rate: f64,
    progress_mean: f64,
}

/// When something that is done every so many steps is due next.
struct Schedule<'a> {
    every: u64,
    extra: &'a [u64],
    next: u64,
}

impl<'a> Schedule<'a> {
    fn new(every: u64, extra: &'a [u64]) -> Self {
        let mut schedule = Self {
            every,
            extra,
            next: 0,
        };
        schedule.next = schedule.after(0);
        schedule
    }

    fn after(&self, steps: u64) -> u64 {
        let periodic = (steps / self.every + 1) * self.every;
        let extra = self.extra.iter().copied().filter(|at| *at > steps);
        extra.fold(periodic, u64::min)
    }

    /// The step it was due at, if the training has just reached it.
    fn due(&mut self, steps: u64) -> Option<u64> {
        let due = self.next;
        (steps >= due).then(|| {
            self.next = self.after(steps);
            due
        })
    }
}

struct Training<'a> {
    config: &'a TrainConfig,
    options: &'a Options<'a>,
    run: RunPaths,
    env_config: EnvConfig,
    /// It learns to drive any track, not one of them.
    any_track: bool,
    eval_tracks: Vec<(String, Arc<Track>)>,
    workers: Vec<Worker>,
    policy: Policy,
    learner: Learner,
    scaler: Option<RewardScaler>,
    rng: Rng,
    start: Instant,
    steps: u64,
    metrics: File,
    evals: File,
    recent: VecDeque<Episode>,
    episodes: usize,
    first_lap: Option<FirstLap>,
    best: Option<EvalResult>,
    /// Seconds of training when the progress was last printed.
    last_line: f64,
}

impl<'a> Training<'a> {
    fn new(config: &'a TrainConfig, options: &'a Options<'a>) -> Result<Self, String> {
        // Everything that can be wrong in the configuration fails before creating the folder.
        let (env_config, track) = config.env_config()?;
        let track = track.map(|name| resolve_track(&name)).transpose()?;
        let eval_tracks = eval_tracks(&config.eval_tracks)?;
        // The last number tells apart the sequences of the noise and of the learner. It cannot be
        // 0: numbers missing at the end count as zeros, and the environments use a single one.
        let workers = (0..config.n_envs as u64)
            .map(|i| {
                let env = KartEnv::new(env_config.clone(), track.clone(), config.seed + i)?;
                Ok(Worker::new(env, Rng::from_seeds(&[config.seed, i, 1])))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ppo = &config.ppo;
        let mut rng = Rng::from_seeds(&[config.seed, 0, 2]);
        let mut policy = Policy::new(
            env_config.observation_len(),
            env_config.action_len(),
            &ppo.net_arch,
            ppo.log_std_init,
            &mut rng,
        );
        if let Some(button) = policy.button() {
            policy.log_std[button] = ppo.button_log_std;
        }
        let run = RunPaths::create(config, options.runs_dir, options.threads)?;
        let metrics = table(
            &run.metrics(),
            "steps,time_s,steps_per_s,episodes,reward_mean,length_mean,laps_mean,lap_episodes,\
             approx_kl,clip_fraction,value_loss,explained_variance,std,learning_rate",
        )?;
        let evals = table(
            &run.evals(),
            "steps,time_s,success_rate,progress_mean,lap_time_mean,best",
        )?;
        Ok(Self {
            config,
            options,
            run,
            env_config,
            any_track: track.is_none(),
            eval_tracks,
            workers,
            learner: Learner::new(&policy, ppo.clone()),
            policy,
            scaler: config
                .normalize_reward
                .then(|| RewardScaler::new(config.n_envs, ppo.gamma)),
            rng,
            start: Instant::now(),
            steps: 0,
            metrics,
            evals,
            recent: VecDeque::new(),
            episodes: 0,
            first_lap: None,
            best: None,
            last_line: 0.0,
        })
    }

    /// Lower the noise to what `log_std_end` allows with this fraction of the training left.
    fn steady(&mut self, left: f32) {
        let ppo = &self.config.ppo;
        let Some(end) = ppo.log_std_end else { return };
        let most = end + (ppo.log_std_init - end) * left;
        let button = self.policy.button();
        for (k, log_std) in self.policy.log_std.iter_mut().enumerate() {
            if Some(k) != button {
                *log_std = log_std.min(most);
            }
        }
    }

    fn run(mut self) -> Result<RunPaths, String> {
        let config = self.config;
        self.say(format_args!("Run: {}", self.run.root.display()));
        let mut checkpoints = Schedule::new(config.checkpoint_every, &config.checkpoint_at);
        let mut evaluations = Schedule::new(config.eval_every, &[]);
        let mut stages = config.curriculum.clone();
        stages.sort_by_key(|stage| stage.from_steps);
        let mut stages = stages.into_iter().enumerate().peekable();
        if config.checkpoint_at.contains(&0) {
            self.save_checkpoint(0)?;
        }

        let mut stopped = false;
        while self.steps < config.total_steps && !stopped {
            while let Some((i, stage)) = stages.next_if(|(_, s)| s.from_steps <= self.steps) {
                for worker in &mut self.workers {
                    worker.enter(&stage);
                }
                self.say(format_args!(
                    "Currículo: etapa {i} desde {} pasos",
                    self.steps
                ));
            }

            let before = Instant::now();
            let rollout = self.collect()?;
            // A checkpoint is the policy that was driving when its step was reached, so it is
            // saved before learning from the batch that contains that step.
            let envs = config.n_envs as u64;
            if let Some(due) = checkpoints.due(self.steps) {
                self.save_checkpoint(due.next_multiple_of(envs))?;
            }
            if let Some(due) = evaluations.due(self.steps) {
                self.evaluate(due.next_multiple_of(envs))?;
            }
            let from = config.ppo.settle_from.min(self.steps);
            let left = 1.0 - (self.steps - from) as f64 / (config.total_steps - from) as f64;
            let learning_rate = match config.ppo.lr_schedule {
                LrSchedule::Constant => config.ppo.learning_rate,
                LrSchedule::Linear => config.ppo.learning_rate * left.max(0.0),
            };
            let stats =
                self.learner
                    .update(&mut self.policy, &rollout, learning_rate, &mut self.rng);
            self.steady(left.max(0.0) as f32);
            self.record(before, stats, learning_rate)?;
            stopped = self.asked_to_stop();
        }

        self.save_checkpoint(self.steps)?;
        if !stopped {
            self.evaluate(self.steps)?; // a stop is a deliberate cut: no final evaluation
        }
        self.keep_best()?;
        self.examine()?;
        let summary = Summary {
            steps: self.steps,
            seconds: self.seconds(),
            interrupted: stopped,
            first_lap: self.first_lap,
            best_eval: self.best.as_ref().map(|best| BestEval {
                success_rate: best.success_rate(),
                progress_mean: best.progress_mean(),
            }),
        };
        write_yaml(&self.run.summary(), &summary)?;
        Ok(self.run)
    }

    fn collect(&mut self) -> Result<Rollout, String> {
        let (policy, ppo) = (&self.policy, &self.config.ppo);
        self.workers
            .par_iter_mut()
            .try_for_each(|worker| worker.collect(policy, ppo.n_steps))?;
        let envs = self.workers.len() as u64;
        let first_lap = self.workers.iter().filter_map(|w| w.first_lap).min();
        if let (None, Some(step)) = (self.first_lap, first_lap) {
            let first = FirstLap {
                steps: self.steps + (step as u64 + 1) * envs,
                seconds: self.seconds(),
            };
            write_yaml(&self.run.first_lap(), &first)?;
            self.say(format_args!(
                "Primera vuelta completada: {} pasos, {} s",
                first.steps, first.seconds
            ));
            self.first_lap = Some(first);
        }
        self.steps += ppo.n_steps as u64 * envs;

        let mut finished: Vec<Episode> = self
            .workers
            .iter()
            .flat_map(|worker| worker.episodes.iter().copied())
            .collect();
        finished.sort_by_key(|episode| episode.step);
        self.episodes += finished.len();
        self.recent.extend(finished);
        let old = self.recent.len().saturating_sub(RECENT_EPISODES);
        self.recent.drain(..old);

        let parts: Vec<&Experience> = self.workers.iter().map(|w| &w.experience).collect();
        Ok(Rollout::assemble(
            &parts,
            self.scaler.as_mut(),
            ppo.gamma,
            ppo.gae_lambda,
        ))
    }

    /// One row of `metrics.csv`. `before` is when the last batch started.
    fn record(
        &mut self,
        before: Instant,
        stats: UpdateStats,
        learning_rate: f64,
    ) -> Result<(), String> {
        let batch = self.workers.len() * self.config.ppo.n_steps;
        let rate = batch as f64 / before.elapsed().as_secs_f64();
        let mean = |of: fn(&Episode) -> f64| moments(self.recent.iter().map(of)).0;
        let reward = mean(|episode| episode.reward);
        let laps = mean(|episode| f64::from(episode.laps));
        let length = mean(|episode| f64::from(episode.length));
        let with_laps = self.recent.iter().filter(|e| e.laps >= 1).count();
        let std = moments(self.policy.log_std.iter().map(|s| f64::from(s.exp()))).0;
        let time = self.start.elapsed().as_secs_f64();
        let steps = self.steps;
        writeln!(
            self.metrics,
            "{steps},{time:.2},{rate:.1},{},{reward:.4},{length:.1},{laps:.3},{with_laps},\
             {:.5},{:.4},{:.5},{:.4},{std:.4},{learning_rate:.3e}",
            self.episodes,
            stats.approx_kl,
            stats.clip_fraction,
            stats.value_loss,
            stats.explained_variance,
        )
        .map_err(|error| format!("no se puede escribir metrics.csv: {error}"))?;
        // There are many batches per second, too many to print them all.
        if time - self.last_line >= 1.0 || steps >= self.config.total_steps {
            self.last_line = time;
            self.say(format_args!(
                "{steps:>9} pasos  {time:5.0} s  {rate:6.0} pasos/s  recompensa {reward:8.2}  \
                 vueltas {laps:5.2}"
            ));
        }
        Ok(())
    }

    fn save_checkpoint(&self, steps: u64) -> Result<(), String> {
        self.save(steps, &self.run.checkpoint(steps))?;
        self.run.announce(steps, self.seconds())
    }

    fn save(&self, steps: u64, path: &Path) -> Result<(), String> {
        SavedPolicy {
            steps,
            policy: self.policy.clone(),
            reward_scale: self.scaler.as_ref().map(|scaler| scaler.stats),
        }
        .save(path)
    }

    /// The best policy is one more checkpoint, so that it can be seen among the others.
    fn keep_best(&self) -> Result<(), String> {
        if self.best.is_none() {
            return Ok(());
        }
        let best = SavedPolicy::load(&self.run.best_model())?;
        let checkpoint = self.run.checkpoint(best.steps);
        if checkpoint.exists() {
            return Ok(());
        }
        best.save(&checkpoint)
    }

    /// Evaluate on the reserved tracks and keep the policy if it is the best so far.
    fn evaluate(&mut self, steps: u64) -> Result<(), String> {
        if self.eval_tracks.is_empty() {
            return Ok(());
        }
        let result = evaluate(
            &self.policy,
            &self.eval_tracks,
            &self.env_config,
            self.config.eval_laps,
        )?;
        let (success, progress) = (result.success_rate(), result.progress_mean());
        let best = self
            .best
            .as_ref()
            .is_none_or(|best| result.is_better_than(best));
        let lap = result
            .lap_time_mean()
            .map_or(String::new(), |lap| format!("{lap:.2}"));
        writeln!(
            self.evals,
            "{steps},{:.1},{success:.3},{progress:.3},{lap},{}",
            self.seconds(),
            u8::from(best)
        )
        .map_err(|error| format!("no se puede escribir eval.csv: {error}"))?;
        self.say(format_args!(
            "Evaluación a {steps} pasos: éxito {:.0} %, avance {:.0} %{}",
            success * 100.0,
            progress * 100.0,
            if best { " (mejor)" } else { "" }
        ));
        if best {
            self.save(steps, &self.run.best_model())?;
            self.best = Some(result);
        }
        Ok(())
    }

    /// The best policy of one that learns any track takes the exam. It is short, so also after
    /// a stop.
    fn examine(&self) -> Result<(), String> {
        if !self.any_track || self.best.is_none() {
            return Ok(());
        }
        let model = self.run.best_model();
        let best = SavedPolicy::load(&model)?;
        let tracks = eval_tracks(&exam::tracks())?;
        let result = evaluate(&best.policy, &tracks, &self.env_config, exam::LAPS)?;
        exam::keep(&self.run, &model, &result)?;
        let completed = result.tracks.iter().filter(|track| track.success).count();
        self.say(format_args!(
            "Examen: completa {completed} de los {} circuitos de evaluación",
            tracks.len()
        ));
        Ok(())
    }

    fn asked_to_stop(&self) -> bool {
        let interrupted = self.options.interrupted.load(Ordering::Relaxed);
        let from_menu = self.options.stop_file.is_some_and(Path::exists);
        if interrupted {
            self.say(format_args!("Interrumpido: guardando el último checkpoint"));
        } else if from_menu {
            self.say(format_args!(
                "Parado desde el menú: guardando el último checkpoint"
            ));
        }
        interrupted || from_menu
    }

    /// Seconds since the training started, to one decimal.
    fn seconds(&self) -> f64 {
        (self.start.elapsed().as_secs_f64() * 10.0).round() / 10.0
    }

    fn say(&self, line: std::fmt::Arguments) {
        if !self.options.quiet {
            println!("{line}");
        }
    }
}

/// A new CSV file with its header, kept open to add rows.
fn table(path: &Path, header: &str) -> Result<File, String> {
    File::create(path)
        .and_then(|mut file| writeln!(file, "{header}").map(|()| file))
        .map_err(|error| format!("no se puede escribir {}: {error}", path.display()))
}
