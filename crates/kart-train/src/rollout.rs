//! Driving to collect experience, and turning it into what the learner needs.
//!
//! The policy does not change while a batch of experience is collected, so each environment
//! drives its whole part on its own, in any thread. What mixes environments (the scale of the
//! rewards) is computed afterwards, step by step, as if they had driven in lockstep. The
//! result does not depend on the number of threads.

use kart_core::env::KartEnv;
use kart_core::rng::Rng;
use serde::{Deserialize, Serialize};

use crate::config::CurriculumStage;
use crate::network::Activations;
use crate::policy::Policy;

/// `ln(sqrt(2 pi))`, from the density of the normal distribution.
pub const LN_SQRT_TAU: f32 = 0.918_938_5;
const REWARD_LIMIT: f64 = 10.0;

/// A finished episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Episode {
    /// Step of the batch in which it ended.
    pub step: usize,
    pub reward: f64,
    pub length: u32,
    pub laps: u32,
}

/// What one environment lived in one batch, one entry per step.
#[derive(Clone, Debug, Default)]
pub struct Experience {
    /// One row per step and one more: what it sees after the last one.
    pub observations: Vec<f32>,
    /// One row per step.
    pub actions: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub rewards: Vec<f64>,
    /// The episode ended in this step.
    pub dones: Vec<bool>,
    /// When the time limit cut the episode, what the critic expected from there on; else 0.
    pub cut_values: Vec<f32>,
    /// The critic's estimate for each row of `observations`.
    pub values: Vec<f32>,
}

/// One environment with its own randomness.
pub struct Worker {
    env: KartEnv,
    noise: Rng,
    seen: Vec<f32>,
    acts: Activations,
    episode_reward: f64,
    episode_length: u32,
    pub experience: Experience,
    /// Episodes finished in the last batch.
    pub episodes: Vec<Episode>,
    /// First step of the last batch with a lap completed.
    pub first_lap: Option<usize>,
}

impl Worker {
    pub fn new(mut env: KartEnv, noise: Rng) -> Self {
        let mut seen = vec![0.0; env.config.observation_len()];
        env.observe(&mut seen);
        Self {
            env,
            noise,
            seen,
            acts: Activations::default(),
            episode_reward: 0.0,
            episode_length: 0,
            experience: Experience::default(),
            episodes: Vec::new(),
            first_lap: None,
        }
    }

    /// What changes from the next episode on (`None` keeps the current).
    pub fn enter(&mut self, stage: &CurriculumStage) {
        let config = &mut self.env.config;
        config.track_length = stage.track_length.unwrap_or(config.track_length);
        config.track_width = stage.track_width.unwrap_or(config.track_width);
        config.track_curviness = stage.track_curviness.unwrap_or(config.track_curviness);
        config.practice = stage.practice.unwrap_or(config.practice);
        config.off_track_penalty = stage.off_track_penalty.unwrap_or(config.off_track_penalty);
    }

    /// Drive `steps` steps with `policy`, exploring.
    pub fn collect(&mut self, policy: &Policy, steps: usize) -> Result<(), String> {
        let new = &mut self.experience;
        new.observations.clear();
        new.actions.clear();
        new.log_probs.clear();
        new.rewards.clear();
        new.dones.clear();
        new.cut_values.clear();
        self.episodes.clear();
        self.first_lap = None;
        for step in 0..steps {
            new.observations.extend_from_slice(&self.seen);
            let mut log_prob = 0.0;
            let action = new.actions.len();
            let best = policy.act(&self.seen, &mut self.acts);
            for (mean, log_std) in best.iter().zip(&policy.log_std) {
                let noise = self.noise.normal() as f32;
                new.actions.push(mean + log_std.exp() * noise);
                log_prob -= 0.5 * noise * noise + log_std + LN_SQRT_TAU;
            }
            let result = self.env.step(&new.actions[action..]);
            self.episode_reward += result.reward;
            self.episode_length += 1;
            let laps = self.env.racer.laps();
            if laps >= 1 && self.first_lap.is_none() {
                self.first_lap = Some(step);
            }
            let done = result.terminated || result.truncated;
            let mut cut_value = 0.0;
            if done {
                if result.truncated {
                    self.env.observe(&mut self.seen);
                    cut_value = policy.critic.forward(&self.seen, &mut self.acts)[0];
                }
                self.episodes.push(Episode {
                    step,
                    reward: self.episode_reward,
                    length: self.episode_length,
                    laps,
                });
                (self.episode_reward, self.episode_length) = (0.0, 0);
                self.env.reset(None)?;
            }
            self.env.observe(&mut self.seen);
            new.log_probs.push(log_prob);
            new.rewards.push(result.reward);
            new.dones.push(done);
            new.cut_values.push(cut_value);
        }
        new.observations.extend_from_slice(&self.seen);
        new.values.clear();
        let values = policy.critic.forward(&new.observations, &mut self.acts);
        new.values.extend_from_slice(values);
        Ok(())
    }
}

/// Mean and variance of numbers that arrive in groups.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunningStats {
    pub mean: f64,
    pub var: f64,
    pub count: f64,
}

impl Default for RunningStats {
    fn default() -> Self {
        Self {
            mean: 0.0,
            var: 1.0,
            count: 1e-4,
        }
    }
}

impl RunningStats {
    pub fn update(&mut self, group: &[f64]) {
        let count = group.len() as f64;
        let (mean, var) = moments(group.iter().copied());
        let delta = mean - self.mean;
        let total = self.count + count;
        let spread =
            self.var * self.count + var * count + delta * delta * self.count * count / total;
        self.mean += delta * count / total;
        self.var = spread / total;
        self.count = total;
    }
}

/// Mean and (population) variance.
pub fn moments(numbers: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let count = numbers.clone().count() as f64;
    let mean = numbers.clone().sum::<f64>() / count;
    let var = numbers.map(|x| (x - mean) * (x - mean)).sum::<f64>() / count;
    (mean, var)
}

/// Divides the rewards by the deviation of the discounted return, so that the critic always
/// learns numbers of a similar size.
#[derive(Clone, Debug)]
pub struct RewardScaler {
    pub stats: RunningStats,
    gamma: f64,
    /// Discounted return of the current episode of each environment.
    returns: Vec<f64>,
}

impl RewardScaler {
    pub fn new(envs: usize, gamma: f64) -> Self {
        Self {
            stats: RunningStats::default(),
            gamma,
            returns: vec![0.0; envs],
        }
    }

    /// Scale the rewards of one step, one per environment.
    fn scale(&mut self, rewards: &mut [f64], dones: impl Iterator<Item = bool>) {
        for (total, reward) in self.returns.iter_mut().zip(&*rewards) {
            *total = *total * self.gamma + reward;
        }
        self.stats.update(&self.returns);
        let deviation = (self.stats.var + 1e-8).sqrt();
        for (reward, (total, done)) in rewards.iter_mut().zip(self.returns.iter_mut().zip(dones)) {
            *reward = (*reward / deviation).clamp(-REWARD_LIMIT, REWARD_LIMIT);
            if done {
                *total = 0.0;
            }
        }
    }
}

/// A whole batch ready to learn from: one environment after another, one row per step.
#[derive(Clone, Debug, Default)]
pub struct Rollout {
    pub observations: Vec<f32>,
    pub actions: Vec<f32>,
    pub log_probs: Vec<f32>,
    /// How much better each action turned out than the critic expected.
    pub advantages: Vec<f32>,
    /// What the critic should have answered.
    pub returns: Vec<f32>,
    /// What it answered.
    pub values: Vec<f32>,
}

impl Rollout {
    /// Join what each environment lived. Without a `scaler` the rewards are used as they are.
    pub fn assemble(
        parts: &[&Experience],
        scaler: Option<&mut RewardScaler>,
        gamma: f64,
        gae_lambda: f64,
    ) -> Self {
        let steps = parts.first().map_or(0, |part| part.rewards.len());
        let mut rewards: Vec<Vec<f64>> = parts.iter().map(|part| part.rewards.clone()).collect();
        if let Some(scaler) = scaler {
            let mut row = vec![0.0; parts.len()];
            for step in 0..steps {
                row.iter_mut()
                    .zip(&rewards)
                    .for_each(|(x, env)| *x = env[step]);
                scaler.scale(&mut row, parts.iter().map(|part| part.dones[step]));
                rewards
                    .iter_mut()
                    .zip(&row)
                    .for_each(|(env, x)| env[step] = *x);
            }
        }
        let mut all = Self::default();
        for (part, rewards) in parts.iter().zip(&rewards) {
            let width = part.observations.len() / (steps + 1);
            all.observations
                .extend_from_slice(&part.observations[..steps * width]);
            all.actions.extend_from_slice(&part.actions);
            all.log_probs.extend_from_slice(&part.log_probs);
            all.values.extend_from_slice(&part.values[..steps]);
            let first = all.advantages.len();
            all.advantages.resize(first + steps, 0.0);
            let mut advantage = 0.0;
            for step in (0..steps).rev() {
                let goes_on = if part.dones[step] { 0.0 } else { 1.0 };
                let reward = rewards[step] + gamma * f64::from(part.cut_values[step]);
                let surprise = reward + gamma * f64::from(part.values[step + 1]) * goes_on
                    - f64::from(part.values[step]);
                advantage = surprise + gamma * gae_lambda * goes_on * advantage;
                all.advantages[first + step] = advantage as f32;
            }
        }
        all.returns = all
            .advantages
            .iter()
            .zip(&all.values)
            .map(|(advantage, value)| advantage + value)
            .collect();
        all
    }
}
