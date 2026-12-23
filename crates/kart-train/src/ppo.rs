//! Proximal policy optimisation: how the policy learns from a batch of experience.

use kart_core::rng::Rng;

use crate::config::PpoParams;
use crate::network::{Activations, Mlp};
use crate::policy::{ACTIONS, Policy};
use crate::rollout::{LN_SQRT_TAU, Rollout, moments};

/// Adam, for one list of parameters.
#[derive(Clone, Debug)]
struct Adam {
    mean: Vec<f32>,
    square: Vec<f32>,
}

impl Adam {
    const BETAS: (f64, f64) = (0.9, 0.999);
    const EPSILON: f32 = 1e-5;

    fn new(count: usize) -> Self {
        Self {
            mean: vec![0.0; count],
            square: vec![0.0; count],
        }
    }

    /// Move `params` against `gradient * scale`. `time` counts the updates, from 1.
    fn step(&mut self, params: &mut [f32], gradient: &[f32], scale: f32, rate: f64, time: i32) {
        let (b1, b2) = Self::BETAS;
        let rate = (rate / (1.0 - b1.powi(time))) as f32;
        let correction = (1.0 / (1.0 - b2.powi(time)).sqrt()) as f32;
        let (b1, b2) = (b1 as f32, b2 as f32);
        let moments = self.mean.iter_mut().zip(&mut self.square);
        for ((param, g), (mean, square)) in params.iter_mut().zip(gradient).zip(moments) {
            let g = g * scale;
            *mean += (g - *mean) * (1.0 - b1);
            *square = *square * b2 + g * g * (1.0 - b2);
            *param -= rate * *mean / (square.sqrt() * correction + Self::EPSILON);
        }
    }
}

/// One of the two networks while it learns.
struct Side {
    adam: Adam,
    gradient: Vec<f32>,
    acts: Activations,
    slope: Vec<f32>,
}

impl Side {
    fn new(network: &Mlp) -> Self {
        Self {
            adam: Adam::new(network.params.len()),
            gradient: vec![0.0; network.params.len()],
            acts: Activations::default(),
            slope: Vec::new(),
        }
    }
}

/// How the last update went. Averages over its minibatches, except `explained_variance`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UpdateStats {
    /// How far the policy moved from the one that collected the experience.
    pub approx_kl: f64,
    /// Fraction of samples that had moved past the clip range.
    pub clip_fraction: f64,
    pub value_loss: f64,
    /// 1 when the critic predicts the returns exactly, 0 when it is no better than a constant.
    pub explained_variance: f64,
}

pub struct Learner {
    params: PpoParams,
    actor: Side,
    critic: Side,
    log_std: Adam,
    updates: i32,
    batch: Rollout,
}

impl Learner {
    pub fn new(policy: &Policy, params: PpoParams) -> Self {
        Self {
            params,
            actor: Side::new(&policy.actor),
            critic: Side::new(&policy.critic),
            log_std: Adam::new(ACTIONS),
            updates: 0,
            batch: Rollout::default(),
        }
    }

    /// Improve `policy` with a batch of experience, in `n_epochs` passes.
    pub fn update(
        &mut self,
        policy: &mut Policy,
        rollout: &Rollout,
        learning_rate: f64,
        rng: &mut Rng,
    ) -> UpdateStats {
        self.update_in_order(policy, rollout, learning_rate, |order| shuffle(order, rng))
    }

    /// `update` with the samples of each pass in the order that `arrange` leaves them.
    pub fn update_in_order(
        &mut self,
        policy: &mut Policy,
        rollout: &Rollout,
        learning_rate: f64,
        mut arrange: impl FnMut(&mut [usize]),
    ) -> UpdateStats {
        let mut order: Vec<usize> = (0..rollout.actions.len()).collect();
        let mut stats = UpdateStats::default();
        let mut minibatches = 0.0;
        for _ in 0..self.params.n_epochs {
            arrange(&mut order);
            for chosen in order.chunks(self.params.batch_size) {
                self.pick(rollout, chosen);
                let part = self.learn(policy, learning_rate);
                stats.approx_kl += part.approx_kl;
                stats.clip_fraction += part.clip_fraction;
                stats.value_loss += part.value_loss;
                minibatches += 1.0;
            }
        }
        stats.approx_kl /= minibatches;
        stats.clip_fraction /= minibatches;
        stats.value_loss /= minibatches;
        let returns = rollout.returns.iter().map(|x| f64::from(*x));
        let errors = returns
            .clone()
            .zip(&rollout.values)
            .map(|(r, v)| r - f64::from(*v));
        stats.explained_variance = 1.0 - moments(errors).1 / moments(returns).1;
        stats
    }

    /// Copy the chosen samples together, with their advantages normalised.
    fn pick(&mut self, rollout: &Rollout, chosen: &[usize]) {
        let batch = &mut self.batch;
        let width = rollout.observations.len() / rollout.actions.len();
        batch.observations.clear();
        for &i in chosen {
            let row = &rollout.observations[i * width..(i + 1) * width];
            batch.observations.extend_from_slice(row);
        }
        fn copy<T: Copy>(to: &mut Vec<T>, from: &[T], chosen: &[usize]) {
            to.clear();
            to.extend(chosen.iter().map(|&i| from[i]));
        }
        copy(&mut batch.actions, &rollout.actions, chosen);
        copy(&mut batch.log_probs, &rollout.log_probs, chosen);
        copy(&mut batch.advantages, &rollout.advantages, chosen);
        copy(&mut batch.returns, &rollout.returns, chosen);
        if chosen.len() > 1 {
            let count = chosen.len() as f64;
            let (mean, var) = moments(batch.advantages.iter().map(|x| f64::from(*x)));
            let deviation = (var * count / (count - 1.0)).sqrt() + 1e-8;
            for advantage in &mut batch.advantages {
                *advantage = ((f64::from(*advantage) - mean) / deviation) as f32;
            }
        }
    }

    /// One step of gradient descent on the samples in `self.batch`.
    fn learn(&mut self, policy: &mut Policy, learning_rate: f64) -> UpdateStats {
        let Self {
            params,
            actor,
            critic,
            batch,
            ..
        } = self;
        let batch: &Rollout = batch;
        let ((log_std_gradient, mut stats), value_loss) = rayon::join(
            || actor_gradient(policy, batch, params, actor),
            || critic_gradient(policy, batch, params, critic),
        );
        stats.value_loss = value_loss;

        let square = |gradient: &[f32]| gradient.iter().map(|g| f64::from(g * g)).sum::<f64>();
        let norm =
            (square(&actor.gradient) + square(&critic.gradient) + square(&log_std_gradient)).sqrt();
        let scale = (params.max_grad_norm / (norm + 1e-6)).min(1.0) as f32;
        self.updates += 1;
        for (side, network) in [(actor, &mut policy.actor), (critic, &mut policy.critic)] {
            side.adam.step(
                &mut network.params,
                &side.gradient,
                scale,
                learning_rate,
                self.updates,
            );
        }
        self.log_std.step(
            &mut policy.log_std,
            &log_std_gradient,
            scale,
            learning_rate,
            self.updates,
        );
        stats
    }
}

/// The gradient of the clipped objective and of the entropy bonus. Returns the part of the
/// exploration noise; the network's is left in `side`.
fn actor_gradient(
    policy: &Policy,
    batch: &Rollout,
    params: &PpoParams,
    side: &mut Side,
) -> ([f32; ACTIONS], UpdateStats) {
    let count = batch.actions.len() as f32;
    let clip = params.clip_range as f32;
    let inverse_std = policy.log_std.map(|log_std| (-log_std).exp());
    let log_scale: f32 = policy.log_std.iter().map(|s| s + LN_SQRT_TAU).sum();
    let mut log_std_gradient = [-params.ent_coef as f32; ACTIONS];
    let (mut kl, mut clipped) = (0.0, 0);

    let means = policy.actor.forward(&batch.observations, &mut side.acts);
    side.slope.clear();
    for (i, mean) in means.as_chunks::<ACTIONS>().0.iter().enumerate() {
        // Distance of the action from the mean, in standard deviations.
        let away: [f32; ACTIONS] =
            std::array::from_fn(|k| (batch.actions[i][k] - mean[k]) * inverse_std[k]);
        let log_prob = -0.5 * away.iter().map(|z| z * z).sum::<f32>() - log_scale;
        let log_ratio = log_prob - batch.log_probs[i];
        let ratio = log_ratio.exp();
        kl += f64::from(ratio - 1.0 - log_ratio);
        let outside = (ratio - 1.0).abs() > clip;
        clipped += usize::from(outside);
        // Past the clip range, only what brings the policy back counts.
        let advantage = batch.advantages[i];
        let pushes_further = advantage * ratio >= advantage * ratio.clamp(1.0 - clip, 1.0 + clip);
        let slope = if outside && pushes_further {
            0.0
        } else {
            -advantage * ratio / count
        };
        for k in 0..ACTIONS {
            side.slope.push(slope * away[k] * inverse_std[k]);
            log_std_gradient[k] += slope * (away[k] * away[k] - 1.0);
        }
    }
    side.gradient.fill(0.0);
    policy.actor.backward(
        &batch.observations,
        &mut side.acts,
        &side.slope,
        &mut side.gradient,
    );
    let stats = UpdateStats {
        approx_kl: kl / f64::from(count),
        clip_fraction: clipped as f64 / f64::from(count),
        ..UpdateStats::default()
    };
    (log_std_gradient, stats)
}

/// The gradient of the critic's squared error, left in `side`. Returns that error.
fn critic_gradient(policy: &Policy, batch: &Rollout, params: &PpoParams, side: &mut Side) -> f64 {
    let count = batch.returns.len() as f32;
    let factor = 2.0 * params.vf_coef as f32 / count;
    let values = policy.critic.forward(&batch.observations, &mut side.acts);
    let mut loss = 0.0;
    side.slope.clear();
    for (value, target) in values.iter().zip(&batch.returns) {
        let error = value - target;
        loss += f64::from(error * error);
        side.slope.push(factor * error);
    }
    side.gradient.fill(0.0);
    policy.critic.backward(
        &batch.observations,
        &mut side.acts,
        &side.slope,
        &mut side.gradient,
    );
    loss / f64::from(count)
}

fn shuffle(order: &mut [usize], rng: &mut Rng) {
    for last in (1..order.len()).rev() {
        order.swap(last, rng.integers(last as u32 + 1) as usize);
    }
}
