//! Proximal policy optimisation: how the policy learns from a batch of experience.

use std::ops::Range;

use kart_core::rng::Rng;
use rayon::prelude::*;

use crate::config::PpoParams;
use crate::network::{Activations, Mlp};
use crate::policy::Policy;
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

/// Samples that go together through a network. A minibatch is cut in pieces of this size, which
/// different threads can take; the size is always the same so that the result is too.
const PIECE: usize = 512;

/// One of the two networks while it learns.
struct Side {
    adam: Adam,
    gradient: Vec<f32>,
    pieces: Vec<Piece>,
}

/// What a piece of a minibatch says about a network.
#[derive(Default)]
struct Piece {
    gradient: Vec<f32>,
    /// The part of the exploration noise.
    log_std: Vec<f32>,
    acts: Activations,
    slope: Vec<f32>,
    away: Vec<f32>,
    /// Sums over its samples.
    kl: f64,
    clipped: usize,
    value_loss: f64,
}

impl Side {
    fn new(network: &Mlp) -> Self {
        Self {
            adam: Adam::new(network.params.len()),
            gradient: vec![0.0; network.params.len()],
            pieces: Vec::new(),
        }
    }

    /// Work on each piece of a batch of `count` samples and add up their gradients.
    fn work(&mut self, count: usize, on: impl Fn(Range<usize>, &mut Piece) + Sync) {
        let size = self.gradient.len();
        self.pieces
            .resize_with(count.div_ceil(PIECE), Piece::default);
        self.pieces
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, piece)| {
                piece.gradient.clear();
                piece.gradient.resize(size, 0.0);
                on(i * PIECE..count.min((i + 1) * PIECE), piece);
            });
        self.gradient.fill(0.0);
        for piece in &self.pieces {
            for (sum, part) in self.gradient.iter_mut().zip(&piece.gradient) {
                *sum += part;
            }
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
            log_std: Adam::new(policy.actions()),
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
        let mut order: Vec<usize> = (0..rollout.log_probs.len()).collect();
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
        let samples = rollout.log_probs.len();
        for (to, from) in [
            (&mut batch.observations, &rollout.observations),
            (&mut batch.actions, &rollout.actions),
        ] {
            let width = from.len() / samples;
            to.clear();
            for &i in chosen {
                to.extend_from_slice(&from[i * width..(i + 1) * width]);
            }
        }
        fn copy<T: Copy>(to: &mut Vec<T>, from: &[T], chosen: &[usize]) {
            to.clear();
            to.extend(chosen.iter().map(|&i| from[i]));
        }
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
) -> (Vec<f32>, UpdateStats) {
    let samples = batch.log_probs.len();
    let actions = policy.actions();
    let width = policy.observations();
    let count = samples as f32;
    let clip = params.clip_range as f32;
    let inverse_std: Vec<f32> = policy.log_std.iter().map(|s| (-s).exp()).collect();
    let log_scale: f32 = policy.log_std.iter().map(|s| s + LN_SQRT_TAU).sum();
    side.work(samples, |range, piece| {
        let observations = &batch.observations[range.start * width..range.end * width];
        let means = policy.means(observations, &mut piece.acts);
        piece.slope.clear();
        piece.log_std.clear();
        piece.log_std.resize(actions, 0.0);
        // Distance of the action from the mean, in standard deviations.
        let away = &mut piece.away;
        away.resize(actions, 0.0);
        (piece.kl, piece.clipped) = (0.0, 0);
        for (i, mean) in range.clone().zip(means.chunks_exact(actions)) {
            let action = &batch.actions[i * actions..(i + 1) * actions];
            for k in 0..actions {
                away[k] = (action[k] - mean[k]) * inverse_std[k];
            }
            let log_prob = -0.5 * away.iter().map(|z| z * z).sum::<f32>() - log_scale;
            let log_ratio = log_prob - batch.log_probs[i];
            let ratio = log_ratio.exp();
            piece.kl += f64::from(ratio - 1.0 - log_ratio);
            let outside = (ratio - 1.0).abs() > clip;
            piece.clipped += usize::from(outside);
            // Past the clip range, only what brings the policy back counts.
            let advantage = batch.advantages[i];
            let pushes_further =
                advantage * ratio >= advantage * ratio.clamp(1.0 - clip, 1.0 + clip);
            let slope = if outside && pushes_further {
                0.0
            } else {
                -advantage * ratio / count
            };
            for k in 0..actions {
                piece.slope.push(slope * away[k] * inverse_std[k]);
                piece.log_std[k] += slope * (away[k] * away[k] - 1.0);
            }
            if let Some(button) = policy.button() {
                // The slope of tanh, from its value.
                let first = piece.slope.len() - actions;
                piece.slope[first + button] *= 1.0 - mean[button] * mean[button];
            }
        }
        policy.actor.backward(
            observations,
            &mut piece.acts,
            &piece.slope,
            &mut piece.gradient,
        );
    });
    let mut log_std = vec![-params.ent_coef as f32; actions];
    let mut stats = UpdateStats::default();
    for piece in &side.pieces {
        for (sum, part) in log_std.iter_mut().zip(&piece.log_std) {
            *sum += part;
        }
        stats.approx_kl += piece.kl / f64::from(count);
        stats.clip_fraction += piece.clipped as f64 / f64::from(count);
    }
    if let Some(button) = policy.button() {
        log_std[button] = 0.0; // the button is always tried as much
    }
    (log_std, stats)
}

/// The gradient of the critic's squared error, left in `side`. Returns that error.
fn critic_gradient(policy: &Policy, batch: &Rollout, params: &PpoParams, side: &mut Side) -> f64 {
    let samples = batch.returns.len();
    let width = policy.observations();
    let factor = 2.0 * params.vf_coef as f32 / samples as f32;
    side.work(samples, |range, piece| {
        let observations = &batch.observations[range.start * width..range.end * width];
        let values = policy.critic.forward(observations, &mut piece.acts);
        piece.value_loss = 0.0;
        piece.slope.clear();
        for (value, target) in values.iter().zip(&batch.returns[range]) {
            let error = value - target;
            piece.value_loss += f64::from(error * error);
            piece.slope.push(factor * error);
        }
        policy.critic.backward(
            observations,
            &mut piece.acts,
            &piece.slope,
            &mut piece.gradient,
        );
    });
    side.pieces
        .iter()
        .map(|piece| piece.value_loss)
        .sum::<f64>()
        / samples as f64
}

fn shuffle(order: &mut [usize], rng: &mut Rng) {
    for last in (1..order.len()).rev() {
        order.swap(last, rng.integers(last as u32 + 1) as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The objective of the actor without the entropy bonus, as the papers write it.
    fn objective(policy: &Policy, batch: &Rollout, clip: f64) -> f64 {
        let actions = policy.actions();
        let mut acts = Activations::default();
        let means = policy.means(&batch.observations, &mut acts);
        let samples = batch.log_probs.len();
        let loss = (0..samples).map(|i| {
            let log_prob: f64 = (0..actions)
                .map(|k| {
                    let log_std = f64::from(policy.log_std[k]);
                    let gap = f64::from(batch.actions[i * actions + k] - means[i * actions + k]);
                    let away = gap / log_std.exp();
                    -0.5 * away * away - log_std - f64::from(LN_SQRT_TAU)
                })
                .sum();
            let ratio = (log_prob - f64::from(batch.log_probs[i])).exp();
            let advantage = f64::from(batch.advantages[i]);
            -(advantage * ratio).min(advantage * ratio.clamp(1.0 - clip, 1.0 + clip))
        });
        loss.sum::<f64>() / samples as f64
    }

    /// With the drift button, and with a batch cut in several pieces.
    #[test]
    fn the_gradient_of_the_actor_is_that_of_its_objective() {
        let mut rng = Rng::new(3);
        let mut policy = Policy::new(5, 3, &[8], -0.5, &mut rng);
        // Far from its first guess, where the button is not in the straight part of tanh.
        for param in &mut policy.actor.params {
            *param += 0.4 * rng.normal() as f32;
        }
        let samples = 2 * PIECE + 100;
        let mut normal = |count: usize, size: f64| -> Vec<f32> {
            (0..count).map(|_| (size * rng.normal()) as f32).collect()
        };
        let batch = Rollout {
            observations: normal(samples * 5, 0.5),
            actions: normal(samples * 3, 0.8),
            log_probs: normal(samples, 0.3).iter().map(|x| x - 3.0).collect(),
            advantages: normal(samples, 1.0),
            ..Rollout::default()
        };
        let params = PpoParams::default();
        let mut side = Side::new(&policy.actor);
        let (log_std, _) = actor_gradient(&policy, &batch, &params, &mut side);
        assert_eq!(side.pieces.len(), 3);
        assert_eq!(log_std[2], 0.0);
        let largest = side.gradient.iter().fold(0f32, |m, g| m.max(g.abs()));
        let count = policy.actor.params.len();
        let nudge = 2e-3;
        for index in (0..count).step_by(3) {
            let at = |change: f32| {
                let mut moved = policy.clone();
                moved.actor.params[index] += change;
                objective(&moved, &batch, params.clip_range)
            };
            let slope = (at(nudge) - at(-nudge)) / f64::from(2.0 * nudge);
            let error = (slope - f64::from(side.gradient[index])).abs();
            assert!(
                error < 0.02 * f64::from(largest),
                "parameter {index}: {slope} instead of {}",
                side.gradient[index]
            );
        }
    }
}
