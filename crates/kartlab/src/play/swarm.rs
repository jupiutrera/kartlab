//! A swarm: many karts of several versions of the AI let loose at once, to see at a glance
//! which versions can drive.
//!
//! They do not see or touch each other. Each one explores as it did when it was training, so
//! the karts of a version do not all do the same, and one that leaves the road is out.

use std::sync::Arc;

use kart_core::env::{EnvConfig, KartEnv};
use kart_core::rng::Rng;
use kart_core::track::Track;
use kart_train::network::Activations;

use super::drivers::Version;

/// Versions shown and karts of each.
pub const GROUPS: usize = 4;
pub const PER_GROUP: usize = 50;
/// Physics steps between one kart of each version and the next.
const GAP: u32 = 6;
/// It ends after this long (s), even if some are still going.
pub const SECONDS: f64 = 90.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    /// Not on the road yet.
    Waiting,
    Driving,
    Out,
}

pub struct SwarmKart {
    /// Which of the versions drives it.
    pub group: usize,
    pub fate: Fate,
    env: KartEnv,
    rng: Rng,
    action: [f64; 2],
    phase: usize,
    /// How far it had got, and when, the last time it was farther than ever.
    best: (f64, f64),
}

impl SwarmKart {
    /// Where it is, or where it left the road.
    pub fn position(&self) -> (f64, f64) {
        (self.env.racer.kart.x, self.env.racer.kart.y)
    }

    /// The same along the road: the arc position and the lateral offset (m).
    pub fn place(&self) -> (f64, f64) {
        let position = &self.env.racer.position;
        (position.s, position.lateral)
    }

    pub fn laps(&self) -> u32 {
        self.env.racer.laps()
    }
}

pub struct Swarm {
    pub versions: Vec<Version>,
    pub karts: Vec<SwarmKart>,
    config: EnvConfig,
    steps: u32,
    seen: Vec<f32>,
    acts: Activations,
}

/// Four versions of a run to compare: the first, the last and two in between, evenly spread on
/// a logarithmic scale.
pub fn pick_versions(steps: &[u64]) -> Vec<u64> {
    let (Some(&first), Some(&last)) = (steps.first(), steps.last()) else {
        return Vec::new();
    };
    // The untrained version has no logarithm: the scale starts at the next one.
    let low = steps.iter().copied().find(|&s| s > 0).unwrap_or(1) as f64;
    let ratio = last.max(1) as f64 / low;
    let mut picked = vec![first];
    for k in 1..GROUPS - 1 {
        let target = low * ratio.powf(k as f64 / (GROUPS - 1) as f64);
        let far = |s: u64| (s.max(1) as f64 / target).ln().abs();
        let nearest = steps.iter().min_by(|&&a, &&b| far(a).total_cmp(&far(b)));
        picked.extend(nearest);
    }
    picked.push(last);
    picked.sort_unstable();
    picked.dedup();
    picked
}

impl Swarm {
    /// `config` is the environment the versions trained in.
    pub fn new(
        versions: Vec<Version>,
        track: &Arc<Track>,
        config: &EnvConfig,
    ) -> Result<Self, String> {
        let config = EnvConfig {
            random_start: false,
            ..config.clone()
        };
        let mut karts = Vec::with_capacity(versions.len() * PER_GROUP);
        for number in 0..PER_GROUP {
            for (group, version) in versions.iter().enumerate() {
                let expected = version.policy.policy.observations();
                if expected != config.observation_len() {
                    return Err(format!(
                        "el modelo espera {expected} observaciones y el entorno da {}",
                        config.observation_len()
                    ));
                }
                karts.push(SwarmKart {
                    group,
                    fate: Fate::Waiting,
                    env: KartEnv::new(config.clone(), Some(Arc::clone(track)), 0)?,
                    rng: Rng::from_seeds(&[group as u64, number as u64]),
                    action: [0.0; 2],
                    phase: 0,
                    best: (0.0, 0.0),
                });
            }
        }
        Ok(Self {
            seen: vec![0.0; config.observation_len()],
            acts: Activations::default(),
            versions,
            karts,
            config,
            steps: 0,
        })
    }

    /// Seconds since the first karts left.
    pub fn time(&self) -> f64 {
        f64::from(self.steps) / 60.0
    }

    /// Karts still going, those that have not left yet included.
    pub fn left(&self) -> usize {
        self.karts
            .iter()
            .filter(|kart| kart.fate != Fate::Out)
            .count()
    }

    /// The same, of one version.
    pub fn left_of(&self, group: usize) -> usize {
        let mine = self.karts.iter().filter(|kart| kart.group == group);
        mine.filter(|kart| kart.fate != Fate::Out).count()
    }

    pub fn is_over(&self) -> bool {
        self.time() >= SECONDS || self.left() == 0
    }

    /// One physics step for all of them.
    pub fn step(&mut self) {
        let limit = self.config.off_track_tolerance;
        let groups = self.versions.len();
        for (index, kart) in self.karts.iter_mut().enumerate() {
            let due = (index / groups) as u32 * GAP;
            match kart.fate {
                Fate::Out => continue,
                Fate::Waiting if self.steps < due => continue,
                Fate::Waiting => kart.fate = Fate::Driving,
                Fate::Driving => {}
            }
            if kart.phase == 0 {
                let policy = &self.versions[kart.group].policy.policy;
                kart.env.observe(&mut self.seen);
                let mean = policy.act(&self.seen, &mut self.acts);
                let explored = std::array::from_fn(|k| {
                    mean[k] + policy.log_std[k].exp() * kart.rng.normal() as f32
                });
                kart.action = kart.env.hold_action(explored);
            }
            kart.phase = (kart.phase + 1) % self.config.action_repeat;
            let racer = &mut kart.env.racer;
            racer.step(kart.action[0], kart.action[1]);
            if racer.progress.distance > kart.best.0 + self.config.stuck_progress {
                kart.best = (racer.progress.distance, racer.time);
            }
            let off = racer.position.lateral.abs() > racer.track.half_width + limit;
            if off || racer.time - kart.best.1 > self.config.stuck_seconds {
                kart.fate = Fate::Out;
            }
        }
        self.steps += 1;
    }
}
