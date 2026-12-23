//! Spoiling what the AI senses, to show that it only knows the road through a few numbers.
//!
//! It goes between the observation and the policy. The environment, and so the training, knows
//! nothing about it.

use std::collections::VecDeque;

use kart_core::rng::Rng;
use kart_train::network::Activations;
use kart_train::policy::Policy;

/// Standard deviation of the noise, in rays that go from 0 to 1.
const NOISE: f64 = 0.15;
/// How old what it sees is with slow reflexes, in decisions (15 a second).
const DELAY: usize = 3;
/// How much closer an edge is moved to see whether the policy cares.
const NUDGE: f32 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trick {
    /// The rays of a side say the way is clear.
    BlindLeft,
    BlindRight,
    Noise,
    SlowReflexes,
}

impl Trick {
    pub const ALL: [Self; 4] = [
        Self::BlindLeft,
        Self::BlindRight,
        Self::Noise,
        Self::SlowReflexes,
    ];

    pub fn key(self) -> char {
        match self {
            Self::BlindLeft => '4',
            Self::BlindRight => '5',
            Self::Noise => '6',
            Self::SlowReflexes => '7',
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BlindLeft => "CIEGO IZQUIERDA",
            Self::BlindRight => "CIEGO DERECHA",
            Self::Noise => "RUIDO",
            Self::SlowReflexes => "REFLEJOS LENTOS",
        }
    }
}

/// The tricks being played on a driver.
#[derive(Clone, Debug)]
pub struct Sabotage {
    active: [bool; Trick::ALL.len()],
    rng: Rng,
    /// The last observations, oldest first.
    past: VecDeque<Vec<f32>>,
}

impl Default for Sabotage {
    fn default() -> Self {
        Self {
            active: Default::default(),
            rng: Rng::new(0),
            past: VecDeque::new(),
        }
    }
}

impl Sabotage {
    pub fn has(&self, trick: Trick) -> bool {
        self.active[trick as usize]
    }

    pub fn toggle(&mut self, trick: Trick) {
        self.active[trick as usize] ^= true;
        self.past.clear();
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The tricks being played.
    pub fn active(&self) -> impl Iterator<Item = Trick> {
        Trick::ALL.into_iter().filter(|&trick| self.has(trick))
    }

    /// Whether ray `index` of `rays` is blinded. They go from the right to the left.
    pub fn is_blind(&self, index: usize, rays: usize) -> bool {
        let middle = rays / 2;
        (self.has(Trick::BlindRight) && index < middle)
            || (self.has(Trick::BlindLeft) && index >= rays - middle)
    }

    /// Change what a policy is about to see: `rays` numbers from 0 (an edge right there) to 1
    /// (clear), and then the rest.
    pub fn spoil(&mut self, observation: &mut [f32], rays: usize) {
        if self.has(Trick::SlowReflexes) {
            self.past.push_back(observation.to_vec());
            if self.past.len() > DELAY + 1 {
                self.past.pop_front();
            }
            observation.copy_from_slice(&self.past[0]);
        }
        for (index, ray) in observation[..rays].iter_mut().enumerate() {
            if self.has(Trick::Noise) {
                let noise = (NOISE * self.rng.normal()) as f32;
                *ray = (*ray + noise).clamp(0.0, 1.0);
            }
            if self.is_blind(index, rays) {
                *ray = 1.0;
            }
        }
    }
}

/// The ray that moves the wheel the most when its edge comes closer: what the policy looks at.
pub fn looks_at(
    policy: &Policy,
    observation: &[f32],
    rays: usize,
    acts: &mut Activations,
) -> usize {
    let steer = policy.act(observation, acts)[0];
    let mut nudged = observation.to_vec();
    let mut most = (0, 0.0);
    for ray in 0..rays {
        nudged[ray] = observation[ray] - NUDGE;
        let change = (policy.act(&nudged, acts)[0] - steer).abs();
        nudged[ray] = observation[ray];
        if change > most.1 {
            most = (ray, change);
        }
    }
    most.0
}
