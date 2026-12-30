//! Noticing that the player drives the wrong way round.

use kart_core::kart::DT;
use kart_core::race::Racer;

/// It is said after this long (s): a spin or a turn takes less.
const AFTER: f64 = 1.0;
/// Slower than this (m/s) the kart goes nowhere.
const MOVING: f64 = 2.0;
/// The cosine of the angle with the road at which one goes backwards (120 degrees) and at which
/// one no longer does.
const BACKWARDS: f64 = -0.5;
const TURNED: f64 = 0.0;
/// Farther from the road than this many widths nothing tells which way is right.
const LOST: f64 = 3.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WrongWay {
    /// How long it has gone backwards (s).
    time: f64,
}

impl WrongWay {
    /// One step of the player at the wheel.
    pub fn follow(&mut self, racer: &Racer) {
        let along = racer.heading_error().cos();
        let near = racer.position.lateral.abs() < LOST * racer.track.width;
        if !near || along > TURNED {
            *self = Self::default();
        } else if self.age().is_some() || along < BACKWARDS && racer.speed() > MOVING {
            self.time += DT;
        }
    }

    /// How long it has been said (s), or `None` to say nothing. It stays until the kart turns
    /// round, even if it stops.
    pub fn age(&self) -> Option<f64> {
        (self.time >= AFTER).then_some(self.time - AFTER)
    }
}
