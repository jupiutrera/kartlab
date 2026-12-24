//! The turbo of the start: who steps on the throttle just before the "¡YA!" leaves with a push,
//! the bigger the closer. Too soon there is no prize and no punishment.
//!
//! What it gives is known as soon as the pedal goes down, so it is shown at once with the sparks
//! of a drift of that level: cyan, yellow, magenta, or grey for too soon.

use kart_core::drift::DriftState;
use kart_core::kart::DT;
use kart_render::sparks::{level_age, level_of};

/// The longest time before the start (s) that gives each turbo, and its charge.
const TURBOS: [(f64, f64); 3] = [(0.2, 1.0), (0.45, 0.6), (0.8, 0.3)];

/// The throttle of the player during one countdown.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Launch {
    /// While the pedal is down: the charge it went down with, and how long ago (s).
    down: Option<(f64, f64)>,
}

impl Launch {
    /// One step of the countdown, `left` steps before the start. The level of the turbo if the
    /// pedal has just gone down in time for one.
    pub fn wait(&mut self, throttle: bool, left: u32) -> Option<usize> {
        self.down = match self.down {
            _ if !throttle => None,
            Some((charge, age)) => Some((charge, age + DT)),
            None => {
                let early = f64::from(left) * DT;
                let turbo = TURBOS.iter().find(|&&(longest, _)| early <= longest);
                let charge = turbo.map_or(0.0, |&(_, charge)| charge);
                self.down = Some((charge, 0.0));
                return Some(level_of(charge)).filter(|&level| level > 0);
            }
        };
        None
    }

    /// The race starts: the push goes to the kart, once.
    pub fn go(&mut self, drift: &mut DriftState) {
        if let Some((charge, _)) = self.down.take() {
            drift.launch(charge);
        }
    }

    /// What the wheels show meanwhile: a drift that goes nowhere, on the level of the turbo.
    pub fn sparks(&self) -> Option<DriftState> {
        let (charge, age) = self.down?;
        let mut drift = DriftState {
            active: true,
            ..DriftState::default()
        };
        let cfg = drift.params;
        if charge > 0.0 {
            drift.time = cfg.charge_delay + charge * (cfg.full_time - cfg.charge_delay);
            // The level begins when the pedal goes down, so its ring opens then.
            let since = level_age(&drift).map_or(0.0, |(_, age)| age);
            drift.time += age - since + 1e-6;
        }
        Some(drift)
    }
}
