//! What the player's hands say: the same keys wherever somebody drives.

use crate::app::{Input, Key};
use crate::play::keys::{Action, Keys};
use crate::play::standings::Controls;

/// Steering and throttle from the arrows, and the drift from Space (steering above zero turns
/// left). The `keys` of the player do the same.
pub fn controls(input: &Input, keys: &Keys) -> Controls {
    let held = |fixed, action| f64::from(u8::from(input.any_down(&[fixed, keys.of(action)])));
    Controls {
        steer: held(Key::Left, Action::Left) - held(Key::Right, Action::Right),
        throttle: held(Key::Up, Action::Accelerate) - held(Key::Down, Action::Brake),
        drift: input.any_down(&[Key::Space, keys.of(Action::Drift)]),
    }
}
