//! What the player's hands say: the same keys wherever somebody drives.

use crate::app::{Input, Key};
use crate::play::standings::Controls;

/// Steering and throttle from the arrows or WASD, and the drift from Shift or Space (steering
/// above zero turns left).
pub fn controls(input: &Input) -> Controls {
    let held = |arrow, letter| f64::from(u8::from(input.any_down(&[arrow, Key::Char(letter)])));
    Controls {
        steer: held(Key::Left, 'a') - held(Key::Right, 'd'),
        throttle: held(Key::Up, 'w') - held(Key::Down, 's'),
        drift: input.any_down(&[Key::Shift, Key::Space]),
    }
}
