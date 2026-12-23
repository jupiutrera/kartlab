//! The few numeric operations whose exact meaning matters (they mirror Python's).

use std::f64::consts::{PI, TAU};

/// Python's `a % b` for `b > 0`: the result is in [0, b).
#[inline]
pub fn modulo(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r < 0.0 {
        r + b
    } else {
        r + 0.0 // no negative zero
    }
}

/// `math.remainder(angle, tau)`: the angle in [-pi, pi].
#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    if (-PI..=PI).contains(&angle) {
        return angle;
    }
    let r = angle % TAU; // exact, with the sign of ``angle``
    if r > PI {
        r - TAU
    } else if r < -PI {
        r + TAU
    } else {
        r
    }
}

/// Python's `round(value, decimals)`: the nearest decimal to the exact value.
pub fn round_to(value: f64, decimals: usize) -> f64 {
    let text = format!("{value:.decimals$}");
    text.parse::<f64>().expect("a formatted number") + 0.0 // no negative zero
}

/// Index of the smallest value, the first one on a tie (`np.argmin`).
pub fn argmin(values: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, value) in values.into_iter().enumerate() {
        if value < best.1 {
            best = (i, value);
        }
    }
    best.0
}
