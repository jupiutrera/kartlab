//! Progress along the centerline and lap counting.
//!
//! Progress is the *net* distance driven along the centerline since the start: driving
//! backwards subtracts, so going back and forth over the line never adds up, and a lap only
//! counts the first time the net distance reaches another multiple of the length.

use crate::math::modulo;

#[derive(Clone, Copy, Debug)]
pub struct Progress {
    length: f64,
    s: f64,
    /// Net distance along the centerline since the start (m).
    pub distance: f64,
    /// Completed laps; never decreases.
    pub laps: u32,
}

impl Progress {
    pub fn new(track_length: f64, start_s: f64) -> Self {
        Self {
            length: track_length,
            s: modulo(start_s, track_length),
            distance: 0.0,
            laps: 0,
        }
    }

    /// The arc position up to which the distance is counted (m).
    pub fn s(&self) -> f64 {
        self.s
    }

    /// Move to arc position `s` and return the net distance gained (may be negative).
    pub fn update(&mut self, s: f64) -> f64 {
        let half = self.length / 2.0;
        let delta = modulo(s - self.s + half, self.length) - half;
        self.s = modulo(s, self.length);
        self.distance += delta;
        let laps = (self.distance / self.length).floor();
        if laps > f64::from(self.laps) {
            self.laps = laps as u32;
        }
        delta
    }

    /// Jump to `s` without counting the distance (e.g. a shortcut across the grass).
    pub fn rebase(&mut self, s: f64) {
        self.s = modulo(s, self.length);
    }

    /// Jump to `s` and add `delta` (never positive) to the net distance.
    ///
    /// Used for a branch switch at a level crossing, where `s` jumps along the centerline
    /// although the kart barely moved. The jump never credits anything.
    pub fn charge(&mut self, s: f64, delta: f64) {
        assert!(
            delta <= 0.0,
            "a jump can only subtract from the net distance"
        );
        self.s = modulo(s, self.length);
        self.distance += delta;
    }

    /// Fraction of the current lap already driven, in [0, 1).
    pub fn lap_fraction(&self) -> f64 {
        modulo(self.distance, self.length) / self.length
    }
}
