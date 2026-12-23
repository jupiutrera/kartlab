//! Sparks that show the charge of a drift: hot metal that goes from dull red to white.
//!
//! The colour follows the charge continuously through a ramp of palette inks: every spark picks
//! one of the two inks around the charge at random, in proportion, so the mix of the cloud moves
//! smoothly from one ink to the next. The colour is never the only signal: the rate, the size,
//! the life and the height of the sparks grow with the charge too, and at full charge they blink
//! and fly longer. Both views use this; after the release the exhaust flame uses the same ramp,
//! scaled by the push left.

use crate::palette::{Ink, ink};

/// Brick red, orange, amber, yellow, pale yellow, white: hotter and brighter each step. A dull
/// red would barely show on the asphalt at dusk.
pub const HEAT_RAMP: [Ink; 6] = [
    ink::RED,
    ink::ORANGE,
    ink::AMBER,
    ink::YELLOW,
    28,
    ink::WHITE,
];

/// Particles with this bit in their colour glow: dusk and night do not remap them. The ink is
/// `colour - EMISSIVE`.
pub const EMISSIVE: u8 = 64;

/// At full charge the hottest sparks alternate between the two top inks at this rate.
const FULL_BLINK_HZ: f64 = 10.0;

/// The particle colour of a glowing spark of this ink.
pub fn emissive(ink: Ink) -> u8 {
    ink + EMISSIVE
}

/// Where `heat` in [0, 1] falls on the ramp, as a position in [0, len - 1].
pub fn heat_position(heat: f64) -> f64 {
    heat.clamp(0.0, 1.0) * (HEAT_RAMP.len() - 1) as f64
}

/// The ink of one spark at this heat. `u` is uniform in [0, 1): the spark takes the hotter
/// neighbour of the heat with that probability.
pub fn heat_ink(heat: f64, u: f64) -> Ink {
    let position = heat_position(heat);
    let low = position as usize;
    if low >= HEAT_RAMP.len() - 1 {
        return HEAT_RAMP[HEAT_RAMP.len() - 1];
    }
    HEAT_RAMP[low + usize::from(u < position - low as f64)]
}

/// Expected luminance of the cloud at this heat, given that of each ink of the ramp.
pub fn mean_luminance(heat: f64, luminance: &[f64; HEAT_RAMP.len()]) -> f64 {
    let position = heat_position(heat);
    let low = (position as usize).min(HEAT_RAMP.len() - 2);
    luminance[low] + (luminance[low + 1] - luminance[low]) * (position - low as f64)
}

/// Like [`heat_ink`], but at full heat the top ink alternates with the one below it: a subtle
/// flicker that says "ready" without words.
pub fn blink_ink(heat: f64, time: f64, u: f64) -> Ink {
    if heat >= 1.0 && (time * FULL_BLINK_HZ * 2.0) as i64 % 2 == 0 {
        let top = HEAT_RAMP.len() - 1;
        return HEAT_RAMP[if u < 0.85 { top - 1 } else { top }];
    }
    heat_ink(heat, u)
}

/// How the sparks of a drift look at one charge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparkSpec {
    /// Sparks per second.
    pub rate: f64,
    /// Edge of a spark (m).
    pub size: f64,
    /// Mean life (s).
    pub life: f64,
    /// Mean vertical launch speed (m/s).
    pub lift: f64,
    /// Mean speed backwards (m/s).
    pub reach: f64,
}

/// `charge` 0 is the dead zone, 1 full.
pub fn spark_spec(charge: f64) -> SparkSpec {
    let c = charge.clamp(0.0, 1.0);
    let full = if c >= 1.0 { 1.0 } else { 0.0 };
    SparkSpec {
        rate: 10.0 + 58.0 * c,
        size: 0.08 + 0.06 * c,
        life: 0.16 + 0.22 * c + 0.08 * full,
        lift: 1.2 + 2.2 * c,
        reach: 2.0 + 2.5 * c + 1.5 * full,
    }
}

/// The exhaust flame while a push lasts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlameSpec {
    /// Puffs per second.
    pub rate: f64,
    /// Edge of a puff (m).
    pub size: f64,
    /// Life of a puff (s).
    pub life: f64,
    /// Speed backwards (m/s).
    pub speed: f64,
    /// Where on the ramp its colour falls, in [0, 1].
    pub heat: f64,
}

/// `level` is 1 at the release and 0 when the push ends; `charge` is the one the drift was
/// released with.
pub fn flame_spec(level: f64, charge: f64) -> FlameSpec {
    let level = level.clamp(0.0, 1.0);
    let charge = charge.clamp(0.0, 1.0);
    FlameSpec {
        rate: 90.0 * level * (0.5 + 0.5 * charge),
        size: 0.06 + 0.10 * level,
        life: 0.08 + 0.12 * level,
        speed: 2.0 + 5.0 * level,
        heat: 0.85 * charge * level, // never white: that is for the full charge
    }
}

/// A whole number of events for an expected count, without bias: `u` is uniform in [0, 1).
pub fn stochastic_count(expected: f64, u: f64) -> usize {
    (expected + u) as usize
}

/// A deterministic number in [0, 1) from integers, for views that keep no particles.
pub fn hash01(keys: &[i64]) -> f64 {
    keys.iter().fold(0.0, |h, &k| {
        let h = ((h + k as f64 + 1.0) * 12.9898 + 78.233).sin() * 43758.5453;
        h - h.floor()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{channels, rgb};

    fn luminance(ink: Ink) -> f64 {
        let [r, g, b] = channels(rgb(ink));
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    fn charges() -> Vec<f64> {
        (0..=20).map(|k| f64::from(k) / 20.0).collect()
    }

    fn grows(values: &[f64]) -> bool {
        values.windows(2).all(|pair| pair[0] < pair[1])
    }

    #[test]
    fn the_ramp_gets_brighter_step_by_step() {
        assert!(HEAT_RAMP.iter().all(|&ink| ink < 64));
        assert!(grows(&HEAT_RAMP.map(luminance)));
    }

    #[test]
    fn the_colour_grows_hotter_with_the_charge_without_steps() {
        let ramp = HEAT_RAMP.map(luminance);
        let mean: Vec<f64> = charges()
            .iter()
            .map(|&c| mean_luminance(c, &ramp))
            .collect();
        assert!(grows(&mean));
        let biggest = mean.windows(2).map(|p| p[1] - p[0]).fold(0.0, f64::max);
        assert!(biggest < 0.2 * (mean[20] - mean[0]));
        // The same through the sampling the sparks really use.
        let sampled: Vec<f64> = charges()
            .iter()
            .map(|&c| {
                (0..400)
                    .map(|k| luminance(heat_ink(c, (f64::from(k) + 0.5) / 400.0)))
                    .sum::<f64>()
                    / 400.0
            })
            .collect();
        assert!(sampled.windows(2).all(|p| p[0] < p[1] + 1e-9));
        assert!(sampled[0] < 0.5 * sampled[20]);
        assert_eq!(heat_ink(0.0, 0.5), HEAT_RAMP[0]);
        assert_eq!(heat_ink(1.0, 0.5), HEAT_RAMP[5]);
    }

    #[test]
    fn a_charge_in_between_mixes_its_two_neighbours() {
        let mut inks: Vec<Ink> = (0..50)
            .map(|k| heat_ink(0.5, f64::from(k) / 50.0))
            .collect();
        inks.sort_unstable();
        inks.dedup();
        assert_eq!(inks, [HEAT_RAMP[2], HEAT_RAMP[3]]);
    }

    #[test]
    fn only_a_full_charge_blinks() {
        let seen = |heat: f64| {
            let mut inks: Vec<Ink> = (0..40)
                .map(|t| blink_ink(heat, f64::from(t) / 100.0, 0.5))
                .collect();
            inks.sort_unstable();
            inks.dedup();
            inks
        };
        assert_eq!(seen(1.0), [HEAT_RAMP[5], HEAT_RAMP[4]]);
        assert_eq!(seen(0.6).len(), 1);
    }

    #[test]
    fn rate_size_life_and_height_grow_with_the_charge() {
        let specs: Vec<SparkSpec> = charges().into_iter().map(spark_spec).collect();
        let fields: [fn(&SparkSpec) -> f64; 5] =
            [|s| s.rate, |s| s.size, |s| s.life, |s| s.lift, |s| s.reach];
        for field in fields {
            assert!(grows(&specs.iter().map(field).collect::<Vec<_>>()));
        }
        assert!(specs[20].rate > 5.0 * specs[0].rate);
    }

    #[test]
    fn the_flame_grows_with_the_push_left() {
        let specs: Vec<FlameSpec> = (0..12)
            .map(|k| flame_spec(0.05 + 0.95 * f64::from(k) / 11.0, 1.0))
            .collect();
        let fields: [fn(&FlameSpec) -> f64; 5] =
            [|s| s.rate, |s| s.size, |s| s.life, |s| s.speed, |s| s.heat];
        for field in fields {
            assert!(grows(&specs.iter().map(field).collect::<Vec<_>>()));
        }
        assert_eq!(flame_spec(0.0, 1.0).rate, 0.0);
    }
}
