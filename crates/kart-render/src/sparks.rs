//! Sparks that tell how big the turbo of a drift is: cyan, yellow and magenta.
//!
//! The push grows little by little with the time swept, but a player on the way into a bend needs
//! an answer at a glance, so the picture has three levels, each with a colour and a shape of its
//! own: a dot, a cross and a star. The rate, the size, the life and the height of the sparks grow
//! with the charge too. At the last level, the biggest push there is, they blink. Both views use
//! this, and after the release the flame, its trail and the speed keep the colour that was won.

use kart_core::drift::DriftState;

use crate::palette::{Ink, ink};

/// How many levels there are.
pub const LEVELS: usize = 3;

/// The main ink of each level and the one that goes with it: cyan, yellow and magenta. They stand
/// out from the asphalt and from each other, also for who does not tell red from green.
pub const LEVEL_INKS: [[Ink; 2]; LEVELS] = [[43, ink::SKY_LOW], [ink::YELLOW, 28], [53, ink::PINK]];

/// The first sparks, before there is anything to win.
pub const DULL: Ink = ink::STONE_LIGHT;

/// The charge from which each level counts. The first one begins as soon as there is a push.
const LEVEL_FROM: [f64; LEVELS] = [0.0, 0.45, 1.0];

/// Particles with this bit in their colour glow: dusk and night do not remap them. The ink is
/// `colour - EMISSIVE`.
pub const EMISSIVE: u8 = 64;

/// At the last level the two inks alternate at this rate.
const BLINK_HZ: f64 = 6.0;

/// How long the ring that opens around the kart at every new level lasts (s).
pub const RING_SECONDS: f64 = 0.2;

/// The particle colour of a glowing spark of this ink.
pub fn emissive(ink: Ink) -> u8 {
    ink + EMISSIVE
}

/// The level of a charge: 0 while there is nothing to win, then 1 to [`LEVELS`].
pub fn level_of(charge: f64) -> usize {
    if charge <= 0.0 {
        return 0;
    }
    LEVEL_FROM.iter().filter(|&&from| charge >= from).count()
}

/// The level of a sweep and the time since it was reached (s); `None` before the first one.
pub fn level_age(drift: &DriftState) -> Option<(usize, f64)> {
    let level = level_of(drift.charge());
    let from = LEVEL_FROM[level.checked_sub(1)?];
    let cfg = &drift.params;
    let start = cfg.charge_delay + from * (cfg.full_time - cfg.charge_delay);
    Some((level, (drift.time - start).max(0.0)))
}

/// The charge a push was won with.
pub fn push_charge(drift: &DriftState) -> f64 {
    (drift.push_speed / drift.params.boost_speed.max(1e-9)).min(1.0)
}

/// The main ink of a level.
pub fn level_ink(level: usize) -> Ink {
    level.checked_sub(1).map_or(DULL, |k| LEVEL_INKS[k][0])
}

/// The colour of the push that a kart has at this moment.
pub fn push_ink(drift: &DriftState) -> Option<Ink> {
    drift
        .pushing()
        .then(|| level_ink(level_of(push_charge(drift))))
}

/// The ink of one spark of a level; `u` is uniform in [0, 1).
pub fn spark_ink(level: usize, u: f64) -> Ink {
    level
        .checked_sub(1)
        .map_or(DULL, |k| LEVEL_INKS[k][usize::from(u >= 0.7)])
}

/// The ink of what shines on the kart itself. At the last level it beats: that says "ready"
/// without words.
pub fn glow_ink(level: usize, time: f64) -> Ink {
    let beat = level == LEVELS && (time * BLINK_HZ * 2.0) as i64 % 2 == 1;
    spark_ink(level, if beat { 1.0 } else { 0.0 })
}

/// What a spark looks like: the level can be told without its colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shape {
    #[default]
    Dot,
    Cross,
    Star,
    /// A square without its corners: smoke and flame.
    Puff,
}

pub fn shape_of(level: usize) -> Shape {
    match level {
        0 | 1 => Shape::Dot,
        2 => Shape::Cross,
        _ => Shape::Star,
    }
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
        size: 0.09 + 0.05 * c + 0.03 * level_of(c) as f64,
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
}

/// `level` is 1 at the release and 0 when the push ends; `charge` is the one the drift was
/// released with.
pub fn flame_spec(level: f64, charge: f64) -> FlameSpec {
    let level = level.clamp(0.0, 1.0);
    let charge = charge.clamp(0.0, 1.0);
    FlameSpec {
        rate: 90.0 * level * (0.5 + 0.5 * charge),
        size: 0.08 + 0.12 * level,
        life: 0.08 + 0.12 * level,
        speed: 2.0 + 5.0 * level,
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

    fn charges() -> Vec<f64> {
        (0..=20).map(|k| f64::from(k) / 20.0).collect()
    }

    fn grows(values: &[f64]) -> bool {
        values.windows(2).all(|pair| pair[0] < pair[1])
    }

    /// Red, green and blue as amounts of light.
    fn light(ink: Ink) -> [f64; 3] {
        channels(rgb(ink)).map(|c| {
            let c = c / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
    }

    fn times(matrix: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        matrix.map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
    }

    /// The contrast between two inks as the accessibility guidelines measure it, 1 to 21.
    fn contrast(a: Ink, b: Ink) -> f64 {
        let [a, b] = [a, b].map(|ink| {
            let [r, g, b] = light(ink);
            0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
        });
        a.max(b) / a.min(b)
    }

    /// The light seen by who lacks the red, the green or the blue cones (Machado, 2009).
    const EYES: [[[f64; 3]; 3]; 4] = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
    ];

    /// CIE L*a*b*: distances in it are differences for the eye. Over 2 they are seen side by
    /// side, over 10 at a glance.
    fn lab(light: [f64; 3]) -> [f64; 3] {
        let to_xyz = [
            [0.4124, 0.3576, 0.1805],
            [0.2126, 0.7152, 0.0722],
            [0.0193, 0.1192, 0.9505],
        ];
        let [x, y, z] = times(to_xyz, light.map(|c| c.clamp(0.0, 1.0)));
        let f = |t: f64| {
            if t > 0.008856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            }
        };
        let (x, y, z) = (f(x / 0.95047), f(y), f(z / 1.08883));
        [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
    }

    #[test]
    fn every_level_stands_out_from_the_asphalt() {
        for [main, second] in LEVEL_INKS {
            assert!(contrast(main, ink::ASPHALT) > 6.0);
            assert!(contrast(main, ink::ASPHALT_DARK) > 6.0);
            // The least that a picture needs to be made out.
            assert!(contrast(main, ink::ASPHALT_LIGHT) > 3.0);
            assert!(contrast(second, ink::ASPHALT) > 3.0);
        }
    }

    #[test]
    fn the_levels_can_be_told_apart_by_every_kind_of_eye_and_by_their_shape() {
        for eye in EYES {
            let seen = LEVEL_INKS.map(|[main, _]| lab(times(eye, light(main))));
            for (a, b) in [(0, 1), (1, 2), (0, 2)] {
                let apart = seen[a].iter().zip(seen[b]).map(|(p, q)| (p - q).powi(2));
                let apart = apart.sum::<f64>().sqrt();
                assert!(apart > 15.0, "levels {a} and {b}: {apart:.0}");
            }
        }
        assert!(shape_of(1) != shape_of(2) && shape_of(2) != shape_of(3));
    }

    #[test]
    fn the_levels_are_reached_one_by_one_and_the_last_is_the_biggest_push() {
        assert_eq!(level_of(0.0), 0);
        let levels: Vec<usize> = charges().into_iter().map(level_of).collect();
        assert!(levels.is_sorted());
        assert_eq!(level_of(1e-6), 1);
        assert_eq!((level_of(0.449), level_of(0.45)), (1, 2));
        assert_eq!((level_of(0.999), level_of(1.0)), (2, LEVELS));
    }

    #[test]
    fn the_age_of_a_level_starts_from_zero_when_it_is_reached() {
        let mut drift = DriftState {
            active: true,
            ..DriftState::default()
        };
        let mut before = None;
        let mut reached = Vec::new();
        for frame in 0..200 {
            drift.time = f64::from(frame) / 60.0;
            let now = level_age(&drift);
            if now.map(|(level, _)| level) != before {
                let (level, age) = now.unwrap();
                assert!(age < 1.0 / 60.0 + 1e-9, "level {level}: {age}");
                reached.push(level);
            }
            before = now.map(|(level, _)| level);
        }
        assert_eq!(reached, [1, 2, 3]);
    }

    #[test]
    fn only_the_last_level_beats() {
        let seen = |level: usize| {
            let mut inks: Vec<Ink> = (0..60)
                .map(|t| glow_ink(level, f64::from(t) / 60.0))
                .collect();
            inks.sort_unstable();
            inks.dedup();
            inks
        };
        assert_eq!(seen(0), [DULL]);
        assert_eq!((seen(1), seen(2)), (vec![43], vec![ink::YELLOW]));
        assert_eq!(seen(3), LEVEL_INKS[2]);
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
        let fields: [fn(&FlameSpec) -> f64; 4] = [|s| s.rate, |s| s.size, |s| s.life, |s| s.speed];
        for field in fields {
            assert!(grows(&specs.iter().map(field).collect::<Vec<_>>()));
        }
        assert_eq!(flame_spec(0.0, 1.0).rate, 0.0);
    }

    #[test]
    fn the_push_keeps_the_colour_it_was_won_with() {
        let push = |charge: f64| {
            let mut drift = DriftState::default();
            drift.push_speed = charge * drift.params.boost_speed;
            (drift.push_total, drift.push_left) = (1.0, 0.1);
            push_ink(&drift)
        };
        assert_eq!(push(0.2), Some(43));
        assert_eq!(push(0.6), Some(ink::YELLOW));
        assert_eq!(push(1.0), Some(53));
        assert_eq!(push_ink(&DriftState::default()), None);
    }
}
