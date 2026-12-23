//! Sky: a dithered gradient plus panorama layers that scroll when the camera turns.
//!
//! Each layer is a strip one full turn wide, with holes. It scrolls at its own rate with the
//! heading, which gives a sense of depth; the clouds also drift slowly. Everything is generated
//! once per light; a frame only copies it.

use std::f64::consts::TAU;

use kart_core::rng::Rng;

use crate::camera::Projection;
use crate::palette::{COLOURS, FOG_LEVELS, FogTable, Ink, TRANSPARENT, Variant, ink, palette};
use crate::texture::{BAYER4, hash_noise};

/// Pixels per second.
const CLOUD_DRIFT: f64 = 2.0;

/// A panorama of `pano * rows` inks and how it moves.
struct Layer {
    inks: Vec<Ink>,
    rate: f64,
    drift: f64,
}

pub struct Sky {
    width: usize,
    /// The sky reaches down to the first floor row: no gap at the horizon.
    rows: usize,
    pano: usize,
    gradient: Vec<Ink>,
    layers: Vec<Layer>,
}

/// A periodic height profile in [0, 1]: a sum of sines with random phases.
fn ridge(width: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut heights = vec![0.0f64; width];
    for (frequency, amplitude) in [(3.0, 1.0), (7.0, 0.45), (17.0, 0.2), (41.0, 0.08)] {
        let phase = rng.uniform(0.0, TAU);
        for (x, height) in heights.iter_mut().enumerate() {
            let at = x as f64 / width as f64 * 2.0 * std::f64::consts::PI;
            *height += amplitude * (frequency * at + phase).sin();
        }
    }
    let low = heights.iter().copied().fold(f64::INFINITY, f64::min);
    let high = heights.iter().map(|h| h - low).fold(1e-9, f64::max);
    heights.iter().map(|h| (h - low) / high).collect()
}

/// A ridge rising from the far edge of the floor. The slope facing the sun is lighter and the
/// base fades into the fog.
fn mountains(
    rows: usize,
    width: usize,
    seed: u64,
    peak: f64,
    fog: &FogTable,
    (dark, light): (Ink, Ink),
    haze: f64,
) -> Vec<Ink> {
    let ridge = ridge(width, seed);
    let mut layer = vec![TRANSPARENT; rows * width];
    for x in 0..width {
        let top = rows as f64 - 1.0 - (0.15 + ridge[x]) / 1.15 * peak * rows as f64;
        let (low, high) = (x.saturating_sub(1), (x + 1).min(width - 1));
        let lit = ridge[high] - ridge[low] > 0.0;
        for y in 0..rows {
            let below = y as f64 - top;
            if below < 0.0 {
                continue;
            }
            let dither = BAYER4[y % 4][x % 4];
            let colour = if lit && below < 3.0 + 4.0 * dither {
                light
            } else {
                dark
            };
            let depth = (below / (rows as f64 - top).max(1.0)).clamp(0.0, 1.0);
            let level = (haze + depth * ((FOG_LEVELS - 1) as f64 - haze) + dither - 0.5)
                .floor()
                .clamp(0.0, (FOG_LEVELS - 1) as f64) as usize;
            layer[y * width + x] = fog[level * COLOURS + usize::from(colour)];
        }
    }
    layer
}

fn clouds(rows: usize, width: usize, seed: u64, remap: &[Ink; COLOURS]) -> Vec<Ink> {
    let mut rng = Rng::new(seed);
    let mut layer = vec![TRANSPARENT; rows * width];
    let around = width as f64;
    for _ in 0..(width / 90).max(3) {
        let cx = rng.uniform(0.0, around);
        let cy = rng.uniform(0.15, 0.55) * rows as f64;
        for _ in 0..3 + rng.integers(3) {
            let ex = cx + rng.uniform(-18.0, 18.0);
            let ey = cy + rng.uniform(-3.0, 2.0);
            let (rx, ry) = (rng.uniform(8.0, 18.0), rng.uniform(3.0, 6.0));
            // Only the box around the puff; columns wrap around the panorama.
            let top = (ey - ry).floor().max(0.0) as usize;
            let bottom = ((ey + ry).ceil().max(0.0) as usize + 1).min(rows);
            for y in top..bottom {
                let y_at = y as f64;
                for column in (ex - rx).floor() as i64..=(ex + rx).ceil() as i64 {
                    let x = column.rem_euclid(width as i64) as usize;
                    let dx = (x as f64 - ex + around / 2.0).rem_euclid(around) - around / 2.0;
                    let (a, b) = (dx / rx, (y_at - ey) / ry);
                    if a * a + b * b <= 1.0 {
                        let shade = y_at > ey + ry * 0.35;
                        let colour = if shade { ink::MIST } else { ink::WHITE };
                        layer[y * width + x] = remap[usize::from(colour)];
                    }
                }
            }
        }
    }
    layer
}

/// Stars and moon at night, the sun at sunset.
fn extras(rows: usize, width: usize, variant: Variant, seed: u64) -> Vec<Ink> {
    let mut layer = vec![TRANSPARENT; rows * width];
    let (w, h) = (width as f64, rows as f64);
    for y in 0..rows {
        for x in 0..width {
            let cell = &mut layer[y * width + x];
            let square = |cx: f64, cy: f64| {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                dx * dx + dy * dy
            };
            match variant {
                Variant::Night => {
                    if hash_noise(x as u32, y as u32, seed) < 0.012 && (y as f64) < h * 0.7 {
                        *cell = ink::WHITE;
                    }
                    if square(w * 0.3, h * 0.3) <= 16.0 {
                        *cell = ink::MIST;
                    }
                }
                Variant::Sunset => {
                    let sun = square(w * 0.62, h * 0.78);
                    if sun <= 110.0 {
                        *cell = ink::AMBER;
                    }
                    if sun <= 60.0 {
                        *cell = ink::YELLOW;
                    }
                }
                Variant::Day => {}
            }
        }
    }
    layer
}

impl Sky {
    pub fn new(projection: &Projection, variant: Variant, floor_row: usize, seed: u64) -> Self {
        let (width, height) = (projection.width as usize, projection.height as usize);
        let horizon = projection.horizon().max(0.0).min(height as f64).floor() as usize;
        let rows = floor_row.max(horizon).min(height);
        let pano = (width as f64 * 2.0 * std::f64::consts::PI / projection.lens.fov)
            .round_ties_even() as usize;

        // Top to bottom through the colours of the light into the fog, with an ordered dither.
        let mut stops = variant.sky_gradient().to_vec();
        stops.push(variant.fog_colour());
        let last = stops.len() - 1;
        let mut gradient = Vec::with_capacity(rows * width);
        for y in 0..rows {
            let t = if y > 0 && y == rows - 1 {
                1.0
            } else {
                y as f64 * (1.0 / (rows.max(2) - 1) as f64)
            };
            for x in 0..width {
                let k = (t * last as f64 + BAYER4[y % 4][x % 4]).floor();
                gradient.push(stops[(k.max(0.0) as usize).min(last)]);
            }
        }

        let mut layers = Vec::new();
        if rows > 0 {
            let colours = palette();
            let fog = colours.fog_table(variant);
            let far = mountains(rows, pano, seed, 0.42, fog, (ink::DUSK, ink::STONE), 4.0);
            let near = mountains(
                rows,
                pano,
                seed + 1,
                0.22,
                fog,
                (ink::MOSS_DARK, ink::MOSS),
                2.0,
            );
            let layer = |inks, rate, drift| Layer { inks, rate, drift };
            layers = vec![
                layer(extras(rows, pano, variant, seed + 3), 0.9, 0.0),
                layer(
                    clouds(rows, pano, seed + 2, colours.remap(variant)),
                    0.7,
                    CLOUD_DRIFT,
                ),
                layer(far, 0.85, 0.0),
                layer(near, 1.0, 0.0),
            ];
        }
        Self {
            width,
            rows,
            pano,
            gradient,
            layers,
        }
    }

    /// Paint the top rows of `out`, a picture of the projection's size. `time` moves the clouds.
    pub fn render(&self, out: &mut [Ink], heading: f64, time: f64) {
        let region = &mut out[..self.rows * self.width];
        region.copy_from_slice(&self.gradient);
        // Turning left moves the sky right.
        let turn = -heading / TAU * self.pano as f64;
        for layer in &self.layers {
            let offset = (turn * layer.rate + layer.drift * time).round_ties_even() as i64;
            let offset = offset.rem_euclid(self.pano as i64) as usize;
            for (row, line) in region.chunks_exact_mut(self.width).enumerate() {
                let strip = &layer.inks[row * self.pano..][..self.pano];
                let turned = strip[offset..].iter().chain(strip.iter().cycle());
                for (pixel, &new) in line.iter_mut().zip(turned) {
                    if new != TRANSPARENT {
                        *pixel = new;
                    }
                }
            }
        }
    }
}
