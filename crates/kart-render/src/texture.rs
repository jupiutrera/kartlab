//! The floor texture of a track: palette indices plus mipmaps.
//!
//! Everything is painted once when the track is loaded, lighting included (darker asphalt and
//! grass along the edges, bevelled kerbs, baked shadows), so a frame only samples it. Texel rows
//! grow southwards: texel (u, v) covers world x from `origin.0 + u / tpm` and world y down from
//! `origin.1 - v / tpm`.

use kart_core::math::modulo;
use kart_core::track::{Crossing, Track};

use crate::palette::{Ink, ink, palette};

pub const TEXELS_PER_METRE: i32 = 5;
/// Grass painted around the track bounds (m); beyond it the border repeats.
const MARGIN: f64 = 48.0;
/// Width of the mowing stripes on the grass (m) and their direction (rad).
const STRIPE_METRES: f64 = 5.0;
const STRIPE_ANGLE: f64 = 0.6;
/// The cosine and the sine of that angle.
const STRIPE_COS: f32 = 0.825_335_6;
const STRIPE_SIN: f32 = 0.564_642_5;
/// The stripes seen from far away.
const FAR_GRASS: Ink = ink::GRASS;
/// The road and the grass beside it are painted in bands across, half a beat each. They are what
/// tells the speed: a beat is about this long, and always a whole number of them fits (m).
const BEAT: f64 = 12.0;
/// The grain of the asphalt, along the road and across it (m).
const STREAK: (f64, f64) = (1.8, 0.28);
/// Width of the banded grass beside the road (m).
const VERGE: f64 = 10.0;
/// Exact track coordinates are computed this far past the asphalt edge (m).
const BAND: f64 = VERGE;
/// The dashes in the middle of the road: half their width (m) and the share of a beat they take.
const DASH: (f64, f64) = (0.2, 0.33);
/// Where there is no kerb, the edge has blocks this wide (m), six in a beat.
const EDGE_BLOCK: f64 = 0.5;
const KERB_WIDTH: f64 = 1.0;
/// The kerb colour changes every this many metres along the track.
const KERB_STRIPE: f64 = 1.5;
/// Corners tighter than this radius get kerbs.
const KERB_CURVATURE: f64 = 1.0 / 45.0;
/// The white line lies between these distances inside the edge (m).
const EDGE_LINE: (f64, f64) = (0.15, 0.45);
/// The chequered line spans this far each side of s = 0 (m).
const START_LINE: f64 = 1.0;
const MIN_MIP_SIZE: usize = 8;
/// Where shadows fall (world x, y).
pub const SUN: (f64, f64) = (0.55, -0.35);
/// Width of the ambient shade at the foot of an embankment (m).
const SHADE_FOOT: f64 = 3.0;
/// Shadow length per metre of height.
const SHADOW_REACH: f64 = 0.35;

/// The 4x4 ordered dither, by `[row % 4][column % 4]`.
pub(crate) const BAYER4: [[f64; 4]; 4] = [
    [0.0 / 16.0, 8.0 / 16.0, 2.0 / 16.0, 10.0 / 16.0],
    [12.0 / 16.0, 4.0 / 16.0, 14.0 / 16.0, 6.0 / 16.0],
    [3.0 / 16.0, 11.0 / 16.0, 1.0 / 16.0, 9.0 / 16.0],
    [15.0 / 16.0, 7.0 / 16.0, 13.0 / 16.0, 5.0 / 16.0],
];

/// Deterministic noise in [0, 1) for a cell.
pub(crate) fn hash_noise(u: u32, v: u32, seed: u64) -> f32 {
    let mut h = u.wrapping_mul(73_856_093) ^ v.wrapping_mul(19_349_663);
    h ^= seed.wrapping_mul(83_492_791) as u32;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1_E995);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 / 65536.0
}

/// One mipmap level: `width * height` palette indices.
#[derive(Clone, Debug)]
pub struct Mip {
    pub width: usize,
    pub height: usize,
    pub texels: Vec<Ink>,
}

#[derive(Clone, Debug)]
pub struct FloorTexture {
    /// Level 0 at full resolution; each next one half as big.
    pub levels: Vec<Mip>,
    /// World (x, y) of the top left corner of texel (0, 0).
    pub origin: (f64, f64),
    /// Texels per metre of level 0.
    pub tpm: f64,
}

impl FloorTexture {
    pub fn base(&self) -> &Mip {
        &self.levels[0]
    }

    /// Fractional texel coordinates of a world point at level 0.
    pub fn to_texel(&self, x: f64, y: f64) -> (f64, f64) {
        (
            (x - self.origin.0) * self.tpm,
            (self.origin.1 - y) * self.tpm,
        )
    }

    /// The ink of level 0 at a world point (the border repeats outside).
    pub fn sample(&self, x: f64, y: f64) -> Ink {
        let (u, v) = self.to_texel(x, y);
        let base = self.base();
        let clamped = |value: f64, size: usize| (value as i64).clamp(0, size as i64 - 1) as usize;
        base.texels[clamped(v, base.height) * base.width + clamped(u, base.width)]
    }

    /// The ink of the grass outside of the texture, at a texel of level 0 seen at mipmap `level`:
    /// the mowing goes on, without its blades.
    #[inline]
    pub(crate) fn beyond(&self, u: f32, v: f32, level: i32) -> Ink {
        // From here on a stripe is less than two texels.
        if level > 3 {
            return FAR_GRASS;
        }
        let tpm = self.tpm as f32;
        let (x, y) = (
            self.origin.0 as f32 + u / tpm,
            self.origin.1 as f32 - v / tpm,
        );
        let along = (x * STRIPE_COS + y * STRIPE_SIN) / STRIPE_METRES as f32;
        // The bias makes it positive: a cast is a floor then.
        if (along + 65_536.0) as i32 & 1 == 1 {
            ink::GRASS_LIGHT
        } else {
            ink::GRASS
        }
    }

    /// Rebuild levels 1 and up from level 0: each texel is the average colour of 2x2, snapped
    /// back to the palette.
    pub fn build_mips(&mut self) {
        self.levels.truncate(1);
        let colours = palette();
        loop {
            let previous = &self.levels[self.levels.len() - 1];
            if previous.width.min(previous.height) < 2 * MIN_MIP_SIZE {
                break;
            }
            let (width, height) = (previous.width / 2, previous.height / 2);
            let mut texels = Vec::with_capacity(width * height);
            for row in 0..height {
                let above = &previous.texels[2 * row * previous.width..][..2 * width];
                let below = &previous.texels[(2 * row + 1) * previous.width..][..2 * width];
                for (top, bottom) in above
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(below.as_chunks::<2>().0)
                {
                    let four = [top[0], top[1], bottom[0], bottom[1]]
                        .map(|index| colours.rgb[usize::from(index)]);
                    let mean = |shift: u32| {
                        (four.iter().map(|c| (c >> shift) & 255).sum::<u32>() >> 2) as u8
                    };
                    texels.push(colours.quantize(mean(16), mean(8), mean(0)));
                }
            }
            self.levels.push(Mip {
                width,
                height,
                texels,
            });
        }
    }

    /// Paint a disc on level 0, dithered if `density` is below 1 (skid marks, baked shadows).
    pub fn stamp(&mut self, x: f64, y: f64, radius: f64, ink: Ink, density: f64) {
        let (u, v) = self.to_texel(x, y);
        let r = radius * self.tpm;
        let base = &mut self.levels[0];
        let u0 = ((u - r) as i64).max(0);
        let u1 = ((u + r) as i64 + 1).min(base.width as i64);
        let v0 = ((v - r) as i64).max(0);
        let v1 = ((v + r) as i64 + 1).min(base.height as i64);
        for row in v0..v1 {
            for column in u0..u1 {
                let (du, dv) = (column as f64 + 0.5 - u, row as f64 + 0.5 - v);
                if du * du + dv * dv <= r * r
                    && (density >= 1.0 || BAYER4[row as usize % 4][column as usize % 4] < density)
                {
                    base.texels[row as usize * base.width + column as usize] = ink;
                }
            }
        }
    }
}

impl FloorTexture {
    /// Paint an X whose arms are `reach` metres long, on every level: it is seen from afar.
    pub fn cross(&mut self, x: f64, y: f64, reach: f64, ink: Ink) {
        let (u, v) = self.to_texel(x, y);
        let arm = reach * self.tpm;
        for (level, mip) in self.levels.iter_mut().enumerate() {
            let scale = 0.5f64.powi(level as i32);
            let (u, v, arm) = (u * scale, v * scale, arm * scale);
            if arm < 1.0 {
                break;
            }
            let thick = arm * 0.35;
            let (low, high) = (-arm.ceil() as i64, arm.ceil() as i64);
            for (dv, du) in (low..=high).flat_map(|dv| (low..=high).map(move |du| (dv, du))) {
                let (across, down) = (du as f64, dv as f64);
                let on = (across - down).abs() <= thick || (across + down).abs() <= thick;
                let (column, row) = (u as i64 + du, v as i64 + dv);
                let inside = (0..mip.width as i64).contains(&column)
                    && (0..mip.height as i64).contains(&row);
                if on && inside && across.abs().max(down.abs()) <= arm {
                    mip.texels[row as usize * mip.width + column as usize] = ink;
                }
            }
        }
    }
}

impl FloorTexture {
    /// Paint a line `width` metres thick between two points, on every level where it is a texel.
    pub fn line(&mut self, from: (f64, f64), to: (f64, f64), width: f64, ink: Ink) {
        let (from, to) = (self.to_texel(from.0, from.1), self.to_texel(to.0, to.1));
        for (level, mip) in self.levels.iter_mut().enumerate() {
            let scale = 0.5f64.powi(level as i32);
            let half = width * self.tpm * scale / 2.0;
            if half < 0.4 {
                break;
            }
            let [a, b] = [from, to].map(|(u, v)| (u * scale, v * scale));
            let along = (b.0 - a.0, b.1 - a.1);
            let length = (along.0 * along.0 + along.1 * along.1).max(1e-9);
            let range = |a: f64, b: f64, size: usize| {
                let low = (a.min(b) - half).floor().clamp(0.0, size as f64);
                let high = (a.max(b) + half).ceil().clamp(0.0, size as f64);
                low as usize..high as usize
            };
            for row in range(a.1, b.1, mip.height) {
                for column in range(a.0, b.0, mip.width) {
                    let at = (column as f64 + 0.5 - a.0, row as f64 + 0.5 - a.1);
                    let share = (at.0 * along.0 + at.1 * along.1) / length;
                    let off = (at.0 * along.1 - at.1 * along.0).abs() / length.sqrt();
                    if (0.0..=1.0).contains(&share) && off <= half {
                        mip.texels[row * mip.width + column] = ink;
                    }
                }
            }
        }
    }
}

/// The nearest centerline segment of 1 m cells close to the road.
struct CoarseField {
    width: usize,
    distance: Vec<f32>,
    segment: Vec<usize>,
}

impl CoarseField {
    /// Cells within `reach` of a segment. The raised road of a bridge is left out: it is drawn
    /// as geometry.
    fn new(track: &Track, origin: (f64, f64), width: usize, height: usize, reach: f64) -> Self {
        let mut distance = vec![f32::INFINITY; width * height];
        let mut segment = vec![0; width * height];
        let n = track.len();
        for i in 0..n {
            if track.levels.as_ref().is_some_and(|levels| levels.raised[i]) {
                continue;
            }
            let ([ax, ay], [bx, by]) = (track.points[i], track.points[(i + 1) % n]);
            let c0 = ((ax.min(bx) - reach - origin.0).floor() as i64).max(0) as usize;
            let c1 =
                ((ax.max(bx) + reach - origin.0).ceil() as i64).clamp(0, width as i64) as usize;
            let r0 = ((origin.1 - ay.max(by) - reach).floor() as i64).max(0) as usize;
            let r1 =
                ((origin.1 - ay.min(by) + reach).ceil() as i64).clamp(0, height as i64) as usize;
            let (dx, dy) = (bx - ax, by - ay);
            let length2 = dx * dx + dy * dy;
            for row in r0..r1 {
                let py = origin.1 - (row as f64 + 0.5) - ay;
                for column in c0..c1 {
                    let px = origin.0 + column as f64 + 0.5 - ax;
                    let t = ((px * dx + py * dy) / length2).clamp(0.0, 1.0);
                    let d = (px - t * dx).hypot(py - t * dy) as f32;
                    let cell = row * width + column;
                    if d < distance[cell] {
                        distance[cell] = d;
                        segment[cell] = i;
                    }
                }
            }
        }
        Self {
            width,
            distance,
            segment,
        }
    }
}

/// Track coordinates of a point: arc position, signed lateral offset and segment.
struct Nearest {
    distance: f64,
    s: f64,
    lateral: f64,
    segment: usize,
}

impl Nearest {
    fn new() -> Self {
        Self {
            distance: f64::INFINITY,
            s: 0.0,
            lateral: 0.0,
            segment: 0,
        }
    }

    /// Take segment `i` if it is closer than what there is.
    fn offer(&mut self, track: &Track, i: usize, x: f64, y: f64) {
        let ([ax, ay], [dx, dy]) = (track.points[i], track.segment_dirs[i]);
        let along = ((x - ax) * dx + (y - ay) * dy).clamp(0.0, track.segment_lengths[i]);
        let d = (x - (ax + dx * along)).hypot(y - (ay + dy * along));
        if d < self.distance {
            *self = Self {
                distance: d,
                s: track.s[i] + along,
                lateral: dx * (y - ay) - dy * (x - ax),
                segment: i,
            };
        }
    }
}

/// Around a level crossing the coarse cell may belong to the wrong road where both are equally
/// near. Trying every segment of both makes the distance that to the closest of the two: the
/// asphalt is their union, the edge lines and kerbs follow its outline, and nothing of one road
/// is painted across the other.
fn refine_crossings(track: &Track, x: f64, y: f64, nearest: &mut Nearest) {
    let n = track.len() as i64;
    let reach = 2.5 * track.width;
    let window = ((reach + 4.0) * n as f64 / track.length).ceil() as i64;
    for crossing in &track.crossings {
        // Not `>=`: a point exactly at the reach keeps what it had.
        if (x - crossing.x).hypot(y - crossing.y) >= reach {
            continue;
        }
        let mut best = Nearest::new();
        let branches = match &track.levels {
            // With a bridge only the road on the ground is part of the floor.
            Some(levels) if levels.bridge.over == kart_core::levels::Over::First => {
                [Some(crossing.index_b), None]
            }
            Some(_) => [Some(crossing.index_a), None],
            None => [Some(crossing.index_a), Some(crossing.index_b)],
        };
        for centre in branches.into_iter().flatten() {
            for offset in -window..=window {
                let i = (centre as i64 + offset).rem_euclid(n) as usize;
                best.offer(track, i, x, y);
            }
        }
        *nearest = best;
    }
}

/// Paint level 0 and nothing else; the caller builds the mipmaps when it is done with it.
pub(crate) fn paint_floor(track: &Track, seed: u64) -> FloorTexture {
    let tpm = TEXELS_PER_METRE as usize;
    let scale = f64::from(TEXELS_PER_METRE);
    let [xmin, ymin, xmax, ymax] = track.bounds;
    let origin = (xmin - MARGIN, ymax + MARGIN);
    let width = ((xmax - xmin + 2.0 * MARGIN) * scale).ceil() as usize;
    let height = ((ymax - ymin + 2.0 * MARGIN) * scale).ceil() as usize;
    let hw = track.half_width;

    let field = CoarseField::new(
        track,
        origin,
        width.div_ceil(tpm),
        height.div_ceil(tpm),
        hw + BAND + 1.5,
    );
    let near_reach = (hw + BAND + 1.0) as f32;

    // Kerbs: the curvature widened a few metres before and after.
    let n = track.len();
    let bend: Vec<f64> = (0..n)
        .map(|i| {
            (0..13)
                .map(|k| track.curvature[(i + n * 6 + 6 - k) % n].abs())
                .fold(0.0, f64::max)
        })
        .collect();
    let (stripe_cos, stripe_sin) = (STRIPE_ANGLE.cos(), STRIPE_ANGLE.sin());
    let start_cell = track.width / track.width.round_ties_even();
    let beat = track.length / (track.length / BEAT).round_ties_even().max(1.0);

    let paint = |v: usize, row: &mut [Ink]| {
        let wy = origin.1 - (v as f64 + 0.5) / scale;
        for (u, texel) in row.iter_mut().enumerate() {
            let wx = origin.0 + (u as f64 + 0.5) / scale;
            let noise = hash_noise(u as u32, v as u32, seed);
            let dither = BAYER4[v % 4][u % 4];

            // Grass everywhere: mowing stripes in world space plus lighter blades.
            let stripe = ((wx * stripe_cos + wy * stripe_sin) / STRIPE_METRES).floor() as i64;
            let light = stripe & 1 == 1;
            *texel = match (light, noise < 0.05) {
                (true, false) => ink::GRASS_LIGHT,
                (true, true) => ink::LEAF_LIGHT,
                (false, false) => ink::GRASS,
                (false, true) => ink::GRASS_DARK,
            };

            let cell = v / tpm * field.width + u / tpm;
            if field.distance[cell] >= near_reach {
                continue;
            }
            let mut near = Nearest::new();
            for offset in [n - 1, 0, 1] {
                near.offer(track, (field.segment[cell] + offset) % n, wx, wy);
            }
            near.s = modulo(near.s, track.length);
            if !track.crossings.is_empty() {
                refine_crossings(track, wx, wy, &mut near);
                near.s = modulo(near.s, track.length);
            }
            let (s, lat) = (near.s, near.lateral);
            let alat = lat.abs();
            // Where in its beat this is, from 0 to 1.
            let phase = modulo(s / beat, 1.0);
            let lit = phase < 0.5;

            // The grass beside the road, mown across.
            if alat > hw && alat < hw + VERGE {
                *texel = match (lit, noise < 0.05) {
                    (true, false) => ink::GRASS_LIGHT,
                    (true, true) => ink::LEAF_LIGHT,
                    (false, false) => ink::GRASS,
                    (false, true) => ink::GRASS_DARK,
                };
            }

            // Grass shadow along the outside of the edge, fading out.
            if alat > hw && alat < hw + 1.5 && dither > (alat - hw) / 1.5 {
                *texel = ink::GRASS_DARK;
            }

            if bend[near.segment] <= KERB_CURVATURE && alat > hw && alat <= hw + EDGE_BLOCK {
                *texel = if (phase * 6.0) as i64 & 1 == 0 {
                    ink::MIST
                } else {
                    ink::STONE
                };
            }

            if bend[near.segment] > KERB_CURVATURE && alat > hw && alat <= hw + KERB_WIDTH {
                let red = (s / KERB_STRIPE).floor() as i64 & 1 == 1;
                // Bevel: the outer edge is painted darker.
                let outer = alat > hw + KERB_WIDTH * 0.7;
                *texel = match (red, outer) {
                    (true, false) => ink::KERB_RED,
                    (true, true) => ink::RED,
                    (false, false) => ink::WHITE,
                    (false, true) => ink::MIST,
                };
            }

            if alat > hw {
                continue;
            }
            // Asphalt with grain, darker towards the edges.
            let edge = ((alat - (hw - 1.2)) / 1.2).clamp(0.0, 1.0);
            // The grain is drawn out along the road, and light and dark take turns: that is what
            // is seen to go by.
            let streak = hash_noise(
                (s / STREAK.0) as u32,
                ((lat + hw) / STREAK.1) as u32,
                seed ^ 0x57,
            );
            *texel = ink::ASPHALT;
            if streak < if lit { 0.16 } else { 0.0 } {
                *texel = ink::ASPHALT_LIGHT;
            }
            let shade = if lit { 0.0 } else { 0.30 };
            if f64::from(noise) > 0.985 - 0.25 * edge
                || dither < edge * 0.45
                || f64::from(streak) > 1.0 - shade
            {
                *texel = ink::ASPHALT_DARK;
            }
            if alat >= hw - EDGE_LINE.1 && alat <= hw - EDGE_LINE.0 {
                *texel = ink::WHITE;
            }
            let crossed = || {
                let away = |c: &Crossing| (wx - c.x).hypot(wy - c.y);
                track.crossings.iter().any(|c| away(c) < track.width * 1.2)
            };
            if alat < DASH.0 && phase < DASH.1 && !crossed() {
                *texel = ink::MIST;
            }

            // Chequered start/finish line.
            let signed = if s > track.length / 2.0 {
                s - track.length
            } else {
                s
            };
            if signed.abs() <= START_LINE {
                let row = ((signed + START_LINE) / (2.0 * START_LINE / 3.0)).floor() as i64;
                let column = ((lat + hw) / start_cell).floor() as i64;
                *texel = if (row + column) & 1 == 1 {
                    ink::BLACK
                } else {
                    ink::WHITE
                };
            }
        }
    };

    // Every texel depends only on itself, so the rows are shared between the processors.
    let mut texels = vec![0; width * height];
    let workers = std::thread::available_parallelism().map_or(1, |count| count.get().min(8));
    let block = height.div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        for (k, rows) in texels.chunks_mut(block * width).enumerate() {
            let paint = &paint;
            scope.spawn(move || {
                for (j, row) in rows.chunks_mut(width).enumerate() {
                    paint(k * block + j, row);
                }
            });
        }
    });

    let mut texture = FloorTexture {
        levels: vec![Mip {
            width,
            height,
            texels,
        }],
        origin,
        tpm: scale,
    };
    shade_bridge(track, &mut texture);
    texture
}

/// The floor texture of a track, ready to be sampled.
pub fn build_floor_texture(track: &Track, seed: u64) -> FloorTexture {
    let mut texture = paint_floor(track, seed);
    texture.build_mips();
    texture
}

fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Shadows of a bridge, baked like those of the scenery: the floor of the tunnel is dark, denser
/// towards the inside; beside the embankment a shade falls on grass and asphalt, longer on the
/// side the sun does not reach. `ASPHALT_DARK` is the same index as `BLACK`, so it is never
/// mixed with black.
fn shade_bridge(track: &Track, texture: &mut FloorTexture) {
    let Some(levels) = &track.levels else {
        return;
    };
    let (cx, cy, heading) = track.pose_at(levels.s_over, 0.0);
    let (ux, uy) = (heading.cos(), heading.sin()); // axis of the upper road; (-uy, ux) is left
    let (lx, ly, lower) = track.pose_at(levels.s_under, 0.0);
    let (lsin, lcos) = lower.sin_cos();
    let reach = levels.reach + levels.embankment_half + 4.0;
    let (origin, tpm) = (texture.origin, texture.tpm);
    let base = &mut texture.levels[0];
    // Only the texels around the bridge.
    let u0 = (((cx - reach - origin.0) * tpm) as i64).max(0) as usize;
    let u1 = (((cx + reach - origin.0) * tpm) as i64 + 1).clamp(0, base.width as i64) as usize;
    let v0 = (((origin.1 - cy - reach) * tpm) as i64).max(0) as usize;
    let v1 = (((origin.1 - cy + reach) * tpm) as i64 + 1).clamp(0, base.height as i64) as usize;
    let wide = levels.embankment_half;
    let sun_length = SUN.0.hypot(SUN.1);
    let sun = (SUN.0 / sun_length, SUN.1 / sun_length);
    let is_grass = |texel: Ink| [ink::GRASS, ink::GRASS_LIGHT, ink::LEAF_LIGHT].contains(&texel);
    let is_road = |texel: Ink| [ink::ASPHALT, ink::ASPHALT_LIGHT].contains(&texel);
    for v in v0..v1 {
        let y = origin.1 - (v as f64 + 0.5) / tpm;
        for u in u0..u1 {
            let x = origin.0 + (u as f64 + 0.5) / tpm;
            let texel = &mut base.texels[v * base.width + u];
            let (dx, dy) = (x - cx, y - cy);
            let along = dx * ux + dy * uy;
            let across = -dx * uy + dy * ux; // to the left of the upper road
            let dither = BAYER4[v % 4][u % 4];
            let shaded = |texel: Ink| {
                if is_grass(texel) {
                    ink::GRASS_DARK
                } else if is_road(texel) {
                    ink::ASPHALT_DARK
                } else {
                    texel
                }
            };

            // Tunnel floor: inside the embankment, on the lower road.
            let lat_low = -(x - lx) * lsin + (y - ly) * lcos;
            if across.abs() <= wide
                && along.abs() <= levels.reach
                && lat_low.abs() <= track.half_width
            {
                // Darkest in the middle, lighter towards the mouths where daylight comes in.
                let depth = ((wide - across.abs()) / wide).clamp(0.0, 1.0);
                *texel = if dither < 0.2 + 0.65 * depth.sqrt() {
                    ink::ASPHALT_DARK
                } else {
                    ink::ASPHALT
                };
            }

            // Ambient shade at the foot of the embankment, stronger the closer to it.
            let foot = across.abs() - wide;
            if (0.0..SHADE_FOOT).contains(&foot)
                && along.abs() <= levels.reach
                && dither < 0.55 * (1.0 - (foot / SHADE_FOOT).clamp(0.0, 1.0))
            {
                *texel = shaded(*texel);
            }

            // Shadow of the embankment on the side away from the sun.
            let h = levels.deck_height
                * (1.0 - smoothstep((along.abs() - levels.deck_half) / levels.ramp));
            for side in [-1.0, 1.0] {
                let outward = side * (-uy * sun.0 + ux * sun.1);
                if outward <= 0.0 {
                    continue; // the sun lights this face
                }
                let band = SHADOW_REACH * (h + 0.9) * outward;
                let gap = side * across - wide;
                if gap >= 0.0 && gap < band && along.abs() <= levels.reach {
                    let fade = gap / band.max(1e-6);
                    if dither > fade * 0.9 {
                        *texel = shaded(*texel);
                    }
                }
            }
        }
    }
}
