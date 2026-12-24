//! The track and the karts seen from straight above.
//!
//! The track is drawn once per scale onto a surface ([`TrackMap`]); each frame of a
//! [`TopDownView`] only copies it and draws the trail, the karts and their sparks on top.

use std::f64::consts::TAU;
use std::sync::Arc;

use kart_core::drift::DriftState;
use kart_core::kart::KartState;
use kart_core::levels::Levels;
use kart_core::race::WORLD_MARGIN;
use kart_core::track::Track;

use crate::draw::{self, Point};
use crate::palette::{self, Ink, palette};
use crate::rect::Rect;
use crate::sparks::{
    LEVELS, RING_SECONDS, flame_spec, glow_ink, hash01, level_age, level_ink, level_of,
    push_charge, spark_ink, spark_spec,
};
use crate::surface::Surface;

pub const GRASS: u32 = 0x0034_653A;
const GRASS_GRID: u32 = 0x003C_7042;
const ASPHALT: u32 = 0x004C_505A;
const EDGE: u32 = 0x00E2_E4DC;
const KERB_RED: u32 = 0x00CC_3E3E;
const KERB_WHITE: u32 = 0x00EE_EEE8;
const CENTER_MARK: u32 = 0x0068_6D78;
const CHECKER_DARK: u32 = 0x0018_181C;
/// The deck of a bridge, lighter than the road on the ground.
const BRIDGE_ASPHALT: u32 = 0x005E_626E;
/// Parapets.
const BRIDGE_STONE: u32 = 0x00AC_AEB6;
const BRIDGE_STONE_EDGE: u32 = 0x0078_7A86;
const BRIDGE_SHADOW: u32 = 0x0022_3A2E;
/// The road that goes under the bridge, dimmed.
const UNDER_ASPHALT: u32 = 0x003C_404A;
/// The kart a person or the best version drives, before snapping to the palette.
pub const KART_COLOR: u32 = 0x00FF_9C2C;
const KART_OUTLINE: u32 = 0x0018_181E;
const TRAIL_COLOR: u32 = 0x00FF_D696;

/// Metres visible vertically with the follow camera.
const FOLLOW_VIEW_HEIGHT: f64 = 90.0;
/// Grass grid spacing, so speed is visible even on the grass (m).
const GRID_STEP: f64 = 10.0;
/// Corners tighter than this radius get red and white kerbs (1/m).
const KERB_CURVATURE: f64 = 1.0 / 45.0;
/// Cap for the pre-drawn map (pixels).
const MAX_MAP_PIXELS: f64 = 12_000_000.0;
/// Karts are never drawn shorter than this (px).
const MIN_KART_PIXELS: f64 = 8.0;
/// Margin around the track when all of it is shown (m).
const FIT_MARGIN: f64 = 10.0;

/// The track pre-drawn at `ppm` pixels per metre.
pub struct TrackMap {
    pub ppm: f64,
    /// World position of the top left pixel.
    origin: (f64, f64),
    pub surface: Surface,
}

impl TrackMap {
    /// The track with `margin` metres of grass around it. With `snap` every colour is moved to
    /// the nearest one of the game palette.
    pub fn new(track: &Track, ppm: f64, margin: f64, snap: bool) -> Self {
        let [xmin, ymin, xmax, ymax] = track.bounds;
        let (span_x, span_y) = (xmax - xmin + 2.0 * margin, ymax - ymin + 2.0 * margin);
        let ppm = ppm.min((MAX_MAP_PIXELS / (span_x * span_y)).sqrt());
        let mut map = Self {
            ppm,
            origin: (xmin - margin, ymax + margin),
            surface: Surface::new((span_x * ppm).ceil() as i32, (span_y * ppm).ceil() as i32),
        };
        map.paint(track);
        if snap {
            for pixel in &mut map.surface.pixels {
                *pixel = palette().snap(*pixel);
            }
        }
        map
    }

    /// The whole track, as big as fits in a view of `size` with some room around it.
    pub fn fitted(track: &Track, size: (i32, i32), snap: bool) -> Self {
        let [xmin, ymin, xmax, ymax] = track.bounds;
        let ppm = (f64::from(size.0) * 0.92 / (xmax - xmin + 2.0 * FIT_MARGIN))
            .min(f64::from(size.1) * 0.84 / (ymax - ymin + 2.0 * FIT_MARGIN));
        Self::new(track, ppm, FIT_MARGIN, snap)
    }

    /// The pixel of the map where a world point is.
    pub fn to_px(&self, x: f64, y: f64) -> Point {
        (
            (x - self.origin.0) * self.ppm,
            (self.origin.1 - y) * self.ppm,
        )
    }

    fn all_to_px(&self, points: &[[f64; 2]]) -> Vec<Point> {
        points.iter().map(|p| self.to_px(p[0], p[1])).collect()
    }

    /// A line `metres` thick, never thinner than `least` pixels.
    fn thickness(&self, metres: f64, least: i32) -> i32 {
        ((metres * self.ppm).round_ties_even() as i32).max(least)
    }

    fn paint(&mut self, track: &Track) {
        self.paint_grass();

        // Asphalt as a union of discs along the centerline: no seams between segments.
        let radius = self.thickness(track.half_width, 1);
        let centre = self.all_to_px(&track.points);
        for &point in &centre {
            draw::circle(&mut self.surface, ASPHALT, point, radius);
        }

        let left = self.all_to_px(&track.left_edge);
        let right = self.all_to_px(&track.right_edge);
        let edge = self.thickness(0.3, 1);
        let n = track.len();
        // Samples whose outline is not drawn.
        let mut hidden = None;
        if let Some(levels) = &track.levels {
            // The bridge draws its own edges and hides the road under it: no outline there.
            let covered = self.paint_under_bridge(track, levels);
            for side in [&left, &right] {
                self.paint_edge(side, &covered, edge);
            }
            hidden = Some(covered);
        } else if !track.crossings.is_empty() {
            // Where another branch's asphalt passes over an edge there is no edge.
            let (covered_left, covered_right) = track.edge_covered();
            self.paint_edge(&left, &covered_left, edge);
            self.paint_edge(&right, &covered_right, edge);
        } else {
            draw::lines(&mut self.surface, EDGE, true, &left, edge);
            draw::lines(&mut self.surface, EDGE, true, &right, edge);
        }

        let kerb = self.thickness(0.9, 2);
        for i in (0..n).filter(|&i| track.curvature[i].abs() > KERB_CURVATURE) {
            let colour = if (i / 2) % 2 == 1 {
                KERB_RED
            } else {
                KERB_WHITE
            };
            let j = (i + 1) % n;
            draw::line(&mut self.surface, colour, left[i], left[j], kerb);
            draw::line(&mut self.surface, colour, right[i], right[j], kerb);
        }

        let dash = self.thickness(0.15, 1);
        for i in (0..n).step_by(6) {
            if hidden.as_ref().is_some_and(|hidden| hidden[i]) {
                continue;
            }
            draw::line(
                &mut self.surface,
                CENTER_MARK,
                centre[i],
                centre[(i + 3) % n],
                dash,
            );
        }
        if let Some(levels) = &track.levels {
            self.paint_bridge(track, levels);
        }
        self.paint_arrows(track, 80.0);
        self.paint_start_line(track);
    }

    fn paint_grass(&mut self) {
        let ppm = self.ppm;
        let (width, height) = (
            f64::from(self.surface.width()),
            f64::from(self.surface.height()),
        );
        self.surface.fill(GRASS);
        let mut x = ((self.origin.0 / GRID_STEP).ceil() * GRID_STEP - self.origin.0) * ppm;
        while x < width {
            draw::line(&mut self.surface, GRASS_GRID, (x, 0.0), (x, height), 1);
            x += GRID_STEP * ppm;
        }
        let mut y = (self.origin.1 - (self.origin.1 / GRID_STEP).floor() * GRID_STEP) * ppm;
        while y < height {
            draw::line(&mut self.surface, GRASS_GRID, (0.0, y), (width, y), 1);
            y += GRID_STEP * ppm;
        }
    }

    /// The segments of an edge line that have neither end hidden.
    fn paint_edge(&mut self, edge: &[Point], hidden: &[bool], width: i32) {
        let n = edge.len();
        for i in (0..n).filter(|&i| !(hidden[i] || hidden[(i + 1) % n])) {
            draw::line(&mut self.surface, EDGE, edge[i], edge[(i + 1) % n], width);
        }
    }

    /// Dim the road that goes under the bridge. Returns the samples whose outline is not drawn:
    /// the raised road and the lower road under its footprint.
    fn paint_under_bridge(&mut self, track: &Track, levels: &Levels) -> Vec<bool> {
        let near: Vec<usize> = (0..track.len())
            .filter(|&i| {
                levels.wrap(track.s[i] - levels.s_under).abs() <= levels.embankment_half + 14.0
            })
            .collect();
        for pair in near.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if b - a == 1 {
                // A flat ended strip along the road, not discs with round ends.
                let quad = [
                    track.left_edge[a],
                    track.left_edge[b],
                    track.right_edge[b],
                    track.right_edge[a],
                ]
                .map(|p| self.to_px(p[0], p[1]));
                draw::polygon(&mut self.surface, UNDER_ASPHALT, &quad);
            }
        }
        let (cx, cy, heading) = track.pose_at(levels.s_over, 0.0);
        let (uy, ux) = heading.sin_cos();
        (0..track.len())
            .map(|i| {
                let (dx, dy) = (track.points[i][0] - cx, track.points[i][1] - cy);
                let across = (-dx * uy + dy * ux).abs();
                let along = (dx * ux + dy * uy).abs();
                levels.raised[i]
                    || (across <= levels.embankment_half + 0.5 && along <= levels.reach)
            })
            .collect()
    }

    /// The raised road seen from above: its shadow, the parapets and the deck on top.
    fn paint_bridge(&mut self, track: &Track, levels: &Levels) {
        let raised: Vec<usize> = (0..track.len()).filter(|&i| levels.raised[i]).collect();
        let height: Vec<f64> = raised
            .iter()
            .map(|&i| levels.height_at(track, track.s[i]))
            .collect();
        let length = 0.55_f64.hypot(-0.35);
        let sun = (0.55 / length, -0.35 / length);
        let (wide, inner) = (levels.embankment_half, track.half_width - 0.7);
        let edge = self.thickness(0.25, 1);

        // The pixel `lateral` metres to the left of sample `i`, moved by `shift`.
        let side = |map: &Self, i: usize, lateral: f64, shift: (f64, f64)| {
            let [dx, dy] = track.segment_dirs[i];
            let (sin, cos) = dy.atan2(dx).sin_cos();
            let [x, y] = track.points[i];
            map.to_px(x + -sin * lateral + shift.0, y + cos * lateral + shift.1)
        };
        let strip = |map: &mut Self, a: f64, b: f64, colour: u32, shadow: bool| {
            for k in 0..raised.len().saturating_sub(1) {
                let (i, j) = (raised[k], raised[k + 1]);
                let shift = |height: f64| {
                    let cast = if shadow { 1.0 } else { 0.0 };
                    (
                        sun.0 * 0.35 * (height + 0.9) * cast,
                        sun.1 * 0.35 * (height + 0.9) * cast,
                    )
                };
                let (near, far) = (shift(height[k]), shift(height[k + 1]));
                let quad = [
                    side(map, i, a, near),
                    side(map, j, a, far),
                    side(map, j, b, far),
                    side(map, i, b, near),
                ];
                draw::polygon(&mut map.surface, colour, &quad);
            }
        };
        strip(self, -wide, wide, BRIDGE_SHADOW, true);
        strip(self, -wide, wide, BRIDGE_STONE_EDGE, false);
        strip(self, inner, wide, BRIDGE_STONE, false);
        strip(self, -wide, -inner, BRIDGE_STONE, false);
        strip(self, -inner, inner, BRIDGE_ASPHALT, false);
        // The inner face of each parapet, then the painted edge lines.
        for (lateral, colour) in [
            (-inner, BRIDGE_STONE_EDGE),
            (inner, BRIDGE_STONE_EDGE),
            (-(inner - 0.45), EDGE),
            (inner - 0.45, EDGE),
        ] {
            let line: Vec<Point> = raised
                .iter()
                .map(|&i| side(self, i, lateral, (0.0, 0.0)))
                .collect();
            draw::lines(&mut self.surface, colour, false, &line, edge);
        }
        let dash = self.thickness(0.15, 1);
        for k in (0..raised.len().saturating_sub(3)).step_by(6) {
            let from = side(self, raised[k], 0.0, (0.0, 0.0));
            let to = side(self, raised[k + 3], 0.0, (0.0, 0.0));
            draw::line(&mut self.surface, CENTER_MARK, from, to, dash);
        }
    }

    /// Chevrons along the road that show which way to drive.
    fn paint_arrows(&mut self, track: &Track, every: f64) {
        let size = 2.2;
        let count = ((track.length - every / 2.0) / every).ceil().max(0.0) as usize;
        let width = self.thickness(0.4, 1);
        for k in 0..count {
            let (x, y, heading) = track.pose_at(every / 2.0 + every * k as f64, 0.0);
            let (sn, c) = heading.sin_cos();
            let points = [
                (x - c * size - sn * size, y - sn * size + c * size),
                (x + c * size, y + sn * size),
                (x - c * size + sn * size, y - sn * size - c * size),
            ]
            .map(|(x, y)| self.to_px(x, y));
            draw::lines(&mut self.surface, CENTER_MARK, false, &points, width);
        }
    }

    fn paint_start_line(&mut self, track: &Track) {
        let (x0, y0, heading) = track.pose_at(0.0, 0.0);
        let (ty, tx) = heading.sin_cos();
        let (nx, ny) = (-ty, tx);
        let columns = (track.width.round_ties_even() as i32).max(2);
        let square = track.width / f64::from(columns);
        for row in 0..2 {
            for column in 0..columns {
                let colour = if (row + column) % 2 == 1 {
                    CHECKER_DARK
                } else {
                    KERB_WHITE
                };
                let (s0, s1) = (f64::from(row - 1) * square, f64::from(row) * square);
                let l0 = -track.half_width + f64::from(column) * square;
                let l1 = l0 + square;
                let corners = [(s0, l0), (s1, l0), (s1, l1), (s0, l1)].map(|(s, lateral)| {
                    self.to_px(x0 + tx * s + nx * lateral, y0 + ty * s + ny * lateral)
                });
                draw::polygon(&mut self.surface, colour, &corners);
            }
        }
    }
}

/// One kart to draw on a [`TopDownView`].
#[derive(Clone, Copy, Debug)]
pub struct TopKart<'a> {
    pub kart: KartState,
    /// Screen colour.
    pub colour: u32,
    /// Height over the road (m): a kart in the air raises no sparks.
    pub lift: f64,
    pub drift: Option<&'a DriftState>,
    /// Height of the road under it (m): on a bridge, in the tunnel under it.
    pub road: f64,
}

impl<'a> TopKart<'a> {
    pub fn new(kart: KartState, colour: u32) -> Self {
        Self {
            kart,
            colour,
            lift: 0.0,
            drift: None,
            road: 0.0,
        }
    }
}

/// The track, a trail and the karts, following a point or with the whole track in view.
pub struct TopDownView {
    track: Arc<Track>,
    size: (i32, i32),
    follow_map: TrackMap,
    fit_map: TrackMap,
    /// Which map the last frame used and where its corner was, for [`Self::to_screen`].
    last: (bool, f64, f64),
}

impl TopDownView {
    /// A view of `size` pixels at the top left corner of the canvas it is drawn on.
    pub fn new(track: &Arc<Track>, size: (i32, i32)) -> Self {
        let ppm = f64::from(size.1) / FOLLOW_VIEW_HEIGHT;
        Self {
            track: Arc::clone(track),
            size,
            follow_map: TrackMap::new(track, ppm, WORLD_MARGIN, true),
            fit_map: TrackMap::fitted(track, size, true),
            last: (false, 0.0, 0.0),
        }
    }

    pub fn size(&self) -> (i32, i32) {
        self.size
    }

    fn map(&self, follow: bool) -> &TrackMap {
        if follow {
            &self.follow_map
        } else {
            &self.fit_map
        }
    }

    /// Paint a line `width` metres thick between two points of the ground.
    pub fn paint_line(&mut self, from: (f64, f64), to: (f64, f64), width: f64, colour: u32) {
        for map in [&mut self.follow_map, &mut self.fit_map] {
            let points = [from, to].map(|(x, y)| map.to_px(x, y));
            let thick = map.thickness(width, 1);
            draw::lines(&mut map.surface, colour, false, &points, thick);
        }
    }

    /// Draw one frame. With `follow` the view is centred on the world point `camera`, else it
    /// shows the whole track.
    pub fn draw(
        &mut self,
        target: &mut Surface,
        karts: &[TopKart],
        camera: (f64, f64),
        follow: bool,
        trail: &[(f64, f64)],
    ) {
        let (width, height) = (f64::from(self.size.0), f64::from(self.size.1));
        let map = self.map(follow);
        let (ox, oy) = if follow {
            let (cx, cy) = map.to_px(camera.0, camera.1);
            (width / 2.0 - cx, height / 2.0 - cy)
        } else {
            (
                (width - f64::from(map.surface.width())) / 2.0,
                (height - f64::from(map.surface.height())) / 2.0,
            )
        };
        self.last = (follow, ox, oy);
        let map = self.map(follow);

        let clip = target.clip();
        target.set_clip(clip.clip(&Rect::new(0, 0, self.size.0, self.size.1)));
        target.fill(palette().snap(GRASS));
        target.blit(
            &map.surface,
            ox.round_ties_even() as i32,
            oy.round_ties_even() as i32,
        );
        let trail: Vec<Point> = trail.iter().map(|&(x, y)| self.to_screen(x, y)).collect();
        draw::lines(target, palette().snap(TRAIL_COLOR), false, &trail, 1);
        for kart in karts {
            if self.hidden(&kart.kart, kart.road) {
                continue; // in the tunnel: under the deck, out of sight from above
            }
            self.draw_kart(target, &kart.kart, kart.colour);
            if let Some(drift) = kart.drift
                && kart.lift <= 0.0
            {
                self.draw_sparks(target, &kart.kart, drift);
            }
        }
        target.set_clip(clip);
    }

    /// Whether a kart on a road `road` metres high is out of sight, inside the tunnel. A label
    /// over it should go too.
    pub fn hidden(&self, kart: &KartState, road: f64) -> bool {
        self.track.levels.as_ref().is_some_and(|levels| {
            road < 0.5 && levels.in_tunnel_zone(&self.track, kart.x, kart.y, 0.0)
        })
    }

    /// Pixel of a world point in the last frame drawn (for labels over karts).
    pub fn to_screen(&self, x: f64, y: f64) -> Point {
        let (follow, ox, oy) = self.last;
        let (px, py) = self.map(follow).to_px(x, y);
        (px + ox, py + oy)
    }

    /// Length of a kart on screen (px).
    fn kart_length(&self) -> f64 {
        (1.8 * self.map(self.last.0).ppm).max(MIN_KART_PIXELS)
    }

    fn draw_kart(&self, target: &mut Surface, kart: &KartState, colour: u32) {
        let length = self.kart_length();
        let width = length * 0.62;
        let (px, py) = self.to_screen(kart.x, kart.y);
        // Screen y grows downwards, so the heading is mirrored.
        let (c, s) = (kart.heading.cos(), -kart.heading.sin());
        let shape = [(0.5, 0.0), (-0.5, 0.5), (-0.28, 0.0), (-0.5, -0.5)].map(|(u, v)| {
            (
                px + c * u * length - s * v * width,
                py + s * u * length + c * v * width,
            )
        });
        draw::polygon(target, colour, &shape);
        draw::outline(target, palette().snap(KART_OUTLINE), &shape);
    }

    /// Drift sparks behind the rear wheels, with the colours of the 3D view, the ring of a new
    /// level and the exhaust flame after the release. Nothing is kept between frames: the phase
    /// of every spark comes from the time drifted.
    fn draw_sparks(&self, target: &mut Surface, kart: &KartState, drift: &DriftState) {
        let scale = self.kart_length() / 1.8; // pixels per metre at this zoom
        let (px, py) = self.to_screen(kart.x, kart.y);
        let (c, s) = (kart.heading.cos(), -kart.heading.sin());
        let at = |back: f64, side: f64| {
            (
                px - c * back * scale - s * side * scale,
                py - s * back * scale + c * side * scale,
            )
        };
        if let Some((level, age)) = level_age(drift)
            && age < RING_SECONDS
        {
            let radius = self.kart_length() * (0.7 + 0.8 * age / RING_SECONDS);
            let ring: [Point; 24] = std::array::from_fn(|k| {
                let (s, c) = (TAU * k as f64 / 24.0).sin_cos();
                (draw::steady(px + c * radius), draw::steady(py + s * radius))
            });
            draw::lines(target, palette::rgb(level_ink(level)), true, &ring, 1);
        }
        let mut dot = |(x, y): Point, ink: Ink, n: i32| {
            let corner = |v: f64| (v - f64::from(n) / 2.0).round_ties_even() as i32;
            let area = Rect::new(corner(x), corner(y), n, n);
            let colour = palette::rgb(ink);
            if n < 3 {
                target.fill_rect(area, colour);
            } else {
                // Without its corners: a cross.
                target.fill_rect(Rect::new(area.x + 1, area.y, 1, 3), colour);
                target.fill_rect(Rect::new(area.x, area.y + 1, 3, 1), colour);
            }
        };

        if drift.active {
            let charge = drift.charge();
            let level = level_of(charge);
            // On the 320x180 grid a spark is a pixel, then two, then a cross of three.
            let size = (level as i32).max(1);
            let spec = spark_spec(charge);
            for wheel in [-1.0, 1.0] {
                dot(
                    at(0.7, wheel * 0.5),
                    glow_ink(level, drift.time),
                    size.min(2),
                );
            }
            let period = spec.life;
            // Alive at once, per wheel.
            let count = ((spec.rate * period / 2.0).round_ties_even() as i64).max(1);
            for wheel in [-1.0, 1.0] {
                for k in 0..count {
                    let phase = drift.time / period + k as f64 / count as f64;
                    let (age, cycle) = (phase % 1.0, phase as i64);
                    let jitter = hash01(&[k, cycle, wheel as i64]);
                    let ink = spark_ink(level, hash01(&[k, cycle, 7]));
                    let spread = drift.direction * (jitter * 1.5 - 0.3) * age;
                    let spot = at(0.7 + 1.6 * spec.reach * age * period, wheel * 0.5 + spread);
                    dot(spot, ink, size);
                }
            }
        }
        if drift.pushing() {
            let charge = push_charge(drift);
            let level = level_of(charge);
            let flame = flame_spec(drift.push_level(), charge);
            let count = (flame.rate * flame.life).round_ties_even() as i64;
            for k in 0..count {
                let age = (k as f64 + 0.5) / count as f64;
                let ink = spark_ink(level, hash01(&[k, i64::from(drift.push_id)]));
                let spot = at(1.35 + 1.6 * flame.speed * flame.life * age, 0.0);
                let big = level == LEVELS && age < 0.5;
                dot(spot, ink, if big { 3 } else { 2 });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use kart_core::tracksets::showcase_track;

    use super::*;
    use crate::palette::rgb;
    use crate::sparks::{DULL, LEVEL_INKS};

    #[test]
    fn the_map_paints_asphalt_on_the_road_and_grass_beside_it() {
        let track = showcase_track("harbor").expect("a showcase");
        let map = TrackMap::new(&track, 3.0, 20.0, false);
        let colour = |s: f64, lateral: f64| {
            let (x, y, _) = track.pose_at(s, lateral);
            let (px, py) = map.to_px(x, y);
            map.surface
                .get(px.round_ties_even() as i32, py.round_ties_even() as i32)
        };
        for s in [150.0, 420.0, 700.0] {
            assert_eq!(colour(s, 2.5), ASPHALT);
            assert!([GRASS, GRASS_GRID].contains(&colour(s, track.half_width + 6.0)));
        }
    }

    #[test]
    fn the_size_of_a_map_is_capped() {
        let track = showcase_track("harbor").expect("a showcase");
        let map = TrackMap::new(&track, 100.0, 60.0, false);
        assert!(map.surface.pixels.len() <= 12_100_000);
    }

    #[test]
    fn the_drift_sparks_grow_from_a_pixel_to_a_cross_with_the_level() {
        let track = showcase_track("harbor").expect("a showcase");
        let view = TopDownView::new(&track, (224, 180));
        let (x, y, heading) = track.pose_at(200.0, 0.0);
        let kart = KartState {
            x,
            y,
            heading,
            ..KartState::default()
        };
        let mut before = 0;
        for time in [0.1, 0.8, 1.8, 2.8] {
            let drift = DriftState {
                active: true,
                direction: 1.0,
                time,
                ..DriftState::default()
            };
            let mut canvas = Surface::clear(1200, 800);
            view.draw_sparks(&mut canvas, &kart, &drift);
            let painted: Vec<u32> = canvas
                .pixels
                .iter()
                .copied()
                .filter(|&p| p != crate::surface::CLEAR)
                .collect();
            // Every level paints more, with its own inks and no others.
            assert!(painted.len() > before, "{time}: {}", painted.len());
            before = painted.len();
            let inks = match level_of(drift.charge()) {
                0 => vec![DULL],
                level => LEVEL_INKS[level - 1].to_vec(),
            };
            assert!(painted.iter().all(|p| inks.iter().any(|&i| rgb(i) == *p)));
            if time == 0.1 {
                assert!(painted.len() <= 12, "sparks of one pixel");
            }
        }
    }
}
