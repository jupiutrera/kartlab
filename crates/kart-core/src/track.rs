//! Closed tracks: a smooth centerline with a constant width.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use crate::geometry::{
    Point, START_STRAIGHT, closed_length, curvature, filleted_polygon, finish_centerline, reversed,
    rotated, segment_lengths,
};
use crate::levels::Levels;
use crate::math::{argmin, modulo};
use crate::rng::Rng;

pub(crate) const MAX_ATTEMPTS: usize = 200;

/// The branches of a crossing must meet at least this steeply (rad).
pub const CROSSING_MIN_ANGLE: f64 = PI / 3.0;
/// Both branches are straight within the crossing zone (1/m).
pub const CROSSING_MAX_CURVATURE: f64 = 1.0 / 150.0;
/// Start line to crossing zone, at least (m).
pub const CROSSING_START_MARGIN: f64 = START_STRAIGHT / 2.0 + 10.0;
/// Intersections closer than this are one crossing (m).
pub const CROSSING_MERGE: f64 = 3.0;
/// Arc distance beyond which two stretches are different branches, in widths.
const BRANCH_GUARD: f64 = 4.0;

/// Difficulty knobs for procedurally generated tracks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackParams {
    /// Centerline length (m).
    pub length: f64,
    /// Asphalt width (m).
    pub width: f64,
    /// 0 = smooth and round, 1 = many tight corners.
    pub curviness: f64,
    /// Tightest corner radius allowed on the centerline (m).
    pub min_radius: f64,
    /// Minimum grass gap between non-adjacent parts of the track (m).
    pub clearance: f64,
}

impl Default for TrackParams {
    fn default() -> Self {
        Self {
            length: 900.0,
            width: 12.0,
            curviness: 0.5,
            min_radius: 14.0,
            clearance: 8.0,
        }
    }
}

impl TrackParams {
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.curviness) {
            return Err("curviness must be in [0, 1]".into());
        }
        if self.min_radius <= self.width / 2.0 {
            return Err("min_radius must exceed half the width or the inner edge folds".into());
        }
        Ok(())
    }
}

/// Radius (m) of the disc around a crossing where the two branches may touch.
///
/// Outside it two straight branches meeting at 60 degrees or more are at least
/// `width + clearance` apart, so only inside it is the usual grass gap waived.
pub fn crossing_zone(width: f64, clearance: f64) -> f64 {
    2.0 * width + clearance
}

/// Where two non-adjacent stretches of the centerline cross.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crossing {
    pub x: f64,
    pub y: f64,
    /// Segment of the first branch (the smaller index).
    pub index_a: usize,
    pub index_b: usize,
    /// Arc position on the first branch.
    pub s_a: f64,
    pub s_b: f64,
    /// Acute angle between the branches, in (0, pi/2].
    pub angle: f64,
}

/// A point of the plane expressed relative to the track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackPosition {
    /// Centerline segment (sample `index` to `index + 1`).
    pub index: usize,
    /// Arc position along the centerline, in [0, length).
    pub s: f64,
    /// Signed distance from the centerline, positive to the left.
    pub lateral: f64,
}

/// A closed centerline sampled roughly every metre, with a constant width.
///
/// Sample 0 is the start/finish line. The last sample connects back to the first.
#[derive(Clone, Debug)]
pub struct Track {
    pub name: String,
    pub seed: Option<u64>,
    /// Seed for the scenery of the pseudo-3D view; it never affects the simulation.
    pub decoration_seed: u64,
    pub width: f64,
    pub half_width: f64,
    /// Guaranteed grass gap between sections: closer than `half_width + clearance` to the
    /// centerline, a point cannot be on another section's asphalt.
    pub clearance: f64,
    pub length: f64,
    pub points: Vec<Point>,
    pub segment_lengths: Vec<f64>,
    pub segment_dirs: Vec<Point>,
    pub s: Vec<f64>,
    pub normals: Vec<Point>,
    pub curvature: Vec<f64>,
    pub left_edge: Vec<Point>,
    pub right_edge: Vec<Point>,
    /// `[xmin, ymin, xmax, ymax]` of the asphalt.
    pub bounds: [f64; 4],
    /// Crossings (empty for every procedural track). Tracks that have some use the
    /// branch-following `locate` and `contains`.
    pub crossings: Vec<Crossing>,
    /// Bridge and tunnel at one of the crossings. With levels the kart never changes branch.
    pub levels: Option<Levels>,
}

impl Track {
    pub fn new(points: Vec<Point>, width: f64, name: impl Into<String>, clearance: f64) -> Self {
        assert!(points.len() >= 8, "a track needs at least 8 samples");
        let n = points.len();
        let half_width = width / 2.0;
        let segment_lengths = segment_lengths(&points);
        let mut s = Vec::with_capacity(n);
        let mut length = 0.0;
        for segment in &segment_lengths {
            s.push(length);
            length += segment;
        }
        let segment_dirs = (0..n)
            .map(|i| {
                let (a, b, l) = (points[i], points[(i + 1) % n], segment_lengths[i]);
                [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
            })
            .collect();
        let normals: Vec<Point> = (0..n)
            .map(|i| {
                let (a, b) = (points[(i + n - 1) % n], points[(i + 1) % n]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = dx.hypot(dy);
                [-dy / l, dx / l]
            })
            .collect();
        let edge = |side: f64| -> Vec<Point> {
            points
                .iter()
                .zip(&normals)
                .map(|(p, m)| {
                    [
                        p[0] + side * m[0] * half_width,
                        p[1] + side * m[1] * half_width,
                    ]
                })
                .collect()
        };
        let (left_edge, right_edge) = (edge(1.0), edge(-1.0));
        let mut bounds = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for p in left_edge.iter().chain(&right_edge) {
            bounds[0] = bounds[0].min(p[0]);
            bounds[1] = bounds[1].min(p[1]);
            bounds[2] = bounds[2].max(p[0]);
            bounds[3] = bounds[3].max(p[1]);
        }
        Self {
            name: name.into(),
            seed: None,
            decoration_seed: 0,
            width,
            half_width,
            clearance,
            length,
            curvature: curvature(&points),
            points,
            segment_lengths,
            segment_dirs,
            s,
            normals,
            left_edge,
            right_edge,
            bounds,
            crossings: Vec::new(),
            levels: None,
        }
    }

    /// Number of centerline samples.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Segment containing arc position `s`.
    pub fn index_at(&self, s: f64) -> usize {
        let s = modulo(s, self.length);
        self.s.partition_point(|&at| at <= s).saturating_sub(1)
    }

    /// `(x, y, heading)` at arc position `s` and a lateral offset.
    pub fn pose_at(&self, s: f64, lateral: f64) -> (f64, f64, f64) {
        let s = modulo(s, self.length);
        let i = self.index_at(s);
        let along = s - self.s[i];
        let ([x, y], [dx, dy]) = (self.points[i], self.segment_dirs[i]);
        (
            x + dx * along - dy * lateral,
            y + dy * along + dx * lateral,
            dy.atan2(dx),
        )
    }

    pub fn heading_at_index(&self, index: usize) -> f64 {
        let [dx, dy] = self.segment_dirs[index];
        dy.atan2(dx)
    }

    /// Project a point onto the nearest part of the centerline.
    pub fn locate(&self, x: f64, y: f64) -> TrackPosition {
        self.project(x, y, self.nearest_index(x, y))
    }

    /// Project a point that moves, given the index of its previous position.
    ///
    /// The search follows the centerline locally, so the result stays continuous while the
    /// kart moves. It only jumps to another part of the track when the point is clearly on
    /// that other part's asphalt.
    pub fn locate_from(&self, x: f64, y: f64, hint: usize) -> TrackPosition {
        let hint = hint % self.len();
        if self.levels.is_some() {
            return self.locate_level(x, y, hint);
        }
        if !self.crossings.is_empty() {
            return self.locate_branch(x, y, hint);
        }
        let pos = self.project(x, y, self.climb(x, y, hint));
        if pos.lateral.abs() > self.half_width + self.clearance {
            let nearest = self.locate(x, y);
            if nearest.lateral.abs() <= self.half_width {
                return nearest;
            }
        }
        pos
    }

    /// `locate` for a point that moves from frame to frame (cameras, overlays).
    ///
    /// Tracks with crossings follow the branch `hint` belongs to, so the result does not flip
    /// to the other road when the point passes the crossing. Every other track ignores it.
    pub fn locate_following(&self, x: f64, y: f64, hint: Option<usize>) -> TrackPosition {
        match hint {
            Some(hint) if !self.crossings.is_empty() => self.locate_from(x, y, hint),
            _ => self.locate(x, y),
        }
    }

    /// Crossings where the two roads share one surface. A bridge makes one crossing two
    /// levels; what is left is where the kart can turn from one road onto the other.
    pub fn flat_crossings(&self) -> usize {
        self.crossings.len() - usize::from(self.levels.is_some())
    }

    /// Height (m) of the road at arc position `s`: 0 without a bridge.
    pub fn height_at(&self, s: f64) -> f64 {
        self.levels
            .as_ref()
            .map_or(0.0, |levels| levels.height_at(self, s))
    }

    /// True if the point is on the asphalt of any part of the track (the second road of a
    /// crossing too, unlike `lateral`, which is relative to one branch).
    pub fn contains(&self, x: f64, y: f64) -> bool {
        self.locate(x, y).lateral.abs() <= self.half_width
    }

    /// Samples between two points of the same branch at most; farther is another branch.
    fn branch_guard(&self) -> usize {
        (BRANCH_GUARD * self.width * self.len() as f64 / self.length).ceil() as usize
    }

    fn circular_gap(&self, i: usize, j: usize) -> usize {
        let gap = i.abs_diff(j);
        gap.min(self.len() - gap)
    }

    /// True if the point is too far from its previous sample to be a continuous move.
    fn teleported(&self, x: f64, y: f64, hint: usize) -> bool {
        let reach = 2.0 * self.width + 10.0;
        self.dist2(x, y, hint) > reach * reach
    }

    /// For flat crossings: stay on the hinted branch while the point is on its asphalt; when
    /// it leaves it, move to the other branch only if the point is on that branch's asphalt (a
    /// turn inside the crossing). Otherwise it stays on grass, projected on the hinted branch.
    fn locate_branch(&self, x: f64, y: f64, hint: usize) -> TrackPosition {
        if self.teleported(x, y, hint) {
            return self.locate(x, y);
        }
        let pos = self.project(x, y, self.climb(x, y, hint));
        if pos.lateral.abs() <= self.half_width {
            return pos;
        }
        let guard = self.branch_guard();
        let other = argmin((0..self.len()).map(|i| {
            if self.circular_gap(i, pos.index) <= guard {
                f64::INFINITY
            } else {
                self.dist2(x, y, i)
            }
        }));
        let other = self.project(x, y, other);
        if other.lateral.abs() <= self.half_width {
            other
        } else {
            pos
        }
    }

    /// For tracks with a bridge: always the branch of `hint`. The two roads are at different
    /// heights, so the kart drives under or over the other one.
    fn locate_level(&self, x: f64, y: f64, hint: usize) -> TrackPosition {
        if self.teleported(x, y, hint) {
            return self.locate(x, y);
        }
        self.project(x, y, self.climb(x, y, hint))
    }

    /// Which left and right edge samples lie on another branch's asphalt: over a flat crossing
    /// those edge stretches are not edges at all. All false for tracks without crossings and
    /// for tracks with a bridge.
    pub fn edge_covered(&self) -> (Vec<bool>, Vec<bool>) {
        let n = self.len();
        if self.crossings.is_empty() || self.levels.is_some() {
            return (vec![false; n], vec![false; n]);
        }
        let guard = self.branch_guard();
        let reach = self.half_width + 0.1;
        let covered = |edge: &[Point]| -> Vec<bool> {
            (0..n)
                .map(|i| {
                    (0..n).any(|j| {
                        self.dist2(edge[i][0], edge[i][1], j) < reach * reach
                            && self.circular_gap(i, j) > guard
                    })
                })
                .collect()
        };
        (covered(&self.left_edge), covered(&self.right_edge))
    }

    #[inline]
    fn dist2(&self, x: f64, y: f64, i: usize) -> f64 {
        let (dx, dy) = (x - self.points[i][0], y - self.points[i][1]);
        dx * dx + dy * dy
    }

    fn nearest_index(&self, x: f64, y: f64) -> usize {
        argmin((0..self.len()).map(|i| self.dist2(x, y, i)))
    }

    /// Walk along the samples while the distance to the point decreases.
    fn climb(&self, x: f64, y: f64, mut i: usize) -> usize {
        let n = self.len();
        let mut best = self.dist2(x, y, i);
        loop {
            let next = if i + 1 == n { 0 } else { i + 1 };
            let d = self.dist2(x, y, next);
            if d < best {
                (i, best) = (next, d);
                continue;
            }
            let previous = if i == 0 { n - 1 } else { i - 1 };
            let d = self.dist2(x, y, previous);
            if d < best {
                (i, best) = (previous, d);
                continue;
            }
            return i;
        }
    }

    /// Project onto the closer of the two segments around sample `i`.
    ///
    /// The segment starting at `i` goes first, so a point exactly on sample `i` gets `s[i]`
    /// (0 on the start line) instead of the end of the previous segment.
    pub(crate) fn project(&self, x: f64, y: f64, i: usize) -> TrackPosition {
        let onto = |seg: usize| {
            let ([ax, ay], [dx, dy]) = (self.points[seg], self.segment_dirs[seg]);
            let along = ((x - ax) * dx + (y - ay) * dy)
                .max(0.0)
                .min(self.segment_lengths[seg]);
            let (rx, ry) = (x - (ax + dx * along), y - (ay + dy * along));
            let position = TrackPosition {
                index: seg,
                s: modulo(self.s[seg] + along, self.length),
                lateral: dx * (y - ay) - dy * (x - ax),
            };
            (rx * rx + ry * ry, position)
        };
        let (here, before) = (onto(i), onto(if i == 0 { self.len() - 1 } else { i - 1 }));
        if before.0 < here.0 { before.1 } else { here.1 }
    }
}

/// Random polygon (vertices and corner radii) whose filleted outline is about `length`.
///
/// The polygon is star-shaped around the origin (so it never crosses itself) and then
/// stretched along a random axis, which gives long straights. More curviness means more
/// corners, deeper bays and tighter radii.
pub(crate) fn random_layout(rng: &mut Rng, params: &TrackParams) -> (Vec<Point>, Vec<f64>) {
    let c = params.curviness;
    let count = 5 + (6.0 * c).round_ties_even() as usize + rng.integers(3) as usize;
    let angles: Vec<f64> = (0..count)
        .map(|i| (i as f64 + rng.uniform(-0.35, 0.35)) * (TAU / count as f64))
        .collect();
    let reach: Vec<f64> = (0..count)
        .map(|_| 1.0 + rng.uniform(-1.0, 1.0) * (0.1 + 0.35 * c))
        .collect();
    let axis = rng.uniform(0.0, PI);
    let stretch = rng.uniform(1.0, 1.8);
    let (sa, ca) = axis.sin_cos();
    let mut vertices: Vec<Point> = angles
        .iter()
        .zip(&reach)
        .map(|(angle, reach)| {
            let (x, y) = (reach * angle.cos(), reach * angle.sin());
            let (along, across) = ((x * ca + y * sa) * stretch, y * ca - x * sa);
            [along * ca - across * sa, along * sa + across * ca]
        })
        .collect();
    let k = params.length / closed_length(&vertices);
    for v in &mut vertices {
        *v = [v[0] * k, v[1] * k];
    }
    let low = params.min_radius + 30.0 * (1.0 - c);
    let high = (30.0 + 90.0 * (1.0 - c)).max(low);
    let radii = (0..count)
        .map(|_| low + (high - low) * rng.random().powf(1.5))
        .collect();
    (vertices, radii)
}

/// Deterministic procedural track for `seed`: same seed and params, same track.
pub fn generate_track(
    seed: u64,
    params: &TrackParams,
    name: Option<&str>,
) -> Result<Arc<Track>, String> {
    params.validate()?;
    let mut rng = Rng::new(seed);
    for _ in 0..MAX_ATTEMPTS {
        let (vertices, radii) = random_layout(&mut rng, params);
        let rotation = rng.uniform(0.0, TAU);
        let clockwise = rng.integers(2) == 1;
        let (path, used) = filleted_polygon(&vertices, &radii);
        if used.iter().any(|&radius| radius < params.min_radius) {
            continue;
        }
        let Some(points) = finish_centerline(
            &path,
            params.width,
            params.min_radius,
            params.clearance,
            Some(params.length),
        ) else {
            continue;
        };
        let mut points = rotated(&points, rotation);
        if clockwise {
            points = reversed(&points);
        }
        let name = name.map_or_else(|| format!("Aleatorio #{seed}"), str::to_owned);
        let mut track = Track::new(points, params.width, name, params.clearance);
        track.seed = Some(seed);
        return Ok(Arc::new(track));
    }
    Err(format!(
        "de la semilla {seed} no sale ningún circuito válido con {params:?}"
    ))
}
