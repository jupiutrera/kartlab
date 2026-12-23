//! Closed polylines: resampling, smoothing, curvature, clearance and crossings.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use rustfft::{FftPlanner, num_complex::Complex};

use crate::track::{CROSSING_MERGE, CROSSING_START_MARGIN, Crossing, crossing_zone};

pub type Point = [f64; 2];

/// Target distance between centerline samples (m).
pub const SAMPLE_SPACING: f64 = 1.0;
/// Gaussian smoothing of the outline: curvature ramps in and out (m).
pub const SMOOTHING: f64 = 4.0;
/// Length of the straight stretch centred on the start line (m).
pub const START_STRAIGHT: f64 = 60.0;
/// Two stretches whose total bend differs less than this are equally straight (the bend of a
/// straight is rounding noise, which must not decide where the start line goes).
const EQUALLY_STRAIGHT: f64 = 1e-6;
/// |sin| of the angle between two segments below this: they are parallel and do not cross.
const PARALLEL_EPS: f64 = 1e-9;

pub(crate) fn dist(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Length of each segment of a closed polyline (the last one goes back to the first point).
pub fn segment_lengths(points: &[Point]) -> Vec<f64> {
    (0..points.len())
        .map(|i| dist(points[(i + 1) % points.len()], points[i]))
        .collect()
}

pub fn closed_length(points: &[Point]) -> f64 {
    segment_lengths(points).iter().sum()
}

/// Signed curvature (1/m) at each sample of a closed polyline; positive turns left.
pub fn curvature(points: &[Point]) -> Vec<f64> {
    let n = points.len();
    let lengths = segment_lengths(points);
    let heading: Vec<f64> = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            (b[1] - a[1]).atan2(b[0] - a[0])
        })
        .collect();
    (0..n)
        .map(|i| {
            let before = (i + n - 1) % n;
            let (sin, cos) = (heading[i] - heading[before]).sin_cos();
            sin.atan2(cos) / ((lengths[i] + lengths[before]) / 2.0)
        })
        .collect()
}

/// `count` points evenly spaced along a closed polyline.
pub fn resample_closed(points: &[Point], count: usize) -> Vec<Point> {
    let n = points.len();
    let mut along = Vec::with_capacity(n + 1);
    let mut total = 0.0;
    along.push(0.0);
    for length in segment_lengths(points) {
        total += length;
        along.push(total);
    }
    let step = total / count as f64;
    let mut seg = 0;
    (0..count)
        .map(|k| {
            let target = k as f64 * step;
            while seg + 1 < n && along[seg + 1] <= target {
                seg += 1;
            }
            let (a, b) = (points[seg], points[(seg + 1) % n]);
            let t = (target - along[seg]) / (along[seg + 1] - along[seg]);
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        })
        .collect()
}

/// Periodic gaussian smoothing (`sigma` in metres) of evenly spaced closed points.
pub fn smooth_closed(points: &[Point], sigma: f64, spacing: f64) -> Vec<Point> {
    let n = points.len();
    let mut planner = FftPlanner::new();
    // The filter is real and even, so x and y travel together as one complex signal.
    let mut signal: Vec<Complex<f64>> = points.iter().map(|p| Complex::new(p[0], p[1])).collect();
    planner.plan_fft_forward(n).process(&mut signal);
    for (k, value) in signal.iter_mut().enumerate() {
        let freq = k.min(n - k) as f64 / (n as f64 * spacing);
        let angle = TAU * freq * sigma;
        *value *= (-0.5 * angle * angle).exp() / n as f64;
    }
    planner.plan_fft_inverse(n).process(&mut signal);
    signal.iter().map(|v| [v.re, v.im]).collect()
}

/// Visit every pair of samples that must keep `width + clearance` metres between them, until
/// `visit` returns false.
///
/// They are the samples (one every two) whose arc separation exceeds a quarter turn around the
/// required gap. Two samples inside the zone of the same crossing are left out: that is where
/// the branches meet.
pub fn clearance_pairs(
    points: &[Point],
    width: f64,
    clearance: f64,
    crossings: &[Crossing],
    mut visit: impl FnMut(Point, Point) -> bool,
) {
    let sub: Vec<Point> = points.iter().step_by(2).copied().collect();
    let n = sub.len();
    let spacing = closed_length(points) / n as f64;
    let zone = crossing_zone(width, clearance);
    // Bit k: the sample is inside the zone of crossing k.
    let zones: Vec<u64> = sub
        .iter()
        .map(|p| {
            let inside = |c: &Crossing| u64::from(dist(*p, [c.x, c.y]) <= zone);
            crossings
                .iter()
                .take(64)
                .enumerate()
                .fold(0, |bits, (k, c)| bits | inside(c) << k)
        })
        .collect();
    let quarter_turn = FRAC_PI_2 * (width + clearance);
    let Some(first) = (1..=n / 2).find(|&gap| gap as f64 * spacing > quarter_turn) else {
        return;
    };
    for i in 0..n {
        for j in (i + first)..n.min(i + n - first + 1) {
            if zones[i] & zones[j] == 0 && !visit(sub[i], sub[j]) {
                return;
            }
        }
    }
}

/// True if parts of the track far apart along the centerline stay far apart in space, so the
/// asphalt never overlaps and a strip of grass always separates neighbouring sections.
pub fn has_clearance(points: &[Point], width: f64, clearance: f64) -> bool {
    let required = width + clearance;
    let mut clear = true;
    clearance_pairs(points, width, clearance, &[], |a, b| {
        let (dx, dy) = (a[0] - b[0], a[1] - b[1]);
        clear = dx * dx + dy * dy >= required * required;
        clear
    });
    clear
}

/// Every place where two non-adjacent stretches of a closed polyline cross.
///
/// A crossing through a sample point counts once, and a grazing contact that yields several
/// neighbouring segment pairs is merged into one crossing. Sorted by the arc position of the
/// first branch.
pub fn find_crossings(points: &[Point]) -> Vec<Crossing> {
    let n = points.len();
    let lengths = segment_lengths(points);
    let mut arc = Vec::with_capacity(n);
    let mut total = 0.0;
    for length in &lengths {
        arc.push(total);
        total += length;
    }
    let dir: Vec<Point> = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            [b[0] - a[0], b[1] - a[1]]
        })
        .collect();
    let mut found = Vec::new();
    for i in 0..n {
        let (a, da) = (points[i], dir[i]);
        for j in (i + 2)..n.min(i + n - 1) {
            let (b, db) = (points[j], dir[j]);
            // Two segments farther apart than their lengths cannot meet.
            let (px, py) = (b[0] - a[0], b[1] - a[1]);
            let reach = lengths[i] + lengths[j];
            if px.abs() > reach || py.abs() > reach {
                continue;
            }
            let denom = da[0] * db[1] - da[1] * db[0];
            if denom.abs() <= PARALLEL_EPS * lengths[i] * lengths[j] {
                continue; // on long straights ``denom`` is rounding noise, not 0
            }
            let t = (px * db[1] - py * db[0]) / denom;
            let u = (px * da[1] - py * da[0]) / denom;
            if !((0.0..1.0).contains(&t) && (0.0..1.0).contains(&u)) {
                continue;
            }
            let cos = (da[0] * db[0] + da[1] * db[1]).abs() / (lengths[i] * lengths[j]);
            found.push(Crossing {
                x: a[0] + t * da[0],
                y: a[1] + t * da[1],
                index_a: i,
                index_b: j,
                s_a: arc[i] + t * lengths[i],
                s_b: arc[j] + u * lengths[j],
                angle: cos.min(1.0).acos(),
            });
        }
    }
    found.sort_by(|a, b| a.s_a.total_cmp(&b.s_a).then(a.s_b.total_cmp(&b.s_b)));
    let mut merged: Vec<Crossing> = Vec::new();
    for c in found {
        if !merged
            .iter()
            .any(|m| dist([c.x, c.y], [m.x, m.y]) < CROSSING_MERGE)
        {
            merged.push(c);
        }
    }
    merged
}

/// Closed path of straight edges joined by a circular arc at each vertex.
///
/// Each arc uses the vertex's radius, shrunk if needed so that consecutive arcs never use more
/// than 90 % of an edge. Returns the dense path and the radii actually used (infinite where
/// the outline goes straight on).
pub fn filleted_polygon(vertices: &[Point], radii: &[f64]) -> (Vec<Point>, Vec<f64>) {
    const STEP: f64 = 0.25;
    let n = vertices.len();
    let lengths = segment_lengths(vertices);
    let out_dir: Vec<Point> = (0..n)
        .map(|i| {
            let (a, b) = (vertices[i], vertices[(i + 1) % n]);
            [(b[0] - a[0]) / lengths[i], (b[1] - a[1]) / lengths[i]]
        })
        .collect();
    let mut turn = Vec::with_capacity(n);
    let mut tangent = Vec::with_capacity(n);
    let mut used = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = (out_dir[(i + n - 1) % n], out_dir[i]);
        let angle = (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]);
        let tan_half = (angle.abs() / 2.0).tan();
        let room = 0.45 * lengths[i].min(lengths[(i + n - 1) % n]);
        let reach = (radii[i] * tan_half).min(room);
        turn.push(angle);
        tangent.push(reach);
        used.push(if tan_half > 1e-9 {
            reach / tan_half
        } else {
            f64::INFINITY
        });
    }

    let mut path = Vec::new();
    for i in 0..n {
        let (a, b, corner) = (out_dir[(i + n - 1) % n], out_dir[i], vertices[i]);
        let arc_start = [corner[0] - a[0] * tangent[i], corner[1] - a[1] * tangent[i]];
        let arc_end = [corner[0] + b[0] * tangent[i], corner[1] + b[1] * tangent[i]];
        if used[i].is_finite() {
            let side = if turn[i] == 0.0 {
                0.0
            } else {
                turn[i].signum()
            };
            let radius = used[i];
            let centre = [
                arc_start[0] - a[1] * radius * side,
                arc_start[1] + a[0] * radius * side,
            ];
            let from = (arc_start[1] - centre[1]).atan2(arc_start[0] - centre[0]);
            let count = ((turn[i].abs() * radius / STEP).ceil() as usize).max(2);
            let step = turn[i] / count as f64;
            path.extend((0..count).map(|k| {
                let (sin, cos) = (from + k as f64 * step).sin_cos();
                [centre[0] + radius * cos, centre[1] + radius * sin]
            }));
        }
        let next = (i + 1) % n;
        let end = [
            vertices[next][0] - b[0] * tangent[next],
            vertices[next][1] - b[1] * tangent[next],
        ];
        let count = ((dist(end, arc_end) / STEP).ceil() as usize).max(1);
        path.extend((0..count).map(|k| {
            let t = k as f64 / count as f64;
            [
                arc_end[0] + (end[0] - arc_end[0]) * t,
                arc_end[1] + (end[1] - arc_end[1]) * t,
            ]
        }));
    }
    (path, used)
}

fn rolled(points: &[Point], first: usize) -> Vec<Point> {
    [&points[first..], &points[..first]].concat()
}

/// Resample and smooth a dense closed path to about one sample per metre. With `length` the
/// path is scaled to that centerline length. Also returns the sample spacing.
fn regular_samples(path: &[Point], length: Option<f64>) -> (Vec<Point>, f64) {
    let current = closed_length(path);
    let target = length.unwrap_or(current);
    let scaled = |points: &[Point], k: f64| -> Vec<Point> {
        points.iter().map(|p| [p[0] * k, p[1] * k]).collect()
    };
    let path = scaled(path, target / current);
    let count = ((target / SAMPLE_SPACING).round_ties_even() as usize).max(8);
    let spacing = target / count as f64;
    let points = smooth_closed(&resample_closed(&path, count), SMOOTHING, spacing);
    let k = target / closed_length(&points);
    (scaled(&points, k), spacing)
}

/// Resample, smooth and validate a dense closed path; None if it is invalid. The returned
/// samples start at the middle of the straightest stretch, which becomes the start line.
pub fn finish_centerline(
    path: &[Point],
    width: f64,
    min_radius: f64,
    clearance: f64,
    length: Option<f64>,
) -> Option<Vec<Point>> {
    let (points, spacing) = regular_samples(path, length);
    let bend: Vec<f64> = curvature(&points).iter().map(|k| k.abs()).collect();
    let tightest = bend.iter().fold(0.0_f64, |a, &b| a.max(b));
    if tightest * min_radius > 1.0 || !has_clearance(&points, width, clearance) {
        return None;
    }
    Some(rolled(&points, straightest_index(&bend, spacing)))
}

/// `finish_centerline` without its validation, for a caller that reports each problem.
pub fn unchecked_centerline(path: &[Point]) -> Vec<Point> {
    let (points, spacing) = regular_samples(path, None);
    let bend: Vec<f64> = curvature(&points).iter().map(|k| k.abs()).collect();
    rolled(&points, straightest_index(&bend, spacing))
}

/// `finish_centerline` for paths that cross themselves, without its validation.
///
/// Sample 0 (the start line) is the sample nearest to `start` when given, or else the
/// straightest stretch that stays clear of every crossing zone. The caller validates the
/// result.
pub fn finish_crossing_centerline(
    path: &[Point],
    width: f64,
    clearance: f64,
    start: Option<Point>,
) -> Vec<Point> {
    let (points, spacing) = regular_samples(path, None);
    if let Some(start) = start {
        let nearest = crate::math::argmin(points.iter().map(|p| dist(*p, start)));
        return rolled(&points, nearest);
    }
    let mut bend: Vec<f64> = curvature(&points).iter().map(|k| k.abs()).collect();
    let keep_out = crossing_zone(width, clearance) + CROSSING_START_MARGIN;
    for c in find_crossings(&points) {
        for (b, p) in bend.iter_mut().zip(&points) {
            let away = dist(*p, [c.x, c.y]);
            // Among equally straight stretches prefer the one farthest from the crossing.
            *b += 0.002 * (1.0 - away / (3.0 * keep_out)).clamp(0.0, 1.0);
            if away < keep_out {
                *b = 1.0;
            }
        }
    }
    rolled(&points, straightest_index(&bend, spacing))
}

/// Middle of the straightest stretch of `START_STRAIGHT` metres.
///
/// On a long straight many stretches are equally straight up to rounding noise: they count as
/// a tie, and the middle of the longest run of ties wins. So the start line does not depend on
/// the platform's arithmetic.
fn straightest_index(bend: &[f64], spacing: f64) -> usize {
    let n = bend.len();
    let window = ((START_STRAIGHT / spacing).round_ties_even() as usize).max(1);
    let back = window / 2;
    let sums: Vec<f64> = (0..n)
        .map(|i| {
            (0..window)
                .map(|k| bend[(i + n * window + k - back) % n])
                .sum()
        })
        .collect();
    let least = sums.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let tied = |i: usize| sums[i % n] <= least + EQUALLY_STRAIGHT;
    // Runs are circular: start counting right after a sample that is not tied.
    let Some(origin) = (0..n).find(|&i| !tied(i)) else {
        return 0;
    };
    let (mut best, mut best_len, mut run) = (0, 0, 0);
    for k in 1..=n {
        let i = origin + k;
        if tied(i) {
            run += 1;
            if run > best_len {
                best_len = run;
                best = (i - (run - 1) / 2) % n;
            }
        } else {
            run = 0;
        }
    }
    best
}

/// Rotate a path counterclockwise around the origin.
pub fn rotated(points: &[Point], angle: f64) -> Vec<Point> {
    debug_assert!(angle.abs() <= 2.0 * PI + 1e-9);
    let (s, c) = angle.sin_cos();
    points
        .iter()
        .map(|p| [p[0] * c - p[1] * s, p[0] * s + p[1] * c])
        .collect()
}

/// Reverse the driving direction but keep sample 0 on the start line.
pub fn reversed(points: &[Point]) -> Vec<Point> {
    let n = points.len();
    (0..n).map(|i| points[(n - i) % n]).collect()
}
