//! Distance rays from the kart to the track edges, in a fan around its heading.

use crate::track::Track;

/// Use every 2nd edge sample: ~2 m chords, < 4 cm off the true edge.
const EDGE_STRIDE: usize = 2;
/// Points classified at a time (one bit each).
const BLOCK: usize = 16;

/// Casts rays spread over a field of view and gives the distance to the first track edge each
/// one crosses, capped at `max_range`.
///
/// Only edge segments within an arc window around the kart's centerline index are tested. A
/// straight ray that stays on the asphalt cannot cover much more arc length than its own
/// length, so a window of 1.5 times the range (plus a margin) contains the first crossing.
///
/// An edge crosses the line of a ray where two consecutive points fall on different sides of
/// it. Telling the side is two products per point, done for a block of points at a time, and
/// the distance is worked out only at those few crossings.
#[derive(Clone, Debug)]
pub struct RaySensor {
    /// Angle of each ray from the heading, from right to left (rad).
    pub angles: Vec<f64>,
    pub max_range: f64,
    /// Sine and cosine of each angle.
    turns: Vec<(f64, f64)>,
    /// Points of the left and right edge as separate `x` and `y`. Wrapped copies at both ends
    /// make every window a contiguous slice.
    edges: [(Vec<f64>, Vec<f64>); 2],
    /// Points in a window.
    window: usize,
    /// Edge points in a lap.
    around: usize,
}

impl RaySensor {
    /// `count` rays over `fov` radians, centred on the heading.
    pub fn new(track: &Track, count: usize, fov: f64, max_range: f64) -> Self {
        assert!(count >= 1, "count must be at least 1");
        let angles: Vec<f64> = if count > 1 {
            let step = fov / (count - 1) as f64;
            (0..count).map(|k| -fov / 2.0 + k as f64 * step).collect()
        } else {
            vec![0.0]
        };
        let around = track.len().div_ceil(EDGE_STRIDE);
        let spacing = track.length / around as f64;
        let reach = (((1.5 * max_range + 10.0) / spacing).ceil() as usize).min(around / 2);
        let wrap = |edge: &[[f64; 2]]| {
            ((around - reach)..(2 * around + reach + 2))
                .map(|k| edge[(k % around) * EDGE_STRIDE])
                .map(|p| (p[0], p[1]))
                .unzip()
        };
        Self {
            turns: angles.iter().map(|a| a.sin_cos()).collect(),
            angles,
            max_range,
            edges: [wrap(&track.left_edge), wrap(&track.right_edge)],
            window: 2 * reach + 2,
            around,
        }
    }

    /// Distances (m) along each ray, for a kart at `(x, y)` near centerline sample `index`.
    pub fn cast(&self, x: f64, y: f64, heading: f64, index: usize, out: &mut [f64]) {
        assert_eq!(out.len(), self.turns.len());
        let first = (index / EDGE_STRIDE) % self.around;
        let window = first..first + self.window;
        let edges = self
            .edges
            .each_ref()
            .map(|(xs, ys)| (&xs[window.clone()], &ys[window.clone()]));
        let (sin_h, cos_h) = heading.sin_cos();
        for (distance, (sin_a, cos_a)) in out.iter_mut().zip(&self.turns) {
            let ray = Ray {
                x,
                y,
                dx: cos_h * cos_a - sin_h * sin_a,
                dy: sin_h * cos_a + cos_h * sin_a,
            };
            *distance = self.max_range;
            for (xs, ys) in edges {
                *distance = distance.min(ray.first_hit(xs, ys));
            }
        }
    }
}

struct Ray {
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
}

impl Ray {
    /// Distance along the ray to the nearest place where the polyline crosses it.
    #[inline]
    fn first_hit(&self, xs: &[f64], ys: &[f64]) -> f64 {
        let mut nearest = f64::INFINITY;
        let right_of = |x: f64, y: f64| (x - self.x) * self.dy - (y - self.y) * self.dx < 0.0;
        // Bit k: point k is on the other side of the ray's line. `last` is the bit before.
        let mut last = u32::from(right_of(xs[0], ys[0]));
        let mut base = 0;
        for (block_x, block_y) in xs.chunks(BLOCK).zip(ys.chunks(BLOCK)) {
            let mut sides = 0_u32;
            if let (Ok(bx), Ok(by)) = (
                <&[f64; BLOCK]>::try_from(block_x),
                <&[f64; BLOCK]>::try_from(block_y),
            ) {
                for k in 0..BLOCK {
                    sides |= u32::from(right_of(bx[k], by[k])) << k;
                }
            } else {
                for (k, (&x, &y)) in block_x.iter().zip(block_y).enumerate() {
                    sides |= u32::from(right_of(x, y)) << k;
                }
            }
            let mut changes = (sides ^ (sides << 1 | last)) & ((1 << block_x.len()) - 1);
            last = sides >> (block_x.len() - 1) & 1;
            while changes != 0 {
                let end = base + changes.trailing_zeros() as usize;
                changes &= changes - 1;
                let t = self.crossing(xs, ys, end - 1);
                if t > 0.0 && t < nearest {
                    nearest = t;
                }
            }
            base += block_x.len();
        }
        nearest
    }

    /// Where the line of the ray meets the segment from point `k` to the next one: the
    /// distance along the ray, negative behind the kart.
    fn crossing(&self, xs: &[f64], ys: &[f64], k: usize) -> f64 {
        let (ex, ey) = (xs[k + 1] - xs[k], ys[k + 1] - ys[k]);
        ((xs[k] - self.x) * ey - (ys[k] - self.y) * ex) / (self.dx * ey - self.dy * ex)
    }
}
