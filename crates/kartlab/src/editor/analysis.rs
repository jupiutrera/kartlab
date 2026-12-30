//! The validator's verdict on the design, with what is needed to draw its road.

use kart_core::geometry::{Point, dist, find_crossings, segment_lengths};
use kart_core::levels::{Over, bridge_reach, deck_half_length, tunnel_half_length};
use kart_core::math::{argmin, modulo};
use kart_core::trackcheck::{Analysis, Problem, analyze, match_declared, probe_centerline};
use kart_core::trackfile::TrackSpec;

/// The stretches of the road around the bridge, one flag per sample.
pub struct BridgeView {
    /// Deck and ramps of the road that goes over.
    pub over: Vec<bool>,
    /// The flat deck.
    pub deck: Vec<bool>,
    /// The tunnel of the road that goes under.
    pub under: Vec<bool>,
}

/// The road of an analysed design.
pub struct Road {
    pub centre: Vec<Point>,
    pub left: Vec<Point>,
    pub right: Vec<Point>,
    /// Unit vector to the left at each sample.
    pub normals: Vec<Point>,
    pub bridge: Option<BridgeView>,
}

impl Road {
    /// The sample of the start line of `spec`, which may have moved since this was made.
    pub fn start(&self, spec: &TrackSpec) -> usize {
        let nearest = |start| argmin(self.centre.iter().map(|p| dist(*p, start)));
        spec.start.map_or(0, nearest)
    }

    pub fn offset(&self, by: f64) -> Vec<Point> {
        let along = self.centre.iter().zip(&self.normals);
        along
            .map(|(p, n)| [p[0] + n[0] * by, p[1] + n[1] * by])
            .collect()
    }
}

/// The analysis of one design. It takes a few milliseconds at most, so it is simply redone
/// after every change.
pub struct Checked {
    pub analysis: Analysis,
    /// Missing when the corners do not make a road.
    pub road: Option<Road>,
}

impl Checked {
    pub fn new(spec: &TrackSpec) -> Self {
        let analysis = analyze(spec, true);
        let centre = analysis.points.clone().or_else(|| {
            // With only the start line out of place there is a road, and the line has to be in
            // sight to be moved.
            let only_that = analysis.problems.iter().all(Problem::is_of_start);
            only_that.then(|| probe_centerline(spec)).flatten()
        });
        let road = centre.map(|centre| {
            let n = centre.len();
            let normals = (0..n)
                .map(|i| {
                    let (a, b) = (centre[(i + n - 1) % n], centre[(i + 1) % n]);
                    let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
                    let norm = tx.hypot(ty);
                    let norm = if norm == 0.0 { 1.0 } else { norm };
                    [-ty / norm, tx / norm]
                })
                .collect();
            let bridge = find_bridge(spec, &centre);
            let mut road = Road {
                centre,
                left: Vec::new(),
                right: Vec::new(),
                normals,
                bridge,
            };
            road.left = road.offset(spec.width / 2.0);
            road.right = road.offset(-spec.width / 2.0);
            road
        });
        Self { analysis, road }
    }
}

/// Where the bridge is, as the validator places it. `None` without a bridge or while its
/// crossing is not there.
fn find_bridge(spec: &TrackSpec, points: &[Point]) -> Option<BridgeView> {
    let bridge = spec.bridge?;
    let found = find_crossings(points);
    let which = (*match_declared(&found, &spec.crossings).get(bridge.crossing)?)?;
    let crossing = found[which];
    let mut length = 0.0;
    let arc: Vec<f64> = segment_lengths(points)
        .into_iter()
        .map(|segment| {
            length += segment;
            length - segment
        })
        .collect();
    let (s_over, s_under) = match bridge.over {
        Over::First => (crossing.s_a, crossing.s_b),
        Over::Second => (crossing.s_b, crossing.s_a),
    };
    let within = |at: f64, reach: f64| {
        arc.iter()
            .map(|s| (modulo(s - at + length / 2.0, length) - length / 2.0).abs() <= reach)
            .collect()
    };
    Some(BridgeView {
        over: within(s_over, bridge_reach(spec.width, crossing.angle, &bridge)),
        deck: within(s_over, deck_half_length(spec.width, crossing.angle)),
        under: within(s_under, tunnel_half_length(spec.width, crossing.angle)),
    })
}

/// The sample indices of each stretch of a closed road where `mask` holds, in driving order
/// (a stretch may cross the start line).
pub fn runs(mask: &[bool]) -> Vec<Vec<usize>> {
    let n = mask.len();
    // Starting from a sample outside every stretch, none of them wraps around.
    let first = mask.iter().position(|&held| !held).unwrap_or(0);
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut open = false;
    for i in (0..n).map(|k| (first + k) % n) {
        if mask[i] {
            if !open {
                runs.push(Vec::new());
            }
            runs.last_mut().expect("a run is open").push(i);
        }
        open = mask[i];
    }
    runs
}
