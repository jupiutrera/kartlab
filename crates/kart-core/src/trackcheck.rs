//! Is a track design valid, and if not, what is wrong and where.
//!
//! The limits are the generator's, so every generated and showcase track passes too. Nothing
//! here fails on a bad design: the reasons come back as a list of problems.

use std::collections::HashMap;

use crate::geometry::{
    Point, clearance_pairs, closed_length, curvature, dist, filleted_polygon, find_crossings,
    finish_crossing_centerline, segment_lengths, unchecked_centerline,
};
use crate::levels::{
    BridgeSpec, MIN_LENGTH_RATIO, Over, START_CLEARANCE, bridge_reach, deck_half_length,
    tunnel_half_length,
};
use crate::math::{argmin, modulo};
use crate::track::{
    CROSSING_MAX_CURVATURE, CROSSING_MIN_ANGLE, CROSSING_START_MARGIN, Crossing, crossing_zone,
};
use crate::trackfile::{TrackSpec, general};

/// Tightest centerline radius (m): the generator's, which the kart can always steer.
pub const MIN_RADIUS: f64 = 14.0;
/// Grass gap between non-adjacent sections (m).
pub const CLEARANCE: f64 = 8.0;
pub const MIN_WIDTH: f64 = 8.0;
pub const MAX_WIDTH: f64 = 20.0;
/// Centerline length (m); generated tracks are 700-1200.
pub const MIN_LENGTH: f64 = 400.0;
pub const MAX_LENGTH: f64 = 2500.0;
pub const MIN_CORNERS: usize = 3;
pub const MAX_CORNERS: usize = 40;
pub const MAX_COORDINATE: f64 = 3000.0;
pub const MAX_RADIUS: f64 = 500.0;
/// Shortest straight edge of the polygon, before filleting (m).
pub const MIN_EDGE: f64 = 5.0;
/// A declared start must be this close to the centerline (m).
const START_SNAP: f64 = 3.0;
/// The start line sits on a straight stretch this long around it (m).
const START_HALF_WINDOW: f64 = 30.0;
const START_MAX_CURVATURE: f64 = 1.0 / 100.0;
/// A declared crossing must be this close to a real one (m).
pub const CROSSING_MATCH: f64 = 12.0;

/// One thing wrong with a design.
///
/// The editor reads `code` and the places, never the text; `message` is the Spanish sentence
/// people see. Any place may be missing (a bad width has none).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Problem {
    pub code: &'static str,
    pub message: String,
    /// Indices into `TrackSpec::corners`.
    pub corners: Vec<usize>,
    /// Polygon sides, as pairs of corner indices.
    pub edges: Vec<(usize, usize)>,
    /// World positions (m).
    pub points: Vec<Point>,
    /// The declared crossing the problem is about.
    pub crossing: Option<usize>,
}

impl Problem {
    fn new(code: &'static str, message: String) -> Self {
        Self {
            code,
            message,
            ..Self::default()
        }
    }

    fn at_points(mut self, points: &[Point]) -> Self {
        self.points = points.to_vec();
        self
    }

    fn at_corners(mut self, corners: &[usize], spec: &TrackSpec) -> Self {
        self.corners = corners.to_vec();
        self.points = corners.iter().map(|&i| place(spec, i)).collect();
        self
    }

    fn of_crossing(mut self, crossing: Option<usize>) -> Self {
        self.crossing = crossing;
        self
    }

    /// The design cuts itself and no crossing is declared there.
    pub fn is_cut(&self) -> bool {
        ["polygon_cross", "self_crossing", "crossing_undeclared"].contains(&self.code)
    }

    /// The start line is in a bad place: moving it is the way out.
    pub fn is_of_start(&self) -> bool {
        matches!(
            self.code,
            "start_off_track" | "start_in_curve" | "crossing_start" | "bridge_ramp_start"
        )
    }
}

/// A design analysed.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub problems: Vec<Problem>,
    /// The centerline, whenever it could be built, valid or not.
    pub points: Option<Vec<Point>>,
    /// Centerline length (m).
    pub length: Option<f64>,
    /// Tightest radius of the centerline (m).
    pub min_radius: Option<f64>,
    /// Narrowest grass gap between non-adjacent sections (m).
    pub gap: Option<f64>,
    /// Crossings found on the centerline.
    pub crossings: usize,
    /// False for a quick analysis, whose verdict is only partial.
    pub complete: bool,
}

impl Analysis {
    /// Every check was made and none failed.
    pub fn is_valid(&self) -> bool {
        self.complete && self.problems.is_empty()
    }
}

fn place(spec: &TrackSpec, corner: usize) -> Point {
    [spec.corners[corner][0], spec.corners[corner][1]]
}

/// A figure of a message with the Spanish decimal comma: `12.5` -> `12,5`.
fn num(value: f64) -> String {
    general(value).replace('.', ",")
}

fn fixed(value: f64, digits: usize) -> String {
    format!("{value:.digits$}").replace('.', ",")
}

/// A point in a message, in whole metres.
fn xy(x: f64, y: f64) -> String {
    format!(
        "({}, {})",
        x.round_ties_even() as i64,
        y.round_ties_even() as i64
    )
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a, b| a.max(b.abs()))
}

/// Check a design against everything the generator guarantees.
///
/// With `full` false it skips the checks that compare every part of the track with every
/// other, for a quick answer while something is being dragged: everything it reports is also
/// in the full analysis, but a design without quick problems may still fail that one.
pub fn analyze(spec: &TrackSpec, full: bool) -> Analysis {
    let mut problems = check_parameters(spec);
    let failed = |problems| Analysis {
        problems,
        complete: true,
        ..Analysis::default()
    };
    if !can_be_built(spec) {
        return failed(problems);
    }
    problems.extend(check_polygon(spec));
    if !problems.is_empty() {
        return failed(problems);
    }
    let points = match centerline(spec) {
        Ok(points) => points,
        Err(problems) => return failed(problems),
    };
    let mut analysis = check_centerline(&points, spec, full);
    for problem in &mut analysis.problems {
        blame_nearest_corners(problem, spec);
    }
    analysis.points = Some(points);
    analysis
}

/// A sensible number of corners, all of them within the coordinate limit.
fn can_be_built(spec: &TrackSpec) -> bool {
    let within = |c: &[f64; 3]| c[0].abs() <= MAX_COORDINATE && c[1].abs() <= MAX_COORDINATE;
    (MIN_CORNERS..=MAX_CORNERS).contains(&spec.corners.len()) && spec.corners.iter().all(within)
}

/// The centerline a design would have with all its crossings declared, to find where they are.
/// Sample 0 is where the loader would put the start line. `None` if it cannot be built.
pub fn probe_centerline(spec: &TrackSpec) -> Option<Vec<Point>> {
    let mut probe = TrackSpec {
        start: None,
        bridge: None,
        ..spec.clone()
    };
    if probe.crossings.is_empty() {
        probe.crossings.push([0.0; 2]);
    }
    if !can_be_built(&probe) || !check_polygon(&probe).is_empty() {
        return None;
    }
    centerline(&probe).ok()
}

/// A problem with a place but no corners gets the ones nearest to it (not a crossing or a
/// bridge: the X is where it is, no corner is to blame).
fn blame_nearest_corners(problem: &mut Problem, spec: &TrackSpec) {
    let crossing = problem.code.starts_with("crossing_") || problem.code.starts_with("bridge_");
    if crossing || !problem.corners.is_empty() {
        return;
    }
    for &point in &problem.points {
        let nearest = argmin((0..spec.corners.len()).map(|i| dist(place(spec, i), point)));
        if !problem.corners.contains(&nearest) {
            problem.corners.push(nearest);
        }
    }
}

fn check_parameters(spec: &TrackSpec) -> Vec<Problem> {
    let mut problems = Vec::new();
    if !(MIN_WIDTH..=MAX_WIDTH).contains(&spec.width) {
        problems.push(Problem::new(
            "width_range",
            format!(
                "Anchura {} m: entre {MIN_WIDTH} y {MAX_WIDTH} m",
                num(spec.width)
            ),
        ));
    }
    if !(MIN_CORNERS..=MAX_CORNERS).contains(&spec.corners.len()) {
        problems.push(Problem::new(
            "corner_count",
            format!("Esquinas: entre {MIN_CORNERS} y {MAX_CORNERS}"),
        ));
    }
    for (i, &[x, y, radius]) in spec.corners.iter().enumerate() {
        let mut report = |code, what: String| {
            let message = format!("Esquina {}: {what}", i + 1);
            problems.push(Problem::new(code, message).at_corners(&[i], spec));
        };
        if x.abs() > MAX_COORDINATE || y.abs() > MAX_COORDINATE {
            report(
                "corner_position",
                format!("fuera del límite de ±{MAX_COORDINATE} m"),
            );
        }
        if radius < MIN_RADIUS {
            let what = format!("radio {} m, mínimo {MIN_RADIUS} m", num(radius));
            report("corner_radius_min", what);
        } else if radius > MAX_RADIUS {
            let what = format!("radio {} m, máximo {MAX_RADIUS} m", num(radius));
            report("corner_radius_max", what);
        }
    }
    problems
}

/// First pair of non-adjacent segments of a closed polyline that properly cross.
fn first_cut(points: &[Point]) -> Option<(usize, usize)> {
    const EPS: f64 = 1e-9;
    let n = points.len();
    let side = |p: Point, q: Point, r: Point| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        for j in (i + 2)..n.min(i + n - 1) {
            let (c, d) = (points[j], points[(j + 1) % n]);
            if side(a, b, c) * side(a, b, d) < -EPS && side(c, d, a) * side(c, d, b) < -EPS {
                return Some((i, j));
            }
        }
    }
    None
}

/// Where segment `ab` meets `cd` (the mean of the four ends if they are parallel).
fn meeting_point(a: Point, b: Point, c: Point, d: Point) -> Point {
    let (r, s) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
    let denom = r[0] * s[1] - r[1] * s[0];
    if denom.abs() > 1e-12 {
        let t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / denom;
        return [a[0] + t * r[0], a[1] + t * r[1]];
    }
    [
        (a[0] + b[0] + c[0] + d[0]) / 4.0,
        (a[1] + b[1] + c[1] + d[1]) / 4.0,
    ]
}

/// Edge lengths and crossings of the corner polygon, before any rounding. With declared
/// crossings the polygon may cut itself: whether each cut is declared and clean is decided
/// later, on the finished centerline.
fn check_polygon(spec: &TrackSpec) -> Vec<Problem> {
    let corners: Vec<Point> = (0..spec.corners.len()).map(|i| place(spec, i)).collect();
    let n = corners.len();
    let mut problems = Vec::new();
    for (i, length) in segment_lengths(&corners).into_iter().enumerate() {
        if length < MIN_EDGE {
            let j = (i + 1) % n;
            let message = format!(
                "Esquinas {} y {} a {} m: mínimo {MIN_EDGE} m",
                i + 1,
                j + 1,
                fixed(length, 1)
            );
            let mut problem = Problem::new("edge_short", message).at_corners(&[i, j], spec);
            problem.edges = vec![(i, j)];
            problems.push(problem);
        }
    }
    if !problems.is_empty() || !spec.crossings.is_empty() {
        return problems;
    }
    if let Some((a, c)) = first_cut(&corners) {
        let (b, d) = ((a + 1) % n, (c + 1) % n);
        let message = format!(
            "El tramo {}-{} corta el tramo {}-{}",
            a + 1,
            b + 1,
            c + 1,
            d + 1
        );
        let mut problem = Problem::new("polygon_cross", message);
        problem.corners = vec![a, b, c, d];
        problem.edges = vec![(a, b), (c, d)];
        problem.points = vec![meeting_point(
            corners[a], corners[b], corners[c], corners[d],
        )];
        problems.push(problem);
    }
    problems
}

/// Centerline of a design whose polygon is fine, through the generator's own functions, or the
/// problems found while rounding the corners.
fn centerline(spec: &TrackSpec) -> Result<Vec<Point>, Vec<Problem>> {
    let corners: Vec<Point> = (0..spec.corners.len()).map(|i| place(spec, i)).collect();
    let radii: Vec<f64> = spec.corners.iter().map(|c| c[2]).collect();
    let (path, used) = filleted_polygon(&corners, &radii);
    // As in the generator, a radius is an upper bound: when the neighbouring arcs would use
    // more than 90 % of an edge it shrinks, and only a result below the minimum is rejected.
    let misfits: Vec<Problem> = (0..corners.len())
        .filter(|&i| used[i] < MIN_RADIUS - 1e-6)
        .map(|i| {
            let message = format!(
                "Esquina {}: el radio {} m no cabe, queda en {} m",
                i + 1,
                num(radii[i]),
                fixed(used[i], 1)
            );
            Problem::new("corner_radius_fit", message).at_corners(&[i], spec)
        })
        .collect();
    if !misfits.is_empty() {
        return Err(misfits);
    }
    // The length is known here; the checks that follow must never see an enormous track.
    let length = closed_length(&path);
    if !(MIN_LENGTH..=MAX_LENGTH).contains(&length) {
        return Err(vec![length_problem(length)]);
    }
    if spec.crossings.is_empty() {
        return Ok(unchecked_centerline(&path));
    }
    let points = finish_crossing_centerline(&path, spec.width, CLEARANCE, spec.start);
    match spec.start.and_then(|start| check_start(&points, start)) {
        Some(mut problem) => {
            blame_nearest_corners(&mut problem, spec);
            Err(vec![problem])
        }
        None => Ok(points),
    }
}

/// A declared start must be on the centerline, on a straight stretch (sample 0 is it).
fn check_start(points: &[Point], start: Point) -> Option<Problem> {
    let offset = dist(points[0], start);
    if offset > START_SNAP {
        let away = if offset < 10_000.0 {
            format!("{} m", fixed(offset, 1))
        } else {
            "más de 10000 m".to_owned()
        };
        let message = format!("La salida está a {away} del circuito (máximo {START_SNAP} m)");
        return Some(Problem::new("start_off_track", message).at_points(&[start]));
    }
    let n = points.len();
    let reach = (START_HALF_WINDOW * n as f64 / closed_length(points)).round_ties_even() as usize;
    let bend = curvature(points);
    let near = largest((0..=2 * reach).map(|k| bend[(k + n - reach) % n]));
    (near > START_MAX_CURVATURE).then(|| {
        let straight = 2.0 * START_HALF_WINDOW;
        let message = format!("La salida está en una curva: hacen falta {straight} m rectos");
        Problem::new("start_in_curve", message).at_points(&[start])
    })
}

fn length_problem(length: f64) -> Problem {
    let message = format!(
        "Longitud {} m: entre {MIN_LENGTH} y {MAX_LENGTH} m",
        fixed(length, 0)
    );
    Problem::new("length_range", message)
}

/// The checks on a finished centerline: length, tightest curve, self-crossing, clearance
/// between non-adjacent sections and, for a design with crossings, that they are clean.
fn check_centerline(points: &[Point], spec: &TrackSpec, full: bool) -> Analysis {
    let mut problems = Vec::new();
    let length = closed_length(points);
    let bend = curvature(points);
    let tightest = largest(bend.iter().copied());
    let min_radius = 1.0 / tightest;
    let length_ok = (MIN_LENGTH..=MAX_LENGTH).contains(&length);
    if !length_ok {
        problems.push(length_problem(length));
    }
    if tightest * MIN_RADIUS > 1.0 {
        let place = argmin(bend.iter().map(|k| -k.abs()));
        let message = format!(
            "Curva muy cerrada: radio {} m, mínimo {MIN_RADIUS} m",
            fixed(min_radius, 1)
        );
        problems.push(Problem::new("tight_curve", message).at_points(&[points[place]]));
    }
    let mut analysis = Analysis {
        length: Some(length),
        min_radius: Some(min_radius),
        complete: full,
        ..Analysis::default()
    };
    if full && length_ok {
        if spec.crossings.is_empty() {
            let half: Vec<Point> = points.iter().step_by(2).copied().collect();
            if let Some((a, b)) = first_cut(&half) {
                let at = |k: usize| half[k % half.len()];
                let place = meeting_point(at(a), at(a + 1), at(b), at(b + 1));
                let message = "El circuito se cruza consigo mismo".to_owned();
                problems.push(Problem::new("self_crossing", message).at_points(&[place]));
            } else {
                analysis.gap = Some(check_clearance(points, spec.width, &[], &mut problems));
            }
        } else {
            let found = find_crossings(points);
            check_crossings(points, &bend, spec, &found, &mut problems);
            analysis.gap = Some(check_clearance(points, spec.width, &found, &mut problems));
            if let Some(bridge) = &spec.bridge {
                check_bridge(points, &bend, spec, &found, bridge, &mut problems);
            }
            analysis.crossings = found.len();
        }
    }
    analysis.problems = problems;
    analysis
}

/// Narrowest grass gap (m) between parts of the track that must keep their distance; reports
/// it if it is too small.
fn check_clearance(
    points: &[Point],
    width: f64,
    crossings: &[Crossing],
    problems: &mut Vec<Problem>,
) -> f64 {
    let mut closest = (f64::INFINITY, [0.0; 2], [0.0; 2]);
    clearance_pairs(points, width, CLEARANCE, crossings, |a, b| {
        let (dx, dy) = (a[0] - b[0], a[1] - b[1]);
        let d2 = dx * dx + dy * dy;
        if d2 < closest.0 {
            closest = (d2, a, b);
        }
        true
    });
    let (d2, a, b) = closest;
    let gap = d2.sqrt() - width;
    let required = width + CLEARANCE;
    if d2 < required * required {
        let (code, except) = if crossings.is_empty() {
            ("clearance", "")
        } else {
            ("clearance_crossings", " fuera de los cruces")
        };
        let message = format!(
            "Dos tramos muy cerca{except}: {} m de hierba, mínimo {CLEARANCE} m",
            fixed(gap, 1)
        );
        problems.push(Problem::new(code, message).at_points(&[a, b]));
    }
    gap
}

/// For each declared crossing, the index in `found` of the real crossing it names: the nearest
/// one within `CROSSING_MATCH` metres.
pub fn match_declared(found: &[Crossing], declared: &[Point]) -> Vec<Option<usize>> {
    declared
        .iter()
        .map(|&point| {
            let away = |c: &Crossing| dist([c.x, c.y], point);
            let nearest = argmin(found.iter().map(away));
            found
                .get(nearest)
                .filter(|c| away(c) <= CROSSING_MATCH)
                .map(|_| nearest)
        })
        .collect()
}

/// The centerline may cross itself only where declared, and only as a clean X.
fn check_crossings(
    points: &[Point],
    bend: &[f64],
    spec: &TrackSpec,
    found: &[Crossing],
    problems: &mut Vec<Problem>,
) {
    let mut claimed: HashMap<usize, usize> = HashMap::new();
    for (k, real) in match_declared(found, &spec.crossings)
        .into_iter()
        .enumerate()
    {
        let point = spec.crossings[k];
        let (code, message) = match real {
            None => (
                "crossing_missing",
                format!(
                    "El cruce {} no existe: no hay corte a {CROSSING_MATCH} m de {}",
                    k + 1,
                    xy(point[0], point[1])
                ),
            ),
            Some(real) => match claimed.get(&real) {
                Some(other) => (
                    "crossing_duplicate",
                    format!("Los cruces {} y {} son el mismo", other + 1, k + 1),
                ),
                None => {
                    claimed.insert(real, k);
                    continue;
                }
            },
        };
        problems.push(
            Problem::new(code, message)
                .at_points(&[point])
                .of_crossing(Some(k)),
        );
    }
    let zone = crossing_zone(spec.width, CLEARANCE);
    for (i, c) in found.iter().enumerate() {
        let declared = claimed.get(&i).copied();
        let mut report = |code, what: String| {
            let message = format!("Cruce en {} {what}", xy(c.x, c.y));
            let problem = Problem::new(code, message).at_points(&[[c.x, c.y]]);
            problems.push(problem.of_crossing(declared));
        };
        if declared.is_none() {
            report("crossing_undeclared", "sin declarar".into());
            continue;
        }
        if c.angle < CROSSING_MIN_ANGLE {
            let (angle, least) = (c.angle.to_degrees(), CROSSING_MIN_ANGLE.to_degrees());
            let what = format!(
                "muy oblicuo: {}°, mínimo {}°",
                fixed(angle, 0),
                fixed(least, 0)
            );
            report("crossing_oblique", what);
        }
        let away = |p: &Point| dist(*p, [c.x, c.y]);
        let near = points
            .iter()
            .zip(bend)
            .filter(|(p, _)| away(p) <= zone)
            .map(|(_, k)| *k);
        if largest(near) > CROSSING_MAX_CURVATURE {
            let what = format!("muy cerca de una curva: hacen falta {} m rectos", num(zone));
            report("crossing_curve", what);
        }
        if away(&points[0]) < zone + CROSSING_START_MARGIN {
            report("crossing_start", "muy cerca de la meta".into());
        }
    }
}

/// The bridge must fit: its crossing exists, the ramp stays clear of the start line, the deck
/// is straight, the track is long enough and nothing else touches the ramps.
fn check_bridge(
    points: &[Point],
    bend: &[f64],
    spec: &TrackSpec,
    found: &[Crossing],
    bridge: &BridgeSpec,
    problems: &mut Vec<Problem>,
) {
    let width = spec.width;
    if bridge.crossing >= spec.crossings.len() {
        let message = format!(
            "El puente usa el cruce {}, que no existe",
            bridge.crossing + 1
        );
        problems.push(Problem::new("bridge_crossing", message));
        return;
    }
    let Some(real) = match_declared(found, &spec.crossings)[bridge.crossing] else {
        return; // the declared crossing does not exist: already reported
    };
    let crossing = &found[real];
    let place = xy(crossing.x, crossing.y);
    let mut report = |code, message: String| {
        let problem = Problem::new(code, message).at_points(&[[crossing.x, crossing.y]]);
        problems.push(problem.of_crossing(Some(bridge.crossing)));
    };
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
    let apart = |a: f64, b: f64| (modulo(a - b + length / 2.0, length) - length / 2.0).abs();

    let reach = bridge_reach(width, crossing.angle, bridge);
    let deck_half = deck_half_length(width, crossing.angle);
    if apart(0.0, s_over) <= reach + START_CLEARANCE {
        report(
            "bridge_ramp_start",
            format!(
                "La rampa del puente en {place} llega a la meta: hacen falta {} m libres desde \
                 el cruce",
                fixed(reach + START_CLEARANCE, 0)
            ),
        );
    }
    let deck = arc
        .iter()
        .zip(bend)
        .filter(|(s, _)| apart(**s, s_over) <= deck_half);
    if largest(deck.map(|(_, k)| *k)) > CROSSING_MAX_CURVATURE {
        report(
            "bridge_deck_bend",
            format!(
                "El tablero del puente en {place} no es recto: hacen falta {} m rectos",
                fixed(2.0 * deck_half, 0)
            ),
        );
    }
    if length < MIN_LENGTH_RATIO * 2.0 * reach {
        report(
            "bridge_too_short",
            format!(
                "El puente en {place} mide {} m con las rampas: el circuito ({} m) debe ser al \
                 menos {MIN_LENGTH_RATIO} veces más largo",
                fixed(2.0 * reach, 0),
                fixed(length, 0)
            ),
        );
    }
    if apart(s_over, s_under) <= 2.0 * (reach + width) {
        report(
            "bridge_branches_close",
            format!("Las dos ramas del puente en {place} están muy juntas"),
        );
    }
    // No other part of the road may run through the ground under the ramps.
    let tunnel = tunnel_half_length(width, crossing.angle) + 2.0;
    let ramp: Vec<Point> = (0..points.len())
        .filter(|&i| apart(arc[i], s_over) <= reach)
        .map(|i| points[i])
        .collect();
    let blocked = (0..points.len())
        .filter(|&i| apart(arc[i], s_over) > reach + width && apart(arc[i], s_under) > tunnel)
        .any(|i| ramp.iter().any(|&p| dist(points[i], p) < width / 2.0 + 2.0));
    if blocked {
        report(
            "bridge_ramp_blocked",
            format!("Otra parte del circuito pasa por la rampa del puente en {place}"),
        );
    }
}
