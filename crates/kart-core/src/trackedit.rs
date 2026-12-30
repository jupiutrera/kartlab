//! Editing the crossings of a design: declare one, keep it where the road crosses, make it a
//! bridge, remove it.
//!
//! A crossing is declared as an approximate point, and a design is only valid while each
//! declared point is near a real crossing of the centerline. `declare_crossing` writes the
//! point of a real one, and `follow_crossings` moves the declared points (and the start line)
//! along when an edit moves the road, so dragging a corner does not break a crossing.

use crate::geometry::{Point, dist, find_crossings};
use crate::levels::{BridgeSpec, Over};
use crate::math::{argmin, round_to};
use crate::track::Crossing;
use crate::trackcheck::{match_declared, probe_centerline};
use crate::trackfile::{MAX_CROSSINGS, TrackSpec};

/// Declared points are kept to 0.1 m, so the JSON stays readable.
const COORD_DECIMALS: usize = 1;
/// A declared point this close to its real crossing is left alone (m).
const FOLLOW_TOLERANCE: f64 = 0.5;
/// A real crossing that moved less than this has not moved (m).
const CUT_MOVED: f64 = 0.01;
/// A start line moves with the road if the road passed within this (m).
const START_FOLLOW: f64 = 20.0;

fn rounded(p: Point) -> Point {
    p.map(|v| round_to(v, COORD_DECIMALS))
}

/// The point of the centerline nearest to `p`.
fn nearest_on(points: &[Point], p: Point) -> Point {
    let n = points.len();
    let foot = |i: usize| {
        let (a, b) = (points[i], points[(i + 1) % n]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let length2 = (d[0] * d[0] + d[1] * d[1]).max(1e-12);
        let t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / length2;
        let t = t.clamp(0.0, 1.0);
        [a[0] + t * d[0], a[1] + t * d[1]]
    };
    foot(argmin((0..n).map(|i| dist(foot(i), p))))
}

/// The real crossings of a centerline that no declared crossing names yet.
fn free_among(found: &[Crossing], declared: &[Point]) -> Vec<Crossing> {
    let taken = match_declared(found, declared);
    let is_free = |k: &usize| !taken.contains(&Some(*k));
    (0..found.len()).filter(is_free).map(|k| found[k]).collect()
}

/// The real crossings of the design that no declared crossing names yet.
pub fn free_crossings(spec: &TrackSpec) -> Vec<Crossing> {
    probe_centerline(spec).map_or_else(Vec::new, |points| {
        free_among(&find_crossings(&points), &spec.crossings)
    })
}

/// Declare the free crossing nearest to `near` (the first one if `None`), at its real point.
///
/// A design without `start` gets one, on the straight the loader would pick. `None` if there
/// is nothing to declare or no room for another.
pub fn declare_crossing(spec: &TrackSpec, near: Option<Point>) -> Option<TrackSpec> {
    if spec.crossings.len() >= MAX_CROSSINGS {
        return None;
    }
    let points = probe_centerline(spec)?;
    let free = free_among(&find_crossings(&points), &spec.crossings);
    let nearest = near.map_or(0, |p| argmin(free.iter().map(|c| dist([c.x, c.y], p))));
    let chosen = free.get(nearest)?;
    let mut changed = spec.clone();
    changed.crossings.push(rounded([chosen.x, chosen.y]));
    changed.start = Some(spec.start.unwrap_or_else(|| rounded(points[0])));
    Some(changed)
}

/// Remove declared crossing `index`, and the bridge with it if it was the bridge. With no
/// crossing left the design has no `start` either: it is an ordinary track again.
pub fn remove_crossing(spec: &TrackSpec, index: usize) -> TrackSpec {
    let mut changed = spec.clone();
    changed.crossings.remove(index);
    changed.bridge = spec.bridge.filter(|bridge| bridge.crossing != index);
    if let Some(bridge) = &mut changed.bridge
        && bridge.crossing > index
    {
        bridge.crossing -= 1;
    }
    if changed.crossings.is_empty() {
        changed.start = None;
    }
    changed
}

/// Level crossing <-> bridge. `None` if another crossing already is the bridge: a file holds
/// at most one.
pub fn toggle_bridge(spec: &TrackSpec, index: usize) -> Option<TrackSpec> {
    let bridge = match spec.bridge {
        None => Some(BridgeSpec::at(index)),
        Some(bridge) if bridge.crossing == index => None,
        Some(_) => return None,
    };
    Some(TrackSpec {
        bridge,
        ..spec.clone()
    })
}

/// Swap which branch of the bridge at `index` goes over. `None` if it is not the bridge.
pub fn flip_over(spec: &TrackSpec, index: usize) -> Option<TrackSpec> {
    let mut changed = spec.clone();
    let bridge = changed.bridge.as_mut().filter(|b| b.crossing == index)?;
    bridge.over = the_other(bridge.over);
    Some(changed)
}

fn the_other(branch: Over) -> Over {
    match branch {
        Over::First => Over::Second,
        Over::Second => Over::First,
    }
}

/// Put the start line where the road passes nearest to `near`. `None` without crossings, where
/// the line goes by itself on the straightest stretch, or if there is no road.
///
/// The branches of a bridge are named in driving order from the start line. If the line goes
/// past one of them the names swap, so the road on top is still the same.
pub fn move_start(spec: &TrackSpec, near: Point) -> Option<TrackSpec> {
    if spec.crossings.is_empty() {
        return None;
    }
    let points = probe_centerline(spec)?;
    let place = rounded(nearest_on(&points, near));
    let mut changed = spec.clone();
    changed.start = Some(place);
    if let Some(bridge) = &mut changed.bridge {
        let found = find_crossings(&points);
        let named = match_declared(&found, &spec.crossings);
        if let Some(&Some(k)) = named.get(bridge.crossing) {
            let n = points.len();
            // Which branch comes first after a start line at `start`.
            let a_first = |start: Point| {
                let from = argmin(points.iter().map(|p| dist(*p, start)));
                let ahead = |index: usize| (index + n - from) % n;
                ahead(found[k].index_a) < ahead(found[k].index_b)
            };
            // Without a `start` the loader picks the place: sample 0.
            if a_first(spec.start.unwrap_or(points[0])) != a_first(place) {
                bridge.over = the_other(bridge.over);
            }
        }
    }
    Some(changed)
}

/// After an edit moved the road, move each declared crossing to the real crossing it names and
/// the start line to where the road passes now.
///
/// `before` is the design the edit started from. A crossing that did not really move keeps its
/// declared point. While the road crosses itself the same number of times, each declared
/// crossing follows its own real one however far it went, as in a fast drag. A crossing that
/// is gone stays where it was, and the validator reports it.
pub fn follow_crossings(spec: &TrackSpec, before: Option<&TrackSpec>) -> TrackSpec {
    let mut changed = spec.clone();
    if spec.crossings.is_empty() {
        return changed;
    }
    let Some(points) = probe_centerline(spec) else {
        return changed;
    };
    let found = find_crossings(&points);
    let (mut old, mut same_count) = (vec![None; spec.crossings.len()], false);
    if let Some(before) = before.filter(|before| before.crossings == spec.crossings) {
        let cuts = probe_centerline(before).map_or_else(Vec::new, |p| find_crossings(&p));
        let place = |k: Option<usize>| k.map(|k| [cuts[k].x, cuts[k].y]);
        old = match_declared(&cuts, &spec.crossings)
            .into_iter()
            .map(place)
            .collect();
        same_count = cuts.len() == found.len();
    }
    let by_distance = match_declared(&found, &spec.crossings);
    let mut used = Vec::new();
    for (i, &declared) in spec.crossings.iter().enumerate() {
        let now = match old[i] {
            Some(was) if same_count => Some(argmin(found.iter().map(|c| dist(was, [c.x, c.y])))),
            _ => by_distance[i],
        };
        let Some(now) = now.filter(|k| !used.contains(k)) else {
            continue;
        };
        used.push(now);
        let place = [found[now].x, found[now].y];
        let stayed = match old[i] {
            Some(was) => dist(place, was) <= CUT_MOVED,
            None => dist(place, declared) <= FOLLOW_TOLERANCE,
        };
        if !stayed {
            changed.crossings[i] = rounded(place);
        }
    }
    changed.start = spec.start.map(|start| follow_start(&points, start));
    changed
}

/// The start line on the road again: the nearest point of the centerline, if the road passed
/// near it and it is off the road now.
fn follow_start(points: &[Point], start: Point) -> Point {
    let nearest = nearest_on(points, start);
    let away = dist(nearest, start);
    if away <= FOLLOW_TOLERANCE || away > START_FOLLOW {
        start
    } else {
        rounded(nearest)
    }
}
