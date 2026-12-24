//! The reference tracks never move.
//!
//! The evaluation tracks, ten training tracks and the showcase tracks are what every result of
//! the project was measured on: a change to the generator, the smoothing or the file format
//! that moves them would silently break every comparison. `golden/track_pins.json` holds the
//! point count, the width, the closed length, the driving direction and 128 evenly spaced
//! points of each. If this fails, fix the change, never the data.
//!
//! The pin does not depend on which sample is first: that is a near tie between straights.

use std::collections::BTreeSet;
use std::sync::Arc;

use kart_core::geometry::closed_length;
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{
    EVAL_TRACKS, SHOWCASE, TRAIN_SEED_LIMIT, eval_track, showcase_track, train_track,
};
use serde_json::Value;

type Point = [f64; 2];

fn pins() -> Value {
    serde_json::from_str(include_str!("../golden/track_pins.json")).unwrap()
}

fn distance_to_loop(q: Point, polyline: &[Point]) -> f64 {
    let mut nearest = f64::INFINITY;
    for (i, a) in polyline.iter().enumerate() {
        let b = polyline[(i + 1) % polyline.len()];
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let t = (((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
        nearest = nearest.min((a[0] + t * dx - q[0]).hypot(a[1] + t * dy - q[1]));
    }
    nearest
}

fn assert_pinned(track: &Arc<Track>, pin: &Value) {
    let name = &track.name;
    let points = &track.points;
    let number = |key: &str| pin[key].as_f64().unwrap();
    assert_eq!(points.len() as f64, number("count"), "{name}");
    assert_eq!(track.width, number("width"), "{name}");
    assert!(
        (closed_length(points) - number("length")).abs() < 1e-3,
        "{name}: length"
    );
    let area: f64 = (0..points.len())
        .map(|i| {
            let (p, q) = (points[i], points[(i + 1) % points.len()]);
            p[0] * q[1] - q[0] * p[1]
        })
        .sum();
    assert_eq!(
        area > 0.0,
        pin["ccw"].as_bool().unwrap(),
        "{name}: direction"
    );
    let pinned: Vec<Point> = serde_json::from_value(pin["points"].clone()).unwrap();
    for &q in &pinned {
        let off = distance_to_loop(q, points);
        assert!(off < 1e-5, "{name}: shape moved by {off} m");
    }
    // The other way round, coarsely: chords of 128 points cut the corners.
    for &q in points.iter().step_by(8) {
        let off = distance_to_loop(q, &pinned);
        assert!(off < 1.0, "{name}: shape moved by {off} m");
    }
}

fn keys(group: &Value) -> BTreeSet<String> {
    group.as_object().unwrap().keys().cloned().collect()
}

#[test]
fn the_evaluation_tracks_do_not_move() {
    let pins = pins();
    let seeds: BTreeSet<String> = (0..EVAL_TRACKS as u32)
        .map(|index| (TRAIN_SEED_LIMIT + index).to_string())
        .collect();
    assert_eq!(keys(&pins["eval"]), seeds);
    for index in 0..EVAL_TRACKS {
        let track = eval_track(index).unwrap();
        let seed = track.seed.unwrap().to_string();
        assert_pinned(&track, &pins["eval"][seed]);
    }
}

#[test]
fn the_training_tracks_do_not_move() {
    let pins = pins();
    assert_eq!(pins["train"].as_object().unwrap().len(), 10);
    for seed in 0..10 {
        let track = train_track(seed, &TrackParams::default()).unwrap();
        assert_pinned(&track, &pins["train"][seed.to_string()]);
    }
}

#[test]
fn the_showcase_tracks_do_not_move() {
    let pins = pins();
    let named: BTreeSet<String> = SHOWCASE.iter().map(|d| d.key.to_owned()).collect();
    assert_eq!(keys(&pins["showcase"]), named);
    for design in &SHOWCASE {
        let track = showcase_track(design.key).unwrap();
        assert_pinned(&track, &pins["showcase"][design.key]);
    }
}

#[test]
fn a_pin_notices_a_millimetre_and_another_width() {
    let pins = pins();
    let track = train_track(0, &TrackParams::default()).unwrap();
    for (shift, width) in [(1e-3, track.width), (0.0, track.width + 1.0)] {
        let points = track.points.iter().map(|p| [p[0] + shift, p[1]]).collect();
        let moved = Arc::new(Track::new(points, width, "moved", 8.0));
        let caught = std::panic::catch_unwind(|| assert_pinned(&moved, &pins["train"]["0"]));
        assert!(caught.is_err());
    }
}
