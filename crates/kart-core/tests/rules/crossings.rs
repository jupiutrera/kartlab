//! A track that crosses itself on the level. No turn at the crossing earns anything.

use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::math::modulo;
use kart_core::race::{Racer, Start};
use kart_core::track::{Crossing, Track};

use crate::{drive_laps, racer_at, track_file, turn_onto};

fn eight() -> (Arc<Track>, Crossing) {
    let track = track_file("ocho.json");
    let crossing = track.crossings[0];
    assert_eq!(track.crossings.len(), 1);
    (track, crossing)
}

#[test]
fn the_hint_decides_the_branch_at_the_crossing() {
    let (track, c) = eight();
    let (x, y, _) = track.pose_at(c.s_a, 3.0);
    for index in [c.index_a, c.index_b] {
        let found = track.locate_from(x, y, index);
        assert!(found.index.abs_diff(index) < 8 && found.lateral.abs() <= track.half_width);
    }
    // On road B beyond the edge of road A, the kart is on B whatever the hint says.
    let ahead = track.half_width + 3.0;
    let (x, y, _) = track.pose_at(c.s_b + ahead, 0.0);
    let moved = track.locate_from(x, y, c.index_a);
    assert!((moved.s - (c.s_b + ahead)).abs() < 3.0 && moved.lateral.abs() < 0.5);
}

#[test]
fn the_other_road_is_asphalt() {
    let (track, c) = eight();
    for s in [c.s_a, c.s_b] {
        for lateral in [0.5 - track.half_width, 0.0, track.half_width - 0.5] {
            let (x, y, _) = track.pose_at(s + 4.0, lateral);
            assert!(track.contains(x, y));
        }
    }
    let corner = (track.half_width + 2.0) * 2.0_f64.sqrt();
    assert!(!track.contains(c.x + corner, c.y));
}

#[test]
fn driving_straight_through_is_plain_progress_on_asphalt() {
    let (track, c) = eight();
    for s in [c.s_a, c.s_b] {
        let mut racer = racer_at(&track, s - 70.0, 12.0);
        while racer.position.s < s + 30.0 {
            assert!(racer.time < 20.0);
            let before = racer.position.index;
            let gained = racer.step(0.0, 0.6);
            assert!(!racer.on_grass() && gained.abs() < 0.5);
            assert!((before..=before + 1).contains(&racer.position.index));
        }
        assert!((racer.progress.distance - 100.0).abs() < 3.0);
    }
}

#[test]
fn turning_onto_the_other_branch_is_charged_and_never_credited() {
    let (track, c) = eight();
    let start = c.s_a - 15.0;
    let mut racer = racer_at(&track, start, 10.0);
    for _ in 0..60 {
        racer.step(0.0, 0.6);
    }
    let before = racer.progress.distance;
    turn_onto(&mut racer, track.heading_at_index(c.index_b));
    let mut gains: Vec<f64> = (0..180).map(|_| racer.step(0.0, 0.3)).collect();
    gains.sort_by(f64::total_cmp);
    assert!(racer.position.s > c.s_b && racer.position.s < c.s_b + 100.0);
    // One big negative step; the rest are ordinary.
    assert!(gains[0] < -track.length / 2.0 && gains[0] > -track.length);
    assert!(gains[1] > -1.0 && gains[gains.len() - 1] < 5.0);
    assert!(racer.progress.distance < before);
    // The net distance still matches the place on the track, whole laps apart.
    let off = racer.progress.distance - (racer.position.s - start);
    let off = modulo(off, track.length);
    assert!(off.min(track.length - off) < 1.0);
}

/// The same if it is another kart that pushes it there.
#[test]
fn a_nudge_onto_the_other_branch_is_charged_too() {
    let (track, c) = eight();
    for (from, to) in [(c.s_a, c.s_b), (c.s_b, c.s_a)] {
        let mut racer = racer_at(&track, from, 0.0);
        let (x, y, _) = track.pose_at(to + track.half_width + 3.0, 0.0);
        racer.displace(x - racer.kart.x, y - racer.kart.y);
        let gained = racer.step(0.0, 0.0);
        assert!(gained < 0.0 && gained > -track.length, "{gained}");
        let off = racer.progress.distance - (racer.position.s - from);
        let off = modulo(off, track.length);
        assert!(off.min(track.length - off) < 1.0);
    }
}

#[test]
fn circling_at_the_crossing_gains_nothing() {
    let (track, c) = eight();
    for steer in [0.3, -0.3, 1.0, -1.0] {
        let mut racer = racer_at(&track, c.s_a, 8.0);
        for _ in 0..60 * 60 {
            racer.step(steer, 0.25);
        }
        assert!(racer.progress.distance < 60.0 && racer.laps() == 0);
    }
}

#[test]
fn looping_one_lobe_gains_nothing() {
    let (track, c) = eight();
    let pilot = Autopilot::new(&track, &Default::default());
    for (start, end, back_to) in [
        (c.s_a + 20.0, c.s_b, c.index_a),
        (c.s_b + 20.0, c.s_a, c.index_b),
    ] {
        let mut racer = racer_at(&track, start, 10.0);
        let step = |racer: &mut Racer| {
            let (steer, throttle) = pilot.act(racer);
            racer.step(steer, throttle)
        };
        let (mut after_turn, mut best, mut last_turn) = (Vec::new(), 0.0_f64, -99.0);
        while racer.time < 300.0 {
            step(&mut racer);
            best = best.max(racer.progress.distance);
            if (racer.position.s - end).abs() < 2.0 && racer.time - last_turn > 10.0 {
                turn_onto(&mut racer, track.heading_at_index(back_to));
                last_turn = racer.time;
                assert!(
                    (0..180).any(|_| step(&mut racer) < -50.0),
                    "the turn was not charged"
                );
                after_turn.push(racer.progress.distance);
            }
        }
        assert!(after_turn.len() >= 6);
        assert!(after_turn.iter().all(|d| (d - after_turn[0]).abs() < 5.0));
        assert!(best < track.length && racer.laps() == 0 && racer.lap_times.is_empty());
    }
}

#[test]
fn whole_laps_count_and_stay_on_the_asphalt() {
    let (track, _) = eight();
    let racer = drive_laps(&track, 2, |racer| assert!(!racer.on_grass()));
    assert!((racer.lap_times[0] / racer.lap_times[1] - 1.0).abs() < 0.05);
    assert!((racer.progress.distance - 2.0 * track.length).abs() < 15.0);
}

#[test]
fn a_start_at_the_crossing_is_on_the_branch_asked_for() {
    let (track, c) = eight();
    for s in [c.s_a, c.s_b, c.s_a - 20.0, c.s_b - 20.0] {
        let racer = Racer::new(
            track.clone(),
            Start {
                s,
                ..Start::default()
            },
        );
        assert!((racer.position.s - s).abs() < 1.0 && !racer.on_grass());
    }
}
