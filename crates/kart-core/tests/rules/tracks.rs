//! Generated tracks and the ways of naming one.

use kart_core::rng::Rng;
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{EVAL_TRACKS, eval_track, resolve_track, train_track};

use crate::{drive_laps, harbor};

fn check_limits(track: &Track) {
    let limits = TrackParams::default();
    assert!(
        (track.length / limits.length - 1.0).abs() < 1e-6,
        "{}",
        track.name
    );
    let tightest = track.curvature.iter().fold(0.0, |a: f64, k| a.max(k.abs()));
    assert!(tightest * limits.min_radius <= 1.0 + 1e-9, "{}", track.name);
    let step = track.length / track.len() as f64;
    let near = |i: usize, j: usize| {
        let gap = i.abs_diff(j).min(track.len() - i.abs_diff(j)) as f64 * step;
        gap <= std::f64::consts::FRAC_PI_2 * (track.width + track.clearance)
    };
    for i in (0..track.len()).step_by(4) {
        for j in (0..track.len()).step_by(4).filter(|&j| !near(i, j)) {
            let (p, q) = (track.points[i], track.points[j]);
            let apart = (p[0] - q[0]).hypot(p[1] - q[1]);
            // Only one sample in two is checked when a track is made: allow for the spacing.
            assert!(
                apart >= track.width + track.clearance - 1.5,
                "{}",
                track.name
            );
        }
    }
}

#[test]
fn generated_tracks_respect_the_limits_and_repeat_with_the_seed() {
    let params = TrackParams::default();
    for seed in 0..40 {
        let track = train_track(seed, &params).unwrap();
        check_limits(&track);
        assert_eq!(track.points, train_track(seed, &params).unwrap().points);
        assert!(track.crossings.is_empty() && track.levels.is_none());
    }
}

#[test]
fn every_evaluation_track_can_be_driven_without_leaving_the_asphalt() {
    for index in 0..EVAL_TRACKS {
        let track = eval_track(index).unwrap();
        check_limits(&track);
        assert_eq!(track.name, format!("Evaluación {}", index + 1));
        drive_laps(&track, 1, |racer| assert!(!racer.on_grass()));
    }
    assert!(eval_track(EVAL_TRACKS).is_err());
}

#[test]
fn a_point_of_the_road_is_found_where_it_is() {
    let track = harbor();
    let mut rng = Rng::new(4);
    for _ in 0..500 {
        let s = rng.uniform(0.0, track.length);
        let lateral = rng.uniform(-track.half_width, track.half_width);
        let (x, y, _) = track.pose_at(s, lateral);
        let found = track.locate(x, y);
        let off = (found.s - s).abs();
        assert!(off.min(track.length - off) < 1.0 && (found.lateral - lateral).abs() < 0.1);
    }
}

#[test]
fn tracks_can_be_named_in_every_way() {
    let name = |choice: &str| resolve_track(choice).map(|track| track.name.clone());
    assert_eq!(name("harbor").unwrap(), "Puerto");
    assert_eq!(name("eval:20").unwrap(), "Evaluación 20");
    assert_eq!(resolve_track("12").unwrap().seed, Some(12));
    for wrong in [
        "", "nada", "eval:0", "eval:21", "eval:x", "-3", "1000000", "1.5",
    ] {
        assert!(
            name(wrong).unwrap_err().contains("harbor, canyon, plateau"),
            "{wrong}"
        );
    }
    assert!(
        name("no/existe.json")
            .unwrap_err()
            .contains("no existe el fichero")
    );
}

/// Whether any two segments, not next to each other, of a closed line cross.
fn crosses_itself(points: &[[f64; 2]]) -> bool {
    let points: Vec<[f64; 2]> = points.iter().step_by(3).copied().collect();
    let n = points.len();
    let side = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    (0..n).any(|i| {
        (i + 2..n - usize::from(i == 0)).any(|j| {
            let (a, b, c, d) = (
                points[i],
                points[(i + 1) % n],
                points[j],
                points[(j + 1) % n],
            );
            side(a, b, c) * side(a, b, d) < -1e-9 && side(c, d, a) * side(c, d, b) < -1e-9
        })
    })
}

#[test]
fn generated_tracks_never_cross_and_go_both_ways_round() {
    let tracks: Vec<_> = (0..12)
        .map(|seed| train_track(seed, &TrackParams::default()).unwrap())
        .collect();
    assert_ne!(tracks[1].points, tracks[2].points);
    let turning: Vec<f64> = tracks
        .iter()
        .map(|track| {
            for line in [&track.points, &track.left_edge, &track.right_edge] {
                assert!(!crosses_itself(line), "{}", track.name);
            }
            let step = track.length / track.len() as f64;
            track.curvature.iter().sum::<f64>() * step
        })
        .collect();
    let round = std::f64::consts::TAU;
    assert!(
        turning.iter().all(|t| (t.abs() - round).abs() < 0.1),
        "{turning:?}"
    );
    assert!(turning.iter().any(|&t| t > 0.0) && turning.iter().any(|&t| t < 0.0));
}

#[test]
fn the_settings_of_the_generator_are_followed_or_refused() {
    let turning = |curviness| -> f64 {
        let params = TrackParams {
            curviness,
            ..TrackParams::default()
        };
        (0..6)
            .map(|seed| {
                let track = train_track(seed, &params).unwrap();
                track.curvature.iter().map(|k| k.abs()).sum::<f64>()
            })
            .sum()
    };
    assert!(turning(1.0) > 1.3 * turning(0.0));
    let wide = TrackParams {
        width: 16.0,
        length: 1200.0,
        min_radius: 20.0,
        ..TrackParams::default()
    };
    let track = train_track(3, &wide).unwrap();
    assert_eq!(track.width, 16.0);
    assert!((track.length - 1200.0).abs() < 1e-3);
    for wrong in [(1.5, 14.0), (-0.1, 14.0), (0.5, 5.0)] {
        let params = TrackParams {
            curviness: wrong.0,
            min_radius: wrong.1,
            ..TrackParams::default()
        };
        assert!(params.validate().is_err(), "{wrong:?}");
    }
}

#[test]
fn a_kart_followed_round_the_track_is_placed_continuously() {
    let track = train_track(0, &TrackParams::default()).unwrap();
    let (x, y, _) = track.pose_at(0.0, 1.0);
    let mut found = track.locate(x, y);
    let mut travelled = 0.0;
    for k in 1..(2.0 * track.length / 0.4) as usize {
        let (x, y, _) = track.pose_at(k as f64 * 0.4, 1.0);
        let next = track.locate_from(x, y, found.index);
        let step = (next.s - found.s).rem_euclid(track.length);
        assert!((step - 0.4).abs() < 0.05, "{step}");
        travelled += step;
        found = next;
    }
    assert!((travelled / (2.0 * track.length) - 1.0).abs() < 0.01);
    assert_eq!(
        track.pose_at(track.length + 5.0, 0.0).0.round(),
        track.pose_at(5.0, 0.0).0.round()
    );
    let ((x0, y0, heading), (x1, y1, _)) = (track.pose_at(100.2, 0.0), track.pose_at(100.21, 0.0));
    assert!(((y1 - y0).atan2(x1 - x0) - heading).abs() < 1e-6);
}
