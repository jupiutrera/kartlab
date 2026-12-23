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
