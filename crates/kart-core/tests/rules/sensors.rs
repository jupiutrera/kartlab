//! The distance rays see the edges of the road where they are.

use std::f64::consts::{FRAC_PI_6, PI};

use kart_core::rng::Rng;
use kart_core::sensors::RaySensor;
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::train_track;

/// A long thin loop, 10 m wide: two straights at y = -40 and 40 joined by half circles.
fn straight_loop() -> Track {
    let (half, radius) = (100.0_f64, 40.0);
    let turn = (PI * radius) as usize;
    let mut points: Vec<[f64; 2]> = (0..200).map(|k| [f64::from(k) - half, -radius]).collect();
    let bend = |x: f64, from: f64, points: &mut Vec<[f64; 2]>| {
        points.extend((0..turn).map(|k| {
            let a = from + k as f64 / radius;
            [x + radius * a.cos(), radius * a.sin()]
        }));
    };
    bend(half, -PI / 2.0, &mut points);
    points.extend((0..200).map(|k| [half - f64::from(k), radius]));
    bend(-half, PI / 2.0, &mut points);
    Track::new(points, 10.0, "loop", 8.0)
}

fn cast(sensor: &RaySensor, track: &Track, x: f64, y: f64, heading: f64) -> Vec<f64> {
    let mut out = vec![0.0; sensor.angles.len()];
    sensor.cast(x, y, heading, track.locate(x, y).index, &mut out);
    out
}

#[test]
fn a_ray_measures_the_distance_to_the_edge_it_points_at() {
    let track = straight_loop();
    // 2 m left of the middle of the bottom straight, driving towards +x.
    let sides = RaySensor::new(&track, 3, PI, 60.0);
    let seen = cast(&sides, &track, 0.0, -38.0, 0.0);
    assert!(
        (seen[0] - 7.0).abs() < 1e-6 && (seen[2] - 3.0).abs() < 1e-6,
        "{seen:?}"
    );
    assert_eq!(seen[1], 60.0);
    let ahead = RaySensor::new(&track, 1, 0.0, 60.0);
    let seen = cast(&ahead, &track, 0.0, -40.0, FRAC_PI_6);
    assert!((seen[0] - 5.0 / FRAC_PI_6.sin()).abs() < 1e-6, "{seen:?}");
    // In the middle of the road the fan is the same on both sides.
    let fan = RaySensor::new(&track, 11, PI, 25.0);
    let seen = cast(&fan, &track, -20.0, -40.0, 0.0);
    assert!(seen.iter().all(|&d| d > 0.0 && d <= 25.0));
    for (a, b) in seen.iter().zip(seen.iter().rev()) {
        assert!((a - b).abs() < 1e-9);
    }
}

/// Every full resolution edge segment, one ray at a time.
fn brute_force(track: &Track, x: f64, y: f64, angle: f64, range: f64) -> f64 {
    let (dy, dx) = angle.sin_cos();
    let mut nearest = range;
    for edge in [&track.left_edge, &track.right_edge] {
        for (i, a) in edge.iter().enumerate() {
            let b = edge[(i + 1) % edge.len()];
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let (wx, wy) = (a[0] - x, a[1] - y);
            let denominator = dx * ey - dy * ex;
            if denominator.abs() <= 1e-12 {
                continue;
            }
            let t = (wx * ey - wy * ex) / denominator;
            let u = (wx * dy - wy * dx) / denominator;
            if t > 0.0 && (0.0..=1.0).contains(&u) {
                nearest = nearest.min(t);
            }
        }
    }
    nearest
}

#[test]
fn the_rays_agree_with_a_check_of_every_edge_from_anywhere_on_the_road() {
    let track = train_track(4, &TrackParams::default()).unwrap();
    let sensor = RaySensor::new(&track, 9, 200.0_f64.to_radians(), 60.0);
    let mut rng = Rng::new(0);
    for _ in 0..25 {
        let s = rng.uniform(0.0, track.length);
        let lateral = 0.9 * rng.uniform(-track.half_width, track.half_width);
        let (x, y, heading) = track.pose_at(s, lateral);
        let heading = heading + rng.uniform(-0.6, 0.6);
        let seen = cast(&sensor, &track, x, y, heading);
        for (got, angle) in seen.iter().zip(&sensor.angles) {
            let want = brute_force(&track, x, y, heading + angle, 60.0);
            // 2 m chords sit under 4 cm off the edge; grazing rays stretch that.
            assert!(
                (got - want).abs() <= 0.05 + 0.005 * want,
                "{got} and {want}"
            );
        }
    }
}
