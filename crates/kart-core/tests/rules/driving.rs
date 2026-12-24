//! More of what the kart, the racer and the drift button promise.

use kart_core::drift::{DriftState, step_drift};
use kart_core::kart::{DT, KartParams, KartState, step_kart};
use kart_core::race::{Racer, Start, WORLD_MARGIN};

use crate::{harbor, racer_at, track_file};

fn moving(speed: f64) -> KartState {
    KartState {
        vx: speed,
        ..KartState::default()
    }
}

fn drive(kart: &mut KartState, steer: f64, throttle: f64, seconds: f64) {
    for _ in 0..(seconds / DT).round() as usize {
        step_kart(kart, steer, throttle, false, &KartParams::default(), DT);
    }
}

#[test]
fn a_light_pedal_is_slower_and_still_moves_the_kart_from_rest() {
    let (mut light, mut half, mut full) = (moving(0.0), moving(0.0), moving(0.0));
    drive(&mut light, 0.0, 0.2, 10.0);
    drive(&mut half, 0.0, 0.6, 10.0);
    drive(&mut full, 0.0, 1.0, 10.0);
    assert!(light.forward_speed() > 1.0);
    assert!(light.forward_speed() < half.forward_speed());
    assert!(half.forward_speed() < full.forward_speed());
}

#[test]
fn the_pedal_brakes_first_when_rolling_backwards() {
    let mut kart = moving(-4.0);
    drive(&mut kart, 0.0, 1.0, DT);
    assert!(kart.forward_speed() > -4.0 && kart.forward_speed() < 0.0);
    drive(&mut kart, 0.0, 1.0, 0.25);
    assert!(kart.forward_speed() > 0.0);
}

#[test]
fn the_wheel_turns_at_a_limited_rate_and_commands_are_clamped() {
    let params = KartParams::default();
    let mut kart = moving(10.0);
    drive(&mut kart, 1.0, 0.0, DT);
    assert!((kart.steer - params.steer_rate * DT).abs() < 1e-12);
    drive(&mut kart, 1.0, 0.0, 1.0);
    assert_eq!(kart.steer, 1.0);
    drive(&mut kart, 0.0, 0.0, DT);
    assert!((kart.steer - (1.0 - params.steer_return_rate * DT)).abs() < 1e-12);
    let (mut a, mut b) = (moving(10.0), moving(10.0));
    drive(&mut a, 5.0, 3.0, 1.0);
    drive(&mut b, 1.0, 1.0, 1.0);
    assert_eq!((a.x, a.y, a.heading), (b.x, b.y, b.heading));
}

#[test]
fn a_fast_corner_slides_a_little_and_recovers() {
    let mut kart = moving(22.0);
    drive(&mut kart, 1.0, 1.0, 1.0);
    let slide = kart.lateral_speed().abs();
    assert!(slide > 0.2 && slide < 3.0, "{slide}");
    drive(&mut kart, 0.0, 1.0, 1.0);
    assert!(kart.lateral_speed().abs() < 0.05);
}

#[test]
fn a_sweep_keeps_its_side_and_the_push_dies_on_the_grass_and_fades_out() {
    let params = KartParams::default();
    let step = |kart: &mut KartState, drift: &mut DriftState, steer, grass| {
        step_drift(kart, steer, 1.0, grass, &KartParams::default(), DT, drift);
    };
    let swept = || {
        let mut drift = DriftState {
            hold: true,
            ..DriftState::default()
        };
        let mut kart = moving(22.0);
        for _ in 0..90 {
            step(&mut kart, &mut drift, 1.0, false);
        }
        // Steering the other way widens the sweep but does not change its side.
        step(&mut kart, &mut drift, -1.0, false);
        assert!(drift.active && drift.direction == 1.0);
        drift.hold = false;
        step(&mut kart, &mut drift, 0.0, false);
        assert!(drift.pushing());
        (kart, drift)
    };
    let (mut kart, mut drift) = swept();
    step(&mut kart, &mut drift, 0.0, true);
    assert!(!drift.pushing());
    let (mut kart, mut drift) = swept();
    for _ in 0..600 {
        step(&mut kart, &mut drift, 0.0, false);
    }
    assert!(!drift.pushing());
    assert!(kart.forward_speed() <= params.cruise_speed() + 0.1);
}

#[test]
fn a_racer_starts_on_the_line_and_can_be_put_anywhere() {
    let track = harbor();
    let racer = Racer::new(track.clone(), Start::default());
    assert!(racer.position.s.min(track.length - racer.position.s) < 1e-6);
    assert!(racer.position.lateral.abs() < 1e-6);
    assert_eq!((racer.laps(), racer.time, racer.speed()), (0, 0.0, 0.0));
    let start = Start {
        s: 200.0,
        lateral: -2.0,
        heading_offset: 0.0,
        speed: 7.0,
    };
    let racer = Racer::new(track, start);
    assert!((racer.position.s - 200.0).abs() < 0.5);
    assert!((racer.position.lateral + 2.0).abs() < 0.05);
    assert!((racer.speed() - 7.0).abs() < 1e-9);
}

#[test]
fn in_slow_motion_a_kart_drives_the_same_line_in_more_time() {
    let start = Start {
        speed: 20.0,
        ..Start::default()
    };
    let drive = |pace: f64, steps: usize| {
        let mut racer = Racer::new(harbor(), start);
        racer.pace = pace;
        let mut drift = DriftState {
            hold: true,
            ..DriftState::default()
        };
        for _ in 0..steps {
            racer.step_drifting(0.4, 1.0, &mut drift);
        }
        assert!(drift.active);
        (racer.kart, racer.time)
    };
    let (usual, time) = drive(1.0, 60);
    let (slow, longer) = drive(0.5, 120);
    assert!((longer - 2.0 * time).abs() < 1e-9);
    let apart = (usual.x - slow.x).hypot(usual.y - slow.y);
    assert!(apart < 0.5, "{apart} m apart");
    assert!((usual.heading - slow.heading).abs() < 0.05);
}

#[test]
fn an_unseen_wall_keeps_the_kart_near_the_track_and_laps_have_their_times() {
    let track = harbor();
    let mut racer = racer_at(&track, 0.0, 0.0);
    let [_, ymin, xmax, _] = track.bounds;
    (racer.kart.x, racer.kart.y) = (xmax + 110.0, ymin - 110.0);
    racer.step(0.0, 0.0);
    assert!(racer.kart.x <= xmax + WORLD_MARGIN && racer.kart.y >= ymin - WORLD_MARGIN);
    let racer = crate::drive_laps(&track, 2, |_| {});
    assert_eq!(racer.lap_times.len(), 2);
    assert!(racer.lap_times.iter().sum::<f64>() <= racer.time + 1e-9);
    assert_eq!(
        racer.best_lap(),
        racer.lap_times.iter().copied().reduce(f64::min)
    );
}

#[test]
fn the_ground_is_flat_without_a_bridge_and_a_wall_keeps_the_speed_along_it() {
    let flat = track_file("ocho.json");
    assert!(harbor().levels.is_none() && flat.levels.is_none());
    assert!((0..100).all(|k| flat.height_at(f64::from(k) * 10.0) == 0.0));
    let bridge = track_file("ocho_puente.json");
    let under = bridge.levels.as_ref().unwrap().s_under;
    // A shallow angle into the wall of the tunnel.
    let start = Start {
        s: under - 8.0,
        heading_offset: 0.35,
        speed: 20.0,
        ..Start::default()
    };
    let mut racer = Racer::new(bridge, start);
    let hit = (0..60).any(|_| {
        racer.step(0.0, 1.0);
        racer.wall_hit
    });
    assert!(hit && racer.speed() > 14.0, "{}", racer.speed());
}
