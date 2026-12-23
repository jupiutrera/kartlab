//! The kart, with and without the drift button.

use kart_core::drift::{DriftState, step_drift};
use kart_core::kart::{DT, KartParams, KartState, step_kart};
use kart_core::rng::Rng;

const ASPHALT: bool = false;
const GRASS: bool = true;

fn moving(speed: f64) -> KartState {
    KartState {
        vx: speed,
        ..KartState::default()
    }
}

/// Hold the same command for some seconds and return the speed after each step.
fn drive(kart: &mut KartState, steer: f64, throttle: f64, seconds: f64, grass: bool) -> Vec<f64> {
    let params = KartParams::default();
    (0..(seconds / DT).round() as usize)
        .map(|_| {
            step_kart(kart, steer, throttle, grass, &params, DT);
            kart.forward_speed()
        })
        .collect()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
}

#[test]
fn full_throttle_reaches_the_cruise_speed_and_never_the_limit() {
    let params = KartParams::default();
    let speeds = drive(&mut moving(0.0), 0.0, 1.0, 10.0, ASPHALT);
    let last = speeds[speeds.len() - 1];
    assert!(largest(&speeds) <= params.max_speed);
    assert!((last / params.cruise_speed() - 1.0).abs() < 0.01);
}

#[test]
fn coasting_stops_without_reversing_and_braking_reverses_slowly() {
    let params = KartParams::default();
    let coasting = drive(&mut moving(20.0), 0.0, 0.0, 25.0, ASPHALT);
    assert!(coasting.iter().all(|&speed| speed >= 0.0));
    assert_eq!(coasting[coasting.len() - 1], 0.0);
    let stopping = drive(&mut moving(24.0), 0.0, -1.0, 1.5, ASPHALT);
    assert!(stopping[stopping.len() - 1] <= 0.0);
    let reverse = drive(&mut moving(0.0), 0.0, -1.0, 10.0, ASPHALT);
    let slowest = reverse.iter().fold(0.0, |a: f64, &b| a.min(b));
    assert!(slowest >= -params.max_reverse_speed && slowest < -0.8 * params.max_reverse_speed);
}

#[test]
fn grass_slows_the_kart_down_hard() {
    let speeds = drive(&mut moving(24.0), 0.0, 1.0, 1.2, GRASS);
    assert!(speeds[speeds.len() - 1] <= KartParams::default().grass_max_speed);
}

#[test]
fn a_still_kart_cannot_turn_and_a_fast_one_turns_wider() {
    let mut still = KartState {
        steer: 1.0,
        ..KartState::at(0.0, 0.0, 0.3)
    };
    drive(&mut still, 1.0, 0.0, 1.0, ASPHALT);
    assert!((still.heading - 0.3).abs() < 1e-9);
    let curvature = [5.0, 10.0, 20.0].map(|speed| {
        let mut kart = KartState {
            steer: 1.0,
            ..moving(speed)
        };
        drive(&mut kart, 1.0, 0.0, DT, ASPHALT);
        kart.heading / (kart.forward_speed() * DT)
    });
    assert!(curvature[0] > curvature[1] && curvature[1] > curvature[2]);
}

#[test]
fn random_commands_keep_the_state_finite_and_bounded() {
    let params = KartParams::default();
    let mut rng = Rng::new(0);
    let mut kart = KartState::default();
    for _ in 0..100_000 {
        let (steer, throttle) = (rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0));
        step_kart(
            &mut kart,
            steer,
            throttle,
            rng.integers(2) == 1,
            &params,
            DT,
        );
        assert!(kart.heading.abs() <= std::f64::consts::PI && kart.steer.abs() <= 1.0);
        let speed = kart.forward_speed();
        assert!((-params.max_reverse_speed..=params.max_speed).contains(&speed));
    }
    assert!(
        [kart.x, kart.y, kart.vx, kart.vy]
            .iter()
            .all(|v| v.is_finite())
    );
}

// -- the drift button ------------------------------------------------------------------------

/// Hold the button in a left turn for `seconds`.
fn sweep(seconds: f64) -> (DriftState, KartState) {
    let mut drift = DriftState {
        hold: true,
        ..DriftState::default()
    };
    let mut kart = moving(22.0);
    for _ in 0..(seconds / DT).round() as usize {
        step(&mut kart, &mut drift, 1.0, ASPHALT);
    }
    (drift, kart)
}

fn step(kart: &mut KartState, drift: &mut DriftState, steer: f64, grass: bool) {
    step_drift(kart, steer, 1.0, grass, &KartParams::default(), DT, drift);
}

#[test]
fn a_sweep_needs_speed_steering_and_asphalt() {
    for (speed, steer, grass) in [
        (9.0, 1.0, ASPHALT),
        (20.0, 0.35, ASPHALT),
        (20.0, 0.0, ASPHALT),
        (20.0, 1.0, GRASS),
    ] {
        let mut drift = DriftState {
            hold: true,
            ..DriftState::default()
        };
        step(&mut moving(speed), &mut drift, steer, grass);
        assert!(!drift.active, "{speed} m/s, steer {steer}, grass {grass}");
    }
    let (drift, _) = sweep(0.5);
    assert!(drift.active && drift.direction == 1.0);
    assert!((drift.time - 0.5).abs() < 1e-9);
}

#[test]
fn a_sweep_lost_on_the_grass_gives_no_push_and_waits_for_a_new_press() {
    let (mut drift, mut kart) = sweep(1.5);
    step(&mut kart, &mut drift, 1.0, GRASS);
    assert!(!drift.active && !drift.pushing());
    for _ in 0..40 {
        step(&mut kart, &mut drift, 1.0, ASPHALT);
        assert!(!drift.active);
    }
    drift.hold = false;
    step(&mut kart, &mut drift, 1.0, ASPHALT);
    drift.hold = true;
    step(&mut kart, &mut drift, 1.0, ASPHALT);
    assert!(drift.active);
}

#[test]
fn longer_sweeps_push_more_up_to_a_limit() {
    let params = KartParams::default();
    let peaks = [0.6, 1.0, 1.5, 2.0, 2.4, 3.5].map(|seconds| {
        let (mut drift, mut kart) = sweep(seconds);
        drift.hold = false;
        let mut speeds = Vec::new();
        for _ in 0..120 {
            step(&mut kart, &mut drift, 0.0, ASPHALT);
            speeds.push(kart.forward_speed());
        }
        largest(&speeds)
    });
    assert!(
        peaks[..5].windows(2).all(|pair| pair[0] < pair[1]),
        "{peaks:?}"
    );
    assert!((peaks[5] - peaks[4]).abs() < 0.5);
    assert!(peaks[5] <= params.max_speed + DriftState::default().params.boost_speed + 1.0);
    // A touch of the button gives no push at all.
    let (mut drift, mut kart) = sweep(0.15);
    drift.hold = false;
    step(&mut kart, &mut drift, 0.0, ASPHALT);
    assert!(!drift.pushing());
}

#[test]
fn without_sweep_or_push_the_physics_is_the_plain_one() {
    let (mut drift, mut kart) = sweep(1.0);
    drift.hold = false;
    step(&mut kart, &mut drift, 0.0, ASPHALT);
    assert!(drift.pushing());
    while drift.pushing() {
        step(&mut kart, &mut drift, 0.0, ASPHALT);
    }
    let mut plain = kart;
    let mut rng = Rng::new(3);
    for _ in 0..600 {
        let (steer, grass) = (rng.uniform(-1.0, 1.0), rng.integers(8) == 0);
        step(&mut kart, &mut drift, steer, grass);
        step_kart(&mut plain, steer, 1.0, grass, &KartParams::default(), DT);
        assert_eq!(kart, plain);
    }
}

#[test]
fn a_reset_with_the_button_down_waits_for_its_release() {
    let mut drift = DriftState {
        hold: true,
        ..DriftState::default()
    };
    drift.reset();
    let mut kart = moving(22.0);
    for _ in 0..30 {
        step(&mut kart, &mut drift, 1.0, ASPHALT);
        assert!(!drift.active);
    }
}
