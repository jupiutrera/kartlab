//! A policy at the wheel.

use std::sync::Arc;

use kart_core::contact::{Body, PairState, resolve};
use kart_core::env::EnvConfig;
use kart_core::kart::{DT, KartParams};
use kart_core::race::{Racer, Start};
use kart_core::rng::Rng;
use kart_core::track::Track;
use kart_train::evaluate::{eval_tracks, evaluate};
use kart_train::policy::{Policy, SavedPolicy};
use kartlab::play::drivers::{Event, PolicyDriver, Version, format_steps};
use kartlab::play::standings::grid_slot;

use super::{fixed, golden, harbor};

fn driver(version: Version) -> PolicyDriver {
    PolicyDriver::new(version, harbor(), &EnvConfig::default()).unwrap()
}

fn still() -> PolicyDriver {
    driver(fixed(0.0, 0.0))
}

#[test]
fn it_drives_exactly_like_the_evaluator() {
    let version = Version::load(&golden("policy.json")).unwrap();
    // The evaluator stops at the first exit: two laps the policy does complete on the road.
    let tracks = eval_tracks(&["harbor".into()]).unwrap();
    let config = EnvConfig::default();
    let result = evaluate(&version.policy.policy, &tracks, &config, 2).unwrap();
    let result = &result.tracks[0];
    let mut driver = driver(version);
    while driver.racer().time < result.seconds - DT / 2.0 {
        driver.step();
    }
    let racer = driver.racer();
    assert_eq!(racer.lap_times, result.lap_times);
    assert_eq!(racer.laps(), result.laps);
    let driven = racer.progress.distance / (2.0 * racer.track.length);
    assert_eq!(driven.clamp(0.0, 1.0), result.progress);
}

#[test]
fn a_model_for_another_environment_is_refused() {
    let mut saved = super::fixed_policy(0.0, 0.0);
    saved.policy = Policy::new(9, 2, &[], 0.0, &mut Rng::new(0));
    let refused = PolicyDriver::new(Version::new(saved), harbor(), &EnvConfig::default());
    assert!(refused.err().unwrap().contains("observaciones"));
}

#[test]
fn steps_are_shortened() {
    for (steps, text) in [(0, "0"), (512, "512"), (20_000, "20k"), (1_200_000, "1,2M")] {
        assert_eq!(format_steps(steps), text);
    }
    assert!(fixed(0.0, 0.0).label().ends_with("pasos"));
}

#[test]
fn a_stuck_kart_restarts_at_the_line_or_where_it_is() {
    let mut driver = still();
    let events: Vec<_> = (0..210).filter_map(|_| driver.step()).collect();
    assert_eq!(events, [Event::Restart]);
    assert!(driver.racer().position.s.abs() < 1e-6);

    let mut driver = still();
    driver.restart_in_place = true;
    let (s, lateral) = grid_slot(0);
    driver.place(s, lateral);
    let before = driver.racer().position.s;
    assert!((0..240).any(|_| driver.step() == Some(Event::Restart)));
    assert!(
        (driver.racer().position.s - before).abs() < 3.0,
        "not sent to the line"
    );
    assert!(driver.race_distance() < 0.0);
}

#[test]
fn a_kart_is_placed_on_a_grid_slot_without_counting_a_restart() {
    let mut driver = still();
    driver.place(-11.0, 2.4);
    let position = driver.racer().position;
    assert!((position.s - (driver.racer().track.length - 11.0)).abs() < 0.5);
    assert!((position.lateral - 2.4).abs() < 0.1);
    assert_eq!(driver.restarts, 0);
}

#[test]
fn restarting_in_place_keeps_the_race_distance_and_recentres_the_kart() {
    let mut driver = still();
    let (s, lateral) = grid_slot(1);
    driver.place(s, lateral);
    assert!(
        (driver.race_distance() - s).abs() < 1e-9,
        "behind the line: negative"
    );
    let racer = &mut driver.env.racer;
    let length = racer.track.length;
    racer.progress.distance = length * 1.5;
    let edge = racer.track.half_width * 0.9;
    let (x, y, _) = racer.track.pose_at(length * 0.5, edge);
    racer.displace(x - racer.kart.x, y - racer.kart.y);
    (racer.kart.vx, racer.kart.vy) = (8.0, -3.0);
    let (laps, time, before) = (racer.laps(), racer.time, driver.race_distance());
    driver.restart_here();
    let racer = driver.racer();
    assert!((driver.race_distance() - before).abs() < 1.0);
    assert_eq!((racer.kart.vx, racer.kart.vy), (0.0, 0.0));
    assert!(racer.position.lateral.abs() < 0.2);
    assert_eq!((racer.laps(), racer.time), (laps, time));
    assert!(driver.no_contact_until > racer.time);
}

#[test]
fn contact_pauses_the_stuck_timer_but_not_for_ever() {
    let mut driver = still();
    driver.restart_in_place = true;
    let (s, lateral) = grid_slot(0);
    driver.place(s, lateral);
    let mut restarted = |steps| {
        (0..steps).any(|_| {
            driver.touch();
            driver.step() == Some(Event::Restart)
        })
    };
    assert!(!restarted(300), "being pushed around is not being stuck");
    assert!(restarted(240), "frozen at most 3 s, then the usual 3 s");
}

#[test]
fn contact_holds_no_timer_on_the_grass() {
    let mut driver = still();
    driver.restart_in_place = true;
    let (s, lateral) = grid_slot(0);
    driver.place(s, lateral);
    let racer = &mut driver.env.racer;
    let out = racer.track.half_width + 4.0;
    let (x, y, _) = racer.track.pose_at(racer.position.s, out);
    racer.displace(x - racer.kart.x, y - racer.kart.y);
    assert!(driver.racer().on_grass());
    let back = (0..270).any(|_| {
        driver.touch();
        driver.step() == Some(Event::Restart)
    });
    assert!(back && !driver.racer().on_grass());
}

#[test]
fn the_speed_limiter_holds_the_cap_with_the_pedal_down() {
    let mut driver = driver(fixed(0.0, 1.0));
    let cap = 0.5 * KartParams::default().cruise_speed();
    driver.speed_cap = Some(cap);
    for _ in 0..480 {
        driver.step();
        if driver.racer().position.lateral.abs() > driver.racer().track.half_width {
            break;
        }
    }
    let speed = driver.racer().speed();
    assert!(
        speed <= cap + 0.5 && speed > cap - 3.0,
        "{speed} with a cap of {cap}"
    );
}

/// A driver trained with the drift button that turns to the left with it always down, on an
/// asphalt esplanade so that it never leaves the road.
fn drifter(button: f32) -> PolicyDriver {
    let mut policy = Policy::new(22, 3, &[], 0.0, &mut Rng::new(0));
    policy.actor.params.fill(0.0);
    let end = policy.actor.params.len();
    policy.actor.params[end - 3..].copy_from_slice(&[0.6, 1.0, button]);
    let version = Version::new(SavedPolicy {
        steps: 0,
        policy,
        reward_scale: None,
    });
    let circle = (0..360)
        .map(|i| f64::from(i).to_radians())
        .map(|angle| [60.0 * angle.cos(), 60.0 * angle.sin()])
        .collect();
    let track = Arc::new(Track::new(circle, 100.0, "esplanade", 8.0));
    let config = EnvConfig {
        drift: true,
        ..EnvConfig::default()
    };
    let mut driver = PolicyDriver::new(version, track, &config).unwrap();
    // Fast enough to drift from the start.
    driver.env.racer.kart.vy = 20.0;
    driver
}

#[test]
fn a_driver_with_the_button_drifts_and_it_shows() {
    let mut driver = drifter(1.0);
    for _ in 0..90 {
        driver.step();
    }
    let drift = driver.drift().copied().unwrap();
    assert!(drift.active && drift.charge() > 0.3, "{drift:?}");
    assert_eq!(driver.visual().drift, Some(drift));
    assert_eq!(driver.brain().drift, Some(&drift));
    assert_eq!(driver.last_obs.len(), 22);
    // Back on the road the button is up and nothing is left of the drift.
    driver.restart_here();
    let drift = driver.drift().unwrap();
    assert!(!drift.hold && !drift.active && !drift.pushing());
    // Without the button there is no drift to show.
    assert!(still().drift().is_none() && still().visual().drift.is_none());
}

#[test]
fn a_driver_that_practised_elsewhere_drives_on_the_track_it_is_given() {
    let version = Version::load(&golden("policy.json")).unwrap();
    let config = EnvConfig {
        practice: 1.0,
        ..EnvConfig::default()
    };
    let track = harbor();
    let driver = PolicyDriver::new(version, track.clone(), &config).unwrap();
    assert!(Arc::ptr_eq(&driver.racer().track, &track));
}

/// The easy levels of the races: the same decisions at the same places, only later.
#[test]
fn in_slow_motion_a_driver_decides_at_the_same_places() {
    let drive = |pace: f64, steps: usize| {
        let mut driver = drifter(1.0);
        driver.env.racer.pace = pace;
        driver.set_tracking(true);
        for _ in 0..steps {
            driver.step();
        }
        assert!(driver.env.drift.active);
        (driver.racer().progress.distance, driver.values.len())
    };
    let (usual, decisions) = drive(1.0, 120);
    let (slow, as_many) = drive(0.8, 150);
    assert_eq!(decisions, 30);
    assert_eq!(as_many, decisions);
    assert!((usual - slow).abs() < 0.5, "{usual} m and {slow} m");
}

#[test]
fn the_value_is_only_computed_while_tracking_and_keeps_ten_seconds() {
    let mut driver = still();
    driver.step();
    assert!(driver.values.is_empty() && driver.last_obs.len() == 18);
    driver.set_tracking(true);
    for _ in 0..60 * 12 {
        driver.step();
    }
    assert!(driver.values.len() <= 150 && !driver.values.is_empty());
    driver.set_tracking(false);
    assert!(driver.values.is_empty());
}

/// Two hundred hits by a second kart, from each side and from behind: the policy stays on
/// the road and finishes its laps.
#[test]
fn bumps_do_not_throw_a_driver_off() {
    let version = Version::load(&golden("policy.json")).unwrap();
    let mut ai = driver(version);
    ai.restart_in_place = true;
    ai.speed_cap = Some(14.0);
    let track = ai.racer().track.clone();
    let mut human = Racer::new(track.clone(), Start::default());
    let mut state = PairState::default();
    let (mut bumps, mut touches, mut step) = (0, 0, 0);
    let (mut off, mut worst) = (0.0_f64, 0.0_f64);
    while (ai.race_distance() < track.length || bumps < 200) && step < 60 * 600 {
        let phase = step % 50;
        let kart = ai.racer().kart;
        if phase == 0 {
            let (s, c) = kart.heading.sin_cos();
            let (dx, dy, vx, vy) = match (step / 50) % 3 {
                2 => (-2.2 * c, -2.2 * s, 7.0 * c, 7.0 * s),
                kind => {
                    let side = if kind == 0 { 1.0 } else { -1.0 };
                    (
                        -side * s * 1.15,
                        side * c * 1.15,
                        side * s * 5.0,
                        -side * c * 5.0,
                    )
                }
            };
            human.displace(kart.x + dx - human.kart.x, kart.y + dy - human.kart.y);
            human.kart.heading = kart.heading;
            (human.kart.vx, human.kart.vy) = (kart.vx + vx, kart.vy + vy);
            bumps += 1;
        }
        if phase < 20 {
            human.step(0.0, 0.0);
            let body = |kart| Body {
                kart,
                level_z: 0.0,
                grace_until: 0.0,
            };
            let racer = &mut ai.env.racer;
            let contact = resolve(&body(human.kart), &body(racer.kart), &mut state, 100.0, DT);
            if let Some(contact) = contact {
                touches += 1;
                human.displace(contact.push_human[0], contact.push_human[1]);
                racer.displace(contact.push_ai[0], contact.push_ai[1]);
                human.kart.vx += contact.dv_human[0];
                human.kart.vy += contact.dv_human[1];
                racer.kart.vx += contact.dv_ai[0];
                racer.kart.vy += contact.dv_ai[1];
                ai.touch();
            }
        } else {
            human.displace(1000.0 - human.kart.x, 1000.0 - human.kart.y);
            (human.kart.vx, human.kart.vy) = (0.0, 0.0);
        }
        ai.step();
        if ai.racer().position.lateral.abs() > track.half_width {
            off += DT;
            worst = worst.max(off);
        } else {
            off = 0.0;
        }
        step += 1;
    }
    assert!(ai.race_distance() >= track.length && bumps >= 200 && touches >= 200);
    assert!(worst <= 6.0, "{worst} s off the road");
}
