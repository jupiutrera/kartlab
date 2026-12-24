//! What the environment promises, whatever its numbers: above all, that no trick earns reward.

use std::collections::HashSet;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::env::{EnvConfig, KartEnv, StepResult};
use kart_core::kart::{KartParams, KartState};
use kart_core::math::modulo;
use kart_core::race::Racer;
use kart_core::rng::Rng;
use kart_core::track::TrackParams;
use kart_core::tracksets::{eval_track, is_eval_seed, train_track};

use crate::harbor;

const STILL: [f32; 2] = [0.0, 0.0];

/// On a fixed track from the start line, with nothing that ends the episode.
fn endless() -> EnvConfig {
    EnvConfig {
        random_start: false,
        stuck_seconds: 1e9,
        max_seconds: 1e9,
        ..EnvConfig::default()
    }
}

fn env(config: EnvConfig) -> KartEnv {
    KartEnv::new(config, Some(harbor()), 0).unwrap()
}

/// Put a still kart on the centerline, as if it had moved there.
fn place(env: &mut KartEnv, s: f64) {
    let (x, y, heading) = env.racer.track.pose_at(s, 0.0);
    env.racer.kart = KartState::at(x, y, heading);
    env.racer.position = env.racer.track.locate(x, y);
}

fn drive(env: &mut KartEnv) -> Vec<StepResult> {
    let pilot = Autopilot::new(&env.racer.track, &KartParams::default());
    let mut results = Vec::new();
    for _ in 0..5000 {
        let (steer, throttle) = pilot.act(&env.racer);
        let result = env.step(&[steer as f32, throttle as f32]);
        results.push(result);
        if result.terminated || result.truncated {
            return results;
        }
    }
    panic!("the episode never ended");
}

fn total(results: &[StepResult]) -> f64 {
    results.iter().map(|r| r.reward).sum()
}

#[test]
fn going_back_and_forth_over_the_line_adds_nothing() {
    let mut env = env(endless());
    let length = env.racer.track.length;
    let there = (0..21).map(|k| f64::from(k) - 10.0);
    let path: Vec<f64> = there.clone().chain(there.map(|s| -s)).collect();
    place(&mut env, modulo(path[0], length));
    env.step(&STILL);
    let mut sum = 0.0;
    for _ in 0..15 {
        for &s in &path {
            place(&mut env, modulo(s, length));
            let result = env.step(&STILL);
            assert!(!result.terminated && !result.truncated);
            sum += result.reward;
        }
    }
    assert!(sum.abs() < 1e-6, "earned {sum}");
    assert_eq!(env.racer.laps(), 0);
}

#[test]
fn back_and_forth_with_real_physics_earns_only_the_net_distance() {
    let mut env = env(endless());
    let (mut sum, mut travelled, mut direction, mut turns) = (0.0, 0.0, 1.0_f64, 0);
    while turns < 8 {
        // Forward to 8 m past the line, back to 8 m before it, repeat.
        let distance = env.racer.progress.distance;
        if direction * distance > 8.0 {
            direction = -direction;
            turns += 1;
        }
        sum += env.step(&[0.0, direction as f32]).reward;
        travelled += (env.racer.progress.distance - distance).abs();
    }
    assert!(travelled > 100.0);
    assert!((sum - 0.1 * env.racer.progress.distance).abs() < 1e-6);
    assert!(sum.abs() < 1.5);
    assert_eq!(env.racer.laps(), 0);
}

#[test]
fn spinning_in_circles_adds_nothing() {
    let mut spinning = env(EnvConfig {
        terminate_off_track: false,
        ..endless()
    });
    let minute: Vec<StepResult> = (0..60 * 15).map(|_| spinning.step(&[1.0, 0.3])).collect();
    assert!(total(&minute).abs() < 1.5);
    assert_eq!(spinning.racer.laps(), 0);

    let mut straight = env(endless());
    let ahead: Vec<StepResult> = (0..5 * 15).map(|_| straight.step(&[0.0, 1.0])).collect();
    assert!(total(&ahead) > 5.0);
}

#[test]
fn each_lap_earns_one_bonus() {
    let mut env = env(EnvConfig {
        max_laps: Some(2),
        max_seconds: 1e9,
        ..endless()
    });
    let results = drive(&mut env);
    assert_eq!(env.racer.laps(), 2);
    assert_eq!(results.iter().filter(|r| r.reward > 9.0).count(), 2);
    let steering = total(&results) - 0.1 * env.racer.progress.distance - 20.0;
    assert!(
        (-1.0..=1e-9).contains(&steering),
        "only the steering penalty remains: {steering}"
    );
}

#[test]
fn standing_still_earns_nothing_and_ends_as_stuck() {
    let mut env = env(EnvConfig {
        random_start: false,
        ..EnvConfig::default()
    });
    let results: Vec<StepResult> = (0..61).map(|_| env.step(&STILL)).collect();
    let end = results.iter().position(|r| r.terminated).unwrap();
    assert!(results[end].stuck && !results[end].truncated);
    assert!(results[..=end].iter().all(|r| r.reward == 0.0));
    assert!(((end + 1) as f64 / 15.0 - 4.0).abs() < 0.1);
}

/// Standing still must never be a cheaper way out than leaving the track.
#[test]
fn giving_up_can_cost_as_much_as_leaving_the_track() {
    let mut env = env(EnvConfig {
        random_start: false,
        par_speed: 14.0,
        stuck_penalty: 20.0,
        off_track_penalty: 20.0,
        ..EnvConfig::default()
    });
    let mut parked = 0.0;
    let end = loop {
        let result = env.step(&STILL);
        parked += result.reward;
        if result.terminated {
            break result;
        }
    };
    assert!(end.stuck && !end.off_track);
    assert!((-26.0..-25.0).contains(&parked), "{parked}");
    env.reset(None).unwrap();
    let mut left = 0.0;
    loop {
        let result = env.step(&[0.3, 1.0]);
        left += result.reward;
        if result.terminated {
            assert!(result.off_track && !result.stuck);
            break;
        }
    }
    assert!(left > parked && left < -15.0, "{left}");
}

#[test]
fn leaving_the_track_is_penalised_and_ends_the_episode() {
    let mut env = env(EnvConfig {
        random_start: false,
        ..EnvConfig::default()
    });
    let end = (0..600)
        .map(|_| env.step(&[1.0, 1.0]))
        .find(|r| r.terminated)
        .unwrap();
    assert!(end.off_track && end.reward < -9.0);
    let lateral = env.racer.position.lateral.abs();
    let limit = env.racer.track.half_width + 0.5;
    assert!(lateral > limit && lateral < limit + 1.0);
}

#[test]
fn the_time_limit_truncates() {
    let mut env = env(EnvConfig {
        max_seconds: 2.0,
        ..endless()
    });
    let end = (0..100)
        .position(|_| env.step(&[0.0, 0.5]).truncated)
        .unwrap();
    assert_eq!(end + 1, 30);
}

#[test]
fn observations_stay_in_range_and_repeat_with_the_seed() {
    let rollout = |seed: u64| {
        let mut env = KartEnv::new(EnvConfig::default(), None, seed).unwrap();
        let mut rng = Rng::new(9);
        let mut all = Vec::new();
        let mut seen = vec![0.0; env.config.observation_len()];
        for _ in 0..600 {
            let action = [rng.uniform(-1.0, 1.0) as f32, rng.uniform(-1.0, 1.0) as f32];
            let result = env.step(&action);
            if result.terminated || result.truncated {
                env.reset(None).unwrap();
            }
            env.observe(&mut seen);
            all.extend_from_slice(&seen);
        }
        all
    };
    let first = rollout(11);
    assert!(first.iter().all(|v| (-1.0..=1.0).contains(v)));
    assert_eq!(first, rollout(11));
    assert_ne!(first, rollout(12));
}

#[test]
fn training_never_uses_evaluation_tracks() {
    let mut env = KartEnv::new(EnvConfig::default(), None, 0).unwrap();
    let mut seeds = HashSet::new();
    for _ in 0..200 {
        env.reset(None).unwrap();
        seeds.insert(env.racer.track.seed.unwrap());
    }
    assert!(seeds.len() >= 199);
    assert!(seeds.iter().all(|&seed| !is_eval_seed(seed)));
    assert!(is_eval_seed(eval_track(0).unwrap().seed.unwrap()));
}

#[test]
fn frame_by_frame_driving_matches_full_steps() {
    let config = EnvConfig {
        random_start: true,
        terminate_off_track: false,
        ..endless()
    };
    let (mut whole, mut frames) = (env(config.clone()), env(config));
    let mut rng = Rng::new(3);
    let mut seen = [vec![0.0_f32; 18], vec![0.0_f32; 18]];
    for _ in 0..100 {
        let action = [rng.uniform(-0.3, 0.3) as f32, 0.6];
        whole.step(&action);
        let [steer, throttle] = frames.hold_action(&action);
        for _ in 0..4 {
            frames.advance(steer, throttle);
        }
        whole.observe(&mut seen[0]);
        frames.observe(&mut seen[1]);
        assert_eq!(seen[0], seen[1]);
    }
}

#[test]
fn a_shortcut_across_the_grass_does_not_count() {
    let track = harbor();
    let mut racer = Racer::new(Arc::clone(&track), Default::default());
    let (x, y, heading) = track.pose_at(track.length / 2.0, 0.0);
    racer.kart = KartState::at(x, y, heading);
    racer.step(0.0, 0.0);
    assert!(racer.progress.distance.abs() < 1e-9);
    assert_eq!(racer.laps(), 0);
}

#[test]
fn the_start_line_sits_inside_a_straight() {
    for index in 0..20 {
        let track = eval_track(index).unwrap();
        let n = track.len();
        let near = (0..41)
            .map(|k| track.curvature[(n + k - 20) % n].abs())
            .fold(0.0, f64::max);
        assert!(
            near < 0.02,
            "{}: bend of {near} next to the line",
            track.name
        );
    }
}

#[test]
fn progress_pays_per_metre_and_going_backwards_costs_the_same() {
    let mut env = env(endless());
    let walk = |env: &mut KartEnv, from: f64, step: f64, count: u32| -> f64 {
        place(env, from);
        env.step(&STILL);
        (1..=count)
            .map(|k| {
                place(env, from + f64::from(k) * step);
                env.step(&STILL).reward
            })
            .sum()
    };
    let forward = walk(&mut env, 0.0, 1.5, 40);
    assert!((forward - 0.1 * 60.0).abs() < 1e-6, "{forward}");
    env.reset(None).unwrap();
    let back = walk(&mut env, 200.0, -1.0, 20);
    assert!((back + 0.1 * 20.0).abs() < 1e-6, "{back}");
}

/// With a par speed only what is driven above it pays: a whole drive earns the distance less
/// what the kart would have driven at par, and no trick gets anything out of it.
#[test]
fn time_costs_what_would_be_driven_at_the_par_speed() {
    let par = EnvConfig {
        par_speed: 14.0,
        steer_change_penalty: 0.0,
        lap_bonus: 0.0,
        terminate_off_track: false,
        ..endless()
    };
    let mut parked = env(par.clone());
    let second = (0..15).map(|_| parked.step(&STILL).reward).sum::<f64>();
    assert!((second + 0.1 * 14.0).abs() < 1e-9, "{second}");

    let mut driving = env(EnvConfig {
        max_laps: Some(1),
        ..par.clone()
    });
    let results = drive(&mut driving);
    let racer = &driving.racer;
    let expected = 0.1 * (racer.progress.distance - 14.0 * racer.time);
    assert!((total(&results) - expected).abs() < 1e-6 && expected > 0.0);

    let mut spinning = env(par);
    let minute: Vec<StepResult> = (0..60 * 15).map(|_| spinning.step(&[1.0, 1.0])).collect();
    assert!(total(&minute) < -50.0);
}

#[test]
fn jerky_steering_costs_a_little() {
    let mut env = env(endless());
    let smooth: f64 = (0..10).map(|_| env.step(&[0.5, 0.0]).reward).sum();
    env.reset(None).unwrap();
    let jerky: f64 = (0..10)
        .map(|k| env.step(&[if k % 2 == 0 { 1.0 } else { -1.0 }, 0.0]).reward)
        .sum();
    assert!((smooth + 0.025 * 0.25).abs() < 1e-9, "{smooth}");
    assert!((jerky + 0.025 * 37.0).abs() < 1e-9, "{jerky}");
}

#[test]
fn how_far_off_the_road_ends_an_episode_is_an_option() {
    let end_at = |tolerance| {
        let mut env = env(EnvConfig {
            off_track_tolerance: tolerance,
            ..endless()
        });
        assert!((0..600).any(|_| env.step(&[1.0, 1.0]).terminated));
        env.racer.position.lateral.abs()
    };
    assert!(end_at(0.0) < end_at(3.0));
    let mut rolling = env(EnvConfig {
        terminate_off_track: false,
        ..endless()
    });
    let results: Vec<StepResult> = (0..600).map(|_| rolling.step(&[1.0, 1.0])).collect();
    assert!(results.iter().all(|r| !r.terminated && !r.truncated));
    assert!(results.iter().filter(|r| r.off_track).count() > 10);
}

#[test]
fn on_the_line_the_agent_sees_the_edges_the_road_ahead_and_its_last_command() {
    let mut env = env(endless());
    let mut seen = vec![0.0_f32; env.config.observation_len()];
    assert_eq!(seen.len(), 18);
    env.observe(&mut seen);
    assert_eq!(seen[5], 1.0); // straight ahead: nothing within range
    assert!((seen[0] - seen[10]).abs() < 0.02);
    assert_eq!(seen[11..], [0.0, seen[12], seen[13], 0.0, 0.0, 0.0, 0.0]);
    assert!(seen[12].abs() < 1e-3 && seen[13] > 0.999);
    env.step(&[0.3, -0.7]);
    env.observe(&mut seen);
    assert_eq!(seen[14..16], [0.3, -0.7]);
}

#[test]
fn random_starts_spread_over_the_track_and_new_ranges_apply_to_the_next_episode() {
    let mut spread = env(EnvConfig::default());
    let places: Vec<f64> = (0..20)
        .map(|_| {
            spread.reset(None).unwrap();
            spread.racer.position.s
        })
        .collect();
    let (low, high) = places
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), &s| (l.min(s), h.max(s)));
    assert!(high - low > spread.racer.track.length / 2.0);

    let mut random = KartEnv::new(EnvConfig::default(), None, 0).unwrap();
    random.config.track_width = (16.0, 16.0);
    random.reset(None).unwrap();
    assert_eq!(random.racer.track.width, 16.0);
}

#[test]
fn part_of_the_episodes_on_a_fixed_track_can_be_practice_on_others() {
    let config = EnvConfig {
        practice: 0.5,
        track_length: (700.0, 800.0),
        ..EnvConfig::default()
    };
    let track = harbor();
    let mut env = KartEnv::new(config.clone(), Some(track.clone()), 0).unwrap();
    let (mut own, mut others) = (0, HashSet::new());
    for _ in 0..200 {
        env.reset(None).unwrap();
        if Arc::ptr_eq(&env.racer.track, &track) {
            own += 1;
        } else {
            assert!((650.0..850.0).contains(&env.racer.track.length));
            others.insert(env.racer.track.seed.unwrap());
        }
    }
    assert!((75..125).contains(&own), "{own}");
    assert!(others.len() > 70 && others.iter().all(|seed| !is_eval_seed(*seed)));

    // While all of it is practice, the track to learn changes nothing, not even at first.
    let only = EnvConfig {
        practice: 1.0,
        ..config
    };
    let mut one = KartEnv::new(only.clone(), Some(track), 3).unwrap();
    let mut other = KartEnv::new(
        only,
        Some(train_track(5, &TrackParams::default()).unwrap()),
        3,
    )
    .unwrap();
    for _ in 0..20 {
        assert_eq!(one.racer.track.seed, other.racer.track.seed);
        assert_eq!(one.racer.kart, other.racer.kart);
        one.reset(None).unwrap();
        other.reset(None).unwrap();
    }
}

#[test]
fn only_a_training_practises_on_other_tracks() {
    let config = EnvConfig {
        practice: 1.0,
        random_start: false,
        ..EnvConfig::default()
    };
    let track = harbor();
    let mut env = KartEnv::new(config, Some(track.clone()), 0).unwrap();
    for _ in 0..5 {
        assert!(Arc::ptr_eq(&env.racer.track, &track));
        env.reset(None).unwrap();
    }
}

#[test]
fn a_configuration_that_means_nothing_is_refused() {
    for wrong in [
        EnvConfig {
            action_repeat: 0,
            ..EnvConfig::default()
        },
        EnvConfig {
            track_width: (16.0, 12.0),
            ..EnvConfig::default()
        },
    ] {
        assert!(KartEnv::new(wrong, None, 0).is_err());
    }
}

#[test]
fn a_lap_of_the_figure_eight_pays_its_distance_and_one_bonus() {
    let config = EnvConfig {
        max_laps: Some(1),
        steer_change_penalty: 0.0,
        ..endless()
    };
    let mut env = KartEnv::new(config, Some(crate::track_file("ocho.json")), 0).unwrap();
    let results = drive(&mut env);
    assert_eq!(env.racer.laps(), 1);
    let expected = 0.1 * env.racer.progress.distance + 10.0;
    assert!((total(&results) - expected).abs() < 1e-6);
}

/// The same with the drift button, and with the turbo credited as it is earned.
fn drifter() -> EnvConfig {
    EnvConfig {
        drift: true,
        turbo_value: 10.0,
        ..endless()
    }
}

#[test]
fn no_trick_with_the_drift_adds_anything() {
    let mut spinning = env(EnvConfig {
        terminate_off_track: false,
        ..drifter()
    });
    // Circles as fast as they can be, pressing and letting go of the button all the time.
    let mut drifted = 0;
    let minute: Vec<StepResult> = (0..60 * 15)
        .map(|k| {
            let button = if k % 40 < 38 { 1.0 } else { -1.0 };
            let result = spinning.step(&[1.0, 1.0, button]);
            drifted += usize::from(spinning.drift.active);
            result
        })
        .collect();
    assert!(drifted > 20, "{drifted}");
    assert!(total(&minute).abs() < 3.0, "{}", total(&minute));
    assert_eq!(spinning.racer.laps(), 0);
}

#[test]
fn the_turbo_is_credited_as_it_is_earned_and_charged_as_it_is_spent() {
    let mut env = env(EnvConfig {
        steer_change_penalty: 0.0,
        terminate_off_track: false,
        ..drifter()
    });
    let mut sum = 0.0;
    let mut run = |env: &mut KartEnv, action: [f32; 3], steps: usize| -> f64 {
        sum += (0..steps).map(|_| env.step(&action).reward).sum::<f64>();
        sum - 0.1 * env.racer.progress.distance
    };
    assert!(run(&mut env, [0.0, 1.0, -1.0], 30).abs() < 1e-9);
    // Button and wheel: the credit grows with the time of the drift.
    let half = run(&mut env, [0.4, 1.0, 1.0], 10);
    assert!(env.drift.active);
    assert!(
        (half - env.drift.charge()).abs() < 1e-9 && half > 0.1,
        "{half}"
    );
    // Letting go changes the turbo earned for turbo to spend, and nothing is left at the end.
    let spending = run(&mut env, [0.0, 1.0, -1.0], 1);
    assert!(env.drift.pushing() && spending > 0.0 && spending < half);
    let after = run(&mut env, [0.0, 1.0, -1.0], 20);
    assert!(!env.drift.pushing() && after.abs() < 1e-9, "{after}");
}

#[test]
fn an_episode_that_ends_in_mid_drift_keeps_nothing_of_the_turbo() {
    let mut env = env(EnvConfig {
        steer_change_penalty: 0.0,
        // It ends as stuck three seconds after the start, however far it gets.
        stuck_seconds: 3.0,
        stuck_progress: 1e9,
        ..drifter()
    });
    let mut sum = 0.0;
    for k in 0.. {
        let action = if k < 30 {
            [0.0, 1.0, -1.0]
        } else {
            [0.4, 1.0, 1.0]
        };
        let result = env.step(&action);
        sum += result.reward;
        if result.terminated {
            assert!(result.stuck);
            break;
        }
    }
    assert!(env.drift.active && env.drift.charge() > 0.1);
    assert!((sum - 0.1 * env.racer.progress.distance).abs() < 1e-9);
}

#[test]
fn the_button_stays_as_it_was_until_it_is_clearly_moved() {
    let mut env = env(drifter());
    let mut held = |button: f32| {
        env.hold_action(&[0.0, 1.0, button]);
        env.drift.hold
    };
    let moves = [0.2, 0.3, 0.0, -0.2, -0.3, -0.1, 0.2, 1.0];
    let expected = [false, true, true, true, false, false, false, true];
    assert_eq!(moves.map(&mut held), expected);
    // And a kart put back on the road does not have it pressed.
    env.release();
    assert!(!env.drift.hold && env.drift.armed);
}

#[test]
fn a_drifter_sees_its_drift() {
    let mut env = env(drifter());
    assert_eq!(
        (env.config.observation_len(), env.config.action_len()),
        (22, 3)
    );
    let mut seen = vec![0.0_f32; 22];
    env.observe(&mut seen);
    assert_eq!(seen[18..], [0.0; 4]);
    for k in 0..40 {
        let action = if k < 30 {
            [0.0, 1.0, -1.0]
        } else {
            [-0.4, 1.0, 1.0]
        };
        env.step(&action);
    }
    env.observe(&mut seen);
    assert_eq!(seen[18..20], [1.0, -1.0]); // pressed, and drifting to the right
    assert!(seen[20] > 0.1 && seen[21] == 0.0);
    env.step(&[0.0, 1.0, -1.0]);
    env.observe(&mut seen);
    assert_eq!(seen[18..21], [0.0; 3]);
    assert!(seen[21] > 0.5);
}

#[test]
fn some_episodes_start_in_the_middle_of_a_drift() {
    let mut env = KartEnv::new(
        EnvConfig {
            drift: true,
            start_drifting: 0.4,
            ..EnvConfig::default()
        },
        None,
        0,
    )
    .unwrap();
    let mut drifting = 0;
    for _ in 0..500 {
        env.reset(None).unwrap();
        if env.drift.active {
            drifting += 1;
            let racer = &env.racer;
            let bend = racer.track.curvature[racer.position.index];
            assert!(env.drift.hold && bend * env.drift.direction > 1.0 / 100.0);
            assert!(racer.speed() > 10.0 && racer.position.lateral.abs() < racer.track.half_width);
        }
    }
    assert!((150..250).contains(&drifting), "{drifting}");
}

/// What the agent sees in a mirrored episode is what it would see without the mirror, with
/// the left and the right swapped, and its wheel turns the other way.
#[test]
fn half_of_the_episodes_can_be_seen_in_a_mirror() {
    let mut env = env(EnvConfig {
        mirror: true,
        random_start: true,
        terminate_off_track: false,
        ..drifter()
    });
    let mut plain = KartEnv::new(drifter(), Some(harbor()), 0).unwrap();
    let mut mirrored = 0;
    for _ in 0..200 {
        env.reset(None).unwrap();
        plain.reset(None).unwrap();
        plain.racer = env.racer.clone();
        let (mut seen, mut expected) = (vec![0.0_f32; 22], vec![0.0_f32; 22]);
        env.step(&[0.5, 1.0, 1.0]);
        let side = env.racer.kart.steer.signum() as f32;
        plain.step(&[0.5 * side, 1.0, 1.0]);
        for steer in [0.8, 0.1, -0.6] {
            env.step(&[steer, 0.9, 1.0]);
            plain.step(&[steer * side, 0.9, 1.0]);
        }
        assert_eq!(env.racer.kart, plain.racer.kart);
        env.observe(&mut seen);
        plain.observe(&mut expected);
        if side < 0.0 {
            mirrored += 1;
            expected[..11].reverse();
            // Heading, last command, wheel, slip and side of the drift.
            for swapped in [12, 14, 16, 17, 19] {
                expected[swapped] = -expected[swapped];
            }
        }
        assert_eq!(seen, expected);
    }
    assert!((70..130).contains(&mirrored), "{mirrored}");

    // Never when it is shown or evaluated, which is always from the line.
    env.config.random_start = false;
    for _ in 0..20 {
        env.reset(None).unwrap();
        env.step(&[0.5, 1.0, -1.0]);
        assert!(env.racer.kart.steer > 0.0);
    }
}
