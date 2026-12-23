//! The Rust simulation against the Python one it was ported from.
//!
//! `scripts/golden_core.py` recorded what the Python version does; these tests replay it. The
//! tolerances only absorb rounding: the two versions add the same numbers in another order.

use std::path::Path;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::contact::{Body, PairState, resolve};
use kart_core::drift::{DriftState, step_drift};
use kart_core::env::{EnvConfig, KartEnv};
use kart_core::geometry::find_crossings;
use kart_core::kart::{DT, KartParams, KartState, step_kart};
use kart_core::levels::{BridgeSpec, Levels, Over};
use kart_core::race::{Racer, Start};
use kart_core::track::{Crossing, Track, TrackParams, generate_track};
use kart_core::tracksets::{eval_track, showcase_track};
use serde_json::Value;

fn golden(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn rows(value: &Value) -> Vec<Vec<f64>> {
    value.as_array().unwrap().iter().map(numbers).collect()
}

fn kart(row: &[f64]) -> KartState {
    KartState {
        x: row[0],
        y: row[1],
        heading: row[2],
        vx: row[3],
        vy: row[4],
        steer: row[5],
    }
}

fn kart_row(k: &KartState) -> [f64; 6] {
    [k.x, k.y, k.heading, k.vx, k.vy, k.steer]
}

#[track_caller]
fn assert_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tolerance,
            "{what}, value {i}: {a} instead of {b}"
        );
    }
}

/// The track exactly as Python built it (its first sample included).
fn python_track(data: &Value) -> Arc<Track> {
    let points = rows(&data["points"]).iter().map(|p| [p[0], p[1]]).collect();
    let width = data["width"].as_f64().unwrap();
    let mut track = Track::new(points, width, "golden", data["clearance"].as_f64().unwrap());
    track.crossings = rows(&data["crossings"])
        .iter()
        .map(|c| Crossing {
            x: c[0],
            y: c[1],
            index_a: c[2] as usize,
            index_b: c[3] as usize,
            s_a: c[4],
            s_b: c[5],
            angle: c[6],
        })
        .collect();
    if let Some(b) = data["bridge"].as_array() {
        let bridge = BridgeSpec {
            crossing: b[0].as_u64().unwrap() as usize,
            over: if b[1] == "first" {
                Over::First
            } else {
                Over::Second
            },
            deck_height: b[2].as_f64().unwrap(),
            ramp: b[3].as_f64().unwrap(),
        };
        track.levels = Some(Levels::new(
            &track,
            bridge,
            track.crossings[bridge.crossing],
        ));
    }
    Arc::new(track)
}

#[test]
fn the_kart_moves_the_same_with_and_without_drift() {
    for (n, case) in golden("kart").iter().enumerate() {
        let mut state = kart(&numbers(&case["start"]));
        let mut drift = DriftState::default();
        let params = KartParams::default();
        let expected = rows(&case["rows"]);
        for (k, step) in rows(&case["steps"]).iter().enumerate() {
            let (steer, throttle, grass) = (step[0], step[1], step[2] == 1.0);
            if case["drift"] == true {
                drift.hold = step[3] == 1.0;
                step_drift(&mut state, steer, throttle, grass, &params, DT, &mut drift);
            } else {
                step_kart(&mut state, steer, throttle, grass, &params, DT);
            }
            if k % 15 == 14 {
                let mut got = kart_row(&state).to_vec();
                got.extend([drift.time, drift.push_left, f64::from(drift.push_id)]);
                assert_close(
                    &got,
                    &expected[k / 15],
                    1e-9,
                    &format!("case {n}, step {k}"),
                );
            }
        }
    }
}

#[test]
fn every_seed_gives_the_same_track() {
    for case in golden("tracks") {
        let track = if let Some(key) = case["showcase"].as_str() {
            showcase_track(key).unwrap()
        } else if let Some(index) = case["eval"].as_u64() {
            eval_track(index as usize).unwrap()
        } else {
            let knobs = numbers(&case["params"]);
            let params = TrackParams {
                length: knobs[0],
                width: knobs[1],
                curviness: knobs[2],
                ..TrackParams::default()
            };
            generate_track(case["seed"].as_u64().unwrap(), &params, None).unwrap()
        };
        let name = &track.name;
        assert_eq!(
            track.len(),
            case["count"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert!(
            (track.length - case["length"].as_f64().unwrap()).abs() < 1e-9,
            "{name}"
        );
        // The same samples in the same order; which one is the first depends on rounding.
        let expected = rows(&case["points"]);
        let gap =
            |i: usize, p: &[f64]| (track.points[i][0] - p[0]).hypot(track.points[i][1] - p[1]);
        let first = (0..track.len())
            .min_by(|&a, &b| gap(a, &expected[0]).total_cmp(&gap(b, &expected[0])))
            .unwrap();
        for (k, p) in expected.iter().enumerate() {
            let off = gap((first + 40 * k) % track.len(), p);
            assert!(off < 1e-8, "{name}: sample {k} is {off} m away");
        }
    }
}

#[test]
fn driving_gives_the_same_positions_progress_laps_and_wall_hits() {
    for (n, case) in golden("drive").iter().enumerate() {
        let track = python_track(&case["track"]);
        let found = find_crossings(&track.points);
        assert_eq!(found.len(), track.crossings.len());
        for (a, b) in found.iter().zip(&track.crossings) {
            assert_eq!((a.index_a, a.index_b), (b.index_a, b.index_b));
            assert_close(
                &[a.x, a.y, a.s_a, a.s_b, a.angle],
                &[b.x, b.y, b.s_a, b.s_b, b.angle],
                1e-9,
                "crossing",
            );
        }
        let plan = Autopilot::new(&track, &KartParams::default()).plan;
        let plan: Vec<f64> = plan.into_iter().step_by(25).collect();
        assert_close(&plan, &numbers(&case["plan"]), 1e-7, "speed plan");

        let start = numbers(&case["start"]);
        let mut racer = Racer::new(
            track,
            Start {
                s: start[6],
                ..Start::default()
            },
        );
        racer.kart = kart(&start);
        racer.displace(0.0, 0.0);
        racer.progress = kart_core::progress::Progress::new(racer.track.length, start[6]);
        let commands = rows(&case["commands"]);
        let expected = rows(&case["rows"]);
        for (k, c) in commands.iter().enumerate() {
            let delta = racer.step(c[0], c[1]);
            if k % 20 == 19 || k == commands.len() - 1 {
                let p = racer.position;
                let mut got = kart_row(&racer.kart).to_vec();
                got.extend([
                    p.index as f64,
                    p.s,
                    p.lateral,
                    delta,
                    racer.progress.distance,
                ]);
                got.extend([
                    f64::from(racer.laps()),
                    f64::from(u8::from(racer.on_grass())),
                ]);
                got.extend([racer.level_z(), f64::from(u8::from(racer.wall_hit))]);
                assert_close(
                    &got,
                    &expected[k / 20],
                    1e-6,
                    &format!("case {n}, step {k}"),
                );
            }
        }
        assert_close(
            &racer.lap_times,
            &numbers(&case["lap_times"]),
            1e-9,
            "lap times",
        );
    }
}

#[test]
fn the_environment_gives_the_same_observations_and_rewards() {
    for (n, case) in golden("env").iter().enumerate() {
        let mut config = EnvConfig::default();
        for (key, value) in case["config"].as_object().unwrap() {
            match key.as_str() {
                "max_seconds" => config.max_seconds = value.as_f64().unwrap(),
                "ray_count" => config.ray_count = value.as_u64().unwrap() as usize,
                "ray_range" => config.ray_range = value.as_f64().unwrap(),
                "extra_observations" => config.extra_observations = value.as_bool().unwrap(),
                "terminate_off_track" => config.terminate_off_track = value.as_bool().unwrap(),
                "stuck_progress" => config.stuck_progress = value.as_f64().unwrap(),
                "max_laps" => config.max_laps = Some(value.as_u64().unwrap() as u32),
                "action_repeat" => config.action_repeat = value.as_u64().unwrap() as usize,
                other => panic!("the test does not know {other}"),
            }
        }
        let mut seen = vec![0.0_f32; config.observation_len()];
        let track = python_track(&case["track"]);
        let mut env = KartEnv::new(config, Some(track), case["seed"].as_u64().unwrap()).unwrap();
        let expected = rows(&case["observations"]);
        let results = rows(&case["results"]);
        let mut check = |env: &mut KartEnv, k: usize| {
            env.observe(&mut seen);
            let got: Vec<f64> = seen.iter().map(|&v| f64::from(v)).collect();
            assert_close(
                &got,
                &expected[k],
                1e-5,
                &format!("case {n}, observation {k}"),
            );
        };
        check(&mut env, 0);
        for (k, action) in rows(&case["actions"]).iter().enumerate() {
            let result = env.step([action[0] as f32, action[1] as f32]);
            let got = [
                result.reward,
                f64::from(u8::from(result.terminated)),
                f64::from(u8::from(result.truncated)),
                f64::from(env.racer.laps()),
                env.racer.progress.distance,
            ];
            assert_close(&got, &results[k], 1e-6, &format!("case {n}, step {k}"));
            if result.terminated || result.truncated {
                env.reset(None).unwrap();
            }
            check(&mut env, k + 1);
        }
    }
}

#[test]
fn karts_bump_the_same() {
    for (n, case) in golden("contact").iter().enumerate() {
        let state = numbers(&case["state"]);
        let levels = numbers(&case["levels"]);
        let mut pair = PairState {
            used: state[0],
            quiet: state[1],
        };
        let body = |key: &str, level_z: f64| Body {
            kart: kart(&numbers(&case[key])),
            level_z,
            grace_until: 0.0,
        };
        let found = resolve(
            &body("human", levels[0]),
            &body("ai", levels[1]),
            &mut pair,
            10.0,
            DT,
        );
        assert_close(
            &[pair.used, pair.quiet],
            &numbers(&case["after"]),
            1e-12,
            "pair",
        );
        assert_eq!(found.is_none(), case["contact"].is_null(), "case {n}");
        if let Some(c) = found {
            let got = [c.push_human, c.push_ai, c.dv_human, c.dv_ai].concat();
            let want = numbers(&case["contact"]);
            assert_close(&got, &want[..8], 1e-9, &format!("case {n}"));
            assert!((c.depth - want[8]).abs() < 1e-12);
        }
    }
}
