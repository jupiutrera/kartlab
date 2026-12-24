//! The same numbers as the Python version.

use std::fs;

use kart_core::autopilot::Autopilot;
use kart_core::env::EnvConfig;
use kart_core::race::{Racer, Start};
use kart_core::timetrial::{RecordStore, TimeTrial, record_filename};
use kart_core::track::Track;
use kart_core::tracksets::showcase_track;
use kartlab::play::drivers::{Event, PolicyDriver, Version, format_steps};
use kartlab::play::session::{Row, TrialSession};
use kartlab::play::settings::Settings;
use kartlab::play::standings::{Entrant, classify, result_lines};
use serde_json::Value;

use super::{Folder, golden, golden_json, harbor};

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

fn close(got: f64, expected: &Value, tolerance: f64, what: &str) {
    let expected = number(expected);
    assert!(
        (got - expected).abs() <= tolerance,
        "{what}: {got} instead of {expected}"
    );
}

fn check_drive(name: &str, cap: Option<f64>, in_place: bool, slot: Option<(f64, f64)>) {
    let expected = &golden_json("drive.json")[name];
    let version = Version::load(&golden("policy.json")).unwrap();
    assert_eq!(version.label(), "12k pasos");
    let mut driver = PolicyDriver::new(version, harbor(), &EnvConfig::default()).unwrap();
    driver.set_tracking(true);
    driver.speed_cap = cap;
    driver.restart_in_place = in_place;
    if let Some((s, lateral)) = slot {
        driver.place(s, lateral);
    }
    let mut samples = expected["samples"].as_array().unwrap().iter();
    let mut events = Vec::new();
    for step in 0..5400 {
        if step == 900 {
            // Thrown across the track, facing the wrong way.
            let racer = &mut driver.env.racer;
            let (x, y, heading) = racer.track.pose_at(racer.position.s, 12.0);
            racer.displace(x - racer.kart.x, y - racer.kart.y);
            racer.kart.heading = heading + 2.5;
        }
        match driver.step() {
            Some(Event::Lap) => events.push((step, "lap")),
            Some(Event::Restart) => events.push((step, "restart")),
            None => {}
        }
        if step % 60 == 59 {
            let kart = &driver.racer().kart;
            let [steer, throttle] = driver.action();
            let got = [
                kart.x,
                kart.y,
                kart.heading,
                steer,
                throttle,
                driver.throttle(),
                driver.race_distance(),
                *driver.values.last().unwrap(),
            ];
            let row = samples.next().unwrap().as_array().unwrap();
            for (k, (got, expected)) in got.into_iter().zip(row).enumerate() {
                close(
                    got,
                    expected,
                    1e-5,
                    &format!("{name} step {step} column {k}"),
                );
            }
        }
    }
    let expected_events: Vec<(u64, &str)> = expected["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_u64().unwrap(), e[1].as_str().unwrap()))
        .collect();
    assert_eq!(events, expected_events);
    assert_eq!(
        i64::from(driver.restarts),
        expected["restarts"].as_i64().unwrap()
    );
    assert_eq!(
        driver.values.len() as u64,
        expected["values"].as_u64().unwrap()
    );
    let laps = expected["lap_times"].as_array().unwrap();
    assert_eq!(driver.racer().lap_times.len(), laps.len());
    for (got, expected) in driver.racer().lap_times.iter().zip(laps) {
        close(*got, expected, 1e-6, "lap time");
    }
    let trail = expected["trail"].as_array().unwrap();
    assert_eq!(driver.trail.len(), trail.len());
    for (got, expected) in driver.trail.iter().zip(trail) {
        close(got.0, &expected[0], 1e-5, "trail");
        close(got.1, &expected[1], 1e-5, "trail");
    }
}

#[test]
fn a_driver_drives_as_in_python() {
    check_drive("free", None, false, None);
}

#[test]
fn a_racing_driver_drives_as_in_python() {
    check_drive("raced", Some(14.0), true, Some((-11.0, 2.4)));
}

#[test]
fn a_time_trial_writes_the_same_record_files_and_shows_the_same_gap_and_ghost() {
    let expected = golden_json("trial.json");
    let folder = Folder::new("parity-trial");
    let track = harbor();
    let store = RecordStore::new(&folder.0);
    let mut trial = TimeTrial::new(track.clone(), store.clone());
    let mut racer = Racer::new(track.clone(), Start::default());
    let pilot = Autopilot::new(&track, &racer.params);
    trial.begin(&racer, true);
    assert_eq!(record_filename(&track), expected["file"].as_str().unwrap());
    let mut gaps = expected["gaps"].as_array().unwrap().iter();
    for (lap, throttle) in [0.8, 1.0].into_iter().enumerate() {
        let mut step = 0;
        let event = loop {
            let (steer, pedal) = pilot.act(&racer);
            racer.step(steer, pedal * throttle);
            let event = trial.update(&racer, true);
            step += 1;
            if let Some(event) = event {
                break event;
            }
            if step % 120 == 0 && trial.record.is_some() {
                let gap = gaps.next().unwrap();
                close(trial.delta.unwrap(), &gap[0], 1e-6, "gap");
                close(trial.raw_delta.unwrap(), &gap[1], 1e-6, "raw gap");
            }
        };
        let row = &expected["laps"][lap];
        close(event.lap_time, &row[0], 1e-9, "lap");
        assert_eq!(event.record, row[1].as_bool().unwrap());
        assert_eq!(event.previous.is_some(), !row[2].is_null());
        let written = fs::read_to_string(store.path_for(&track)).unwrap();
        let python = fs::read_to_string(golden(&format!("record_{}.json", lap + 1))).unwrap();
        // Git may have turned the line ends of the reference into Windows ones.
        // The sign of a zero is rounding noise of the track generator.
        let plain = |mut text: String| {
            for zero in ["0,", "0]", "0.0,", "0.0]"] {
                text = text.replace(&format!("-{zero}"), zero);
            }
            text
        };
        let (written, python) = (plain(written), plain(python.replace('\r', "")));
        if written != python {
            let at = written
                .bytes()
                .zip(python.bytes())
                .position(|(a, b)| a != b);
            let at = at.unwrap_or(written.len().min(python.len()));
            let near = |text: &str| {
                String::from_utf8_lossy(&text.as_bytes()[at.saturating_sub(60)..]).into_owned()
            };
            let (got, expected) = (near(&written), near(&python));
            panic!(
                "record {} differs at {at}:\n{got:.120}\n{expected:.120}",
                lap + 1
            );
        }
    }
    for row in expected["ghost"].as_array().unwrap() {
        let pose = trial.ghost_pose(number(&row[0]));
        match row[1].as_array() {
            None => assert!(pose.is_none()),
            Some(python) => {
                let (x, y, heading) = pose.unwrap();
                for (got, expected) in [x, y, heading].into_iter().zip(python) {
                    close(got, expected, 1e-9, "ghost");
                }
            }
        }
    }
}

#[test]
fn record_files_are_named_as_in_python() {
    let base = showcase_track("canyon").unwrap();
    for case in golden_json("names.json").as_array().unwrap() {
        let name = case[0].as_str().unwrap();
        let track = Track::new(base.points.clone(), base.width, name, 8.0);
        assert_eq!(record_filename(&track), case[1].as_str().unwrap(), "{name}");
    }
}

#[test]
fn standings_results_labels_and_settings_read_as_in_python() {
    let expected = golden_json("rules.json");
    let mut entrants: Vec<Entrant> = ["Tú", "IA 1", "IA 2"]
        .into_iter()
        .enumerate()
        .map(|(k, name)| Entrant::new(name, k, k == 0, 1000.0, 2))
        .collect();
    let updates = [
        (40.0, [500.0, 990.0, 1001.0]),
        (81.25, [1100.0, 2003.0, 1500.0]),
        (95.5, [1900.0, 2100.0, 2001.5]),
    ];
    for (time, distances) in updates {
        for (entrant, distance) in entrants.iter_mut().zip(distances) {
            entrant.update(distance, time);
        }
    }
    assert_eq!(serde_json::json!(classify(&entrants)), expected["order"]);
    assert_eq!(
        serde_json::json!(result_lines(&entrants)),
        expected["results"]
    );

    let mut session = TrialSession::default();
    for (lap, record) in [(62.5, false), (59.875, true), (60.0, false)] {
        session.on_lap(lap, record, true);
    }
    let rows: Vec<(String, &str)> = session
        .result_lines(Some(59.875))
        .into_iter()
        .map(|(text, row)| {
            let kind = match row {
                Row::Lap => "lap",
                Row::Best => "best",
                Row::Total => "total",
                Row::Record => "record",
                Row::Dim => "dim",
            };
            (text, kind)
        })
        .collect();
    assert_eq!(serde_json::json!(rows), expected["session"]);

    for case in expected["steps"].as_array().unwrap() {
        assert_eq!(
            format_steps(case[0].as_u64().unwrap()),
            case[1].as_str().unwrap()
        );
    }
    // The file of the Python version, and the settings it does not have.
    let settings_file = |name: &str| {
        let theirs = expected[name].as_str().unwrap();
        let body = theirs.strip_suffix("\n}\n").unwrap();
        let ours = r#""sound": true,
  "sound_volume": 5,
  "tempo": "fast",
  "shake": true,
  "keys": {
    "accelerate": "w",
    "brake": "s",
    "drift": "shift",
    "left": "a",
    "right": "d"
  },
  "last_game": null,
  "tips_done": [],
  "music_volume": 5"#;
        format!("{body},\n  {ours}\n}}\n")
    };
    let mut settings = Settings::default();
    assert_eq!(settings.to_json(), settings_file("default_settings"));
    settings.scale = Some(3);
    settings.light = kart_render::palette::Variant::Night;
    settings.kart_ramp = 5;
    assert_eq!(settings.to_json(), settings_file("settings"));
}
