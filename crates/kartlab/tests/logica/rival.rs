//! The AI against the clock: its lap, the medals and where the player loses time.

use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::timetrial::{Record, RecordStore, Sample, Signature, TimeTrial};
use kart_train::policy::SavedPolicy;
use kart_train::run::RunPaths;
use kartlab::play::drivers::{PolicyDriver, Version};
use kartlab::play::rival::{LapRecorder, Medal, clean_lap, compare, losses, rival_among};

use super::{Folder, careful_policy, fixed, fixed_policy, harbor};

fn able() -> Version {
    Version::new(careful_policy(2.0))
}

#[test]
fn only_an_ai_that_knows_the_track_has_a_lap() {
    let config = EnvConfig::default();
    let lap = clean_lap(&able(), &harbor(), &config).expect("this policy laps harbor");
    assert_eq!(Some(&lap), clean_lap(&able(), &harbor(), &config).as_ref());
    // The best of the laps after the first one, which starts from standstill.
    let mut driver = PolicyDriver::new(able(), harbor(), &config).unwrap();
    while driver.racer().laps() < 3 {
        assert_eq!(driver.restarts, 0);
        driver.step();
    }
    let times = &driver.racer().lap_times;
    assert!((lap.lap_time - times[1].min(times[2])).abs() < 1e-5);
    assert!(lap.lap_time < times[0]);

    assert!(
        clean_lap(&fixed(0.3, 1.0), &harbor(), &config).is_none(),
        "it leaves the road"
    );
    assert!(
        clean_lap(&fixed(0.0, 0.0), &harbor(), &config).is_none(),
        "it does not move"
    );
}

#[test]
fn the_fastest_run_that_knows_the_track_is_the_rival() {
    let folder = Folder::new("rival");
    let run = |name: &str, policy: SavedPolicy| {
        folder.write(&format!("{name}/config.yaml"), "name: x\n");
        let run = RunPaths {
            root: folder.0.join(name),
        };
        policy.save(&run.root.join("best_model.json")).unwrap();
        run
    };
    let lost = run("lost", fixed_policy(0.3, 1.0));
    let slow = run("slow", careful_policy(2.0));
    let fast = run("fast", careful_policy(2.4));
    let broken = run("broken", careful_policy(2.4));
    folder.write("broken/best_model.json", "{");
    let track = harbor();
    let (chosen, lap) = rival_among([&broken, &lost, &slow, &fast], &track).unwrap();
    assert_eq!(chosen.root, fast.root);
    assert!((lap.lap_time - 66.67).abs() < 0.01, "{}", lap.lap_time);
    let (chosen, _) = rival_among([&slow, &lost], &track).unwrap();
    assert_eq!(chosen.root, slow.root);
    assert!(rival_among([&broken, &lost], &track).is_none());
}

#[test]
fn medals_change_exactly_at_their_times() {
    let ai = 69.0;
    let of = |lap| Medal::of(lap, ai);
    assert_eq!(of(67.13), Some(Medal::Gold));
    assert_eq!(of(69.0), Some(Medal::Gold));
    assert_eq!(of(69.01), Some(Medal::Silver));
    assert_eq!(of(72.45), Some(Medal::Silver));
    assert_eq!(of(72.46), Some(Medal::Bronze));
    assert_eq!(of(74.0), Some(Medal::Bronze));
    assert_eq!(of(77.28), Some(Medal::Bronze));
    assert_eq!(of(77.29), None);
    // Two times that look the same on screen are the same.
    assert_eq!(of(69.004), Some(Medal::Gold));

    let next = |record| Medal::next(record, ai);
    assert_eq!(next(None), Some(Medal::Bronze));
    assert_eq!(next(Some(80.0)), Some(Medal::Bronze));
    assert_eq!(next(Some(74.0)), Some(Medal::Silver));
    assert_eq!(next(Some(70.0)), Some(Medal::Gold));
    assert_eq!(next(Some(69.0)), None);
}

/// A lap of `length` metres with the seconds each quarter takes.
fn lap(length: f64, quarters: [f64; 4]) -> Record {
    let mut samples = vec![Sample::default()];
    let mut t = 0.0;
    for (k, seconds) in quarters.into_iter().enumerate() {
        for part in 1..=50 {
            samples.push(Sample {
                t: t + seconds * f64::from(part) / 50.0,
                d: length * (k as f64 + f64::from(part) / 50.0) / 4.0,
                ..Sample::default()
            });
        }
        t += seconds;
    }
    Record::from_samples(t, &samples, Signature::of(&harbor()))
}

#[test]
fn the_stretches_say_where_the_time_goes() {
    let length = 1000.0;
    let ai = lap(length, [10.0, 10.0, 10.0, 10.0]);
    let mine = lap(length, [9.0, 10.0, 13.0, 10.0]);
    let parts = compare(&mine, &ai, length);
    assert_eq!(parts.len(), 40);
    assert_eq!((parts[0].from, parts[39].to), (0.0, length));
    let total: f64 = parts.iter().map(|part| part.lost).sum();
    assert!((total - (mine.lap_time - ai.lap_time)).abs() < 1e-9);
    for (k, part) in parts.iter().enumerate() {
        let expected = [-0.1, 0.0, 0.3, 0.0][k / 10];
        assert!((part.lost - expected).abs() < 0.02, "{k}: {}", part.lost);
    }
    // What is lost in a row is one loss, and the worst goes first.
    let zones = losses(&parts);
    assert_eq!(zones.len(), 1);
    assert_eq!((zones[0].from, zones[0].to), (500.0, 750.0));
    assert!((zones[0].lost - 3.0).abs() < 0.02);
    let mine = lap(length, [11.0, 9.0, 13.0, 9.0]);
    let zones = losses(&compare(&mine, &ai, length));
    let from: Vec<f64> = zones.iter().map(|zone| zone.from).collect();
    assert_eq!(from, [500.0, 0.0]);
    assert!(losses(&compare(&ai, &ai, length)).is_empty());
}

#[test]
fn a_recorded_lap_is_the_one_the_time_trial_would_keep() {
    let folder = Folder::new("recorder");
    let track = harbor();
    let mut trial = TimeTrial::new(Arc::clone(&track), RecordStore::new(&folder.0));
    let mut recorder = LapRecorder::default();
    let mut driver = PolicyDriver::new(able(), track, &EnvConfig::default()).unwrap();
    trial.begin(driver.racer(), true);
    recorder.begin(driver.racer());
    while driver.racer().laps() < 2 {
        assert_eq!(driver.restarts, 0);
        driver.step();
        let racer = driver.racer();
        trial.update(racer, true);
        if let Some(lap) = recorder.update(racer) {
            let kept = trial.record.as_ref().unwrap();
            if kept.lap_time == lap.lap_time {
                assert_eq!(kept.samples(), lap.samples());
            }
            assert!(kept.lap_time <= lap.lap_time);
        }
    }
}
