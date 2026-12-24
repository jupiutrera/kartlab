//! The AI against the clock: its lap, the medals and where the player loses time.

use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::timetrial::{Record, RecordStore, Sample, Signature, TimeTrial};
use kart_train::policy::SavedPolicy;
use kart_train::run::RunPaths;
use kartlab::play::drivers::{PolicyDriver, Version};
use kartlab::play::rival::{
    LapRecorder, Medal, RivalLaps, best_laps, compare, losses, rival_among,
};

use super::{Folder, careful_policy, fixed, fixed_policy, harbor};

fn able() -> Version {
    Version::new(careful_policy(2.0))
}

#[test]
fn only_an_ai_that_knows_the_track_has_laps() {
    let config = EnvConfig::default();
    let of = |version: &Version| best_laps(version, &harbor(), &config);
    let laps = of(&able()).expect("this policy laps harbor");
    assert_eq!(Some(&laps), of(&able()).as_ref());
    assert!(of(&fixed(0.3, 1.0)).is_none(), "it leaves the road");
    assert!(of(&fixed(0.0, 0.0)).is_none(), "it does not move");
}

#[test]
fn the_first_lap_of_the_ai_starts_from_standstill_beside_the_player() {
    let track = harbor();
    let laps = best_laps(&able(), &track, &EnvConfig::default()).unwrap();
    let speed = |done: u32, t: f64| {
        let lap = laps.after(done);
        let ((x0, y0, _), (x1, y1, _)) = (lap.pose_at(t), lap.pose_at(t + 0.1));
        (x1 - x0).hypot(y1 - y0) / 0.1
    };
    assert!(speed(0, 0.0) < 1.5, "{}", speed(0, 0.0));
    assert!(speed(1, 0.0) > 8.0 && speed(2, 0.0) > 8.0);
    // On the line, level with the player and not on top of them.
    let (x, y, _) = laps.after(0).pose_at(0.0);
    let start = track.locate(x, y);
    assert!(start.s < 0.1 || start.s > track.length - 0.1);
    assert!((start.lateral - 2.0).abs() < 0.05, "{}", start.lateral);
}

#[test]
fn the_three_laps_of_the_ai_are_the_first_and_its_two_best() {
    let drive = |times: &[f64]| {
        let laps = times.iter().map(|time| lap(1000.0, [time / 4.0; 4]));
        RivalLaps::choose(laps.collect())
    };
    let laps = drive(&[45.0, 41.0, 39.5, 43.0, 40.0]).unwrap();
    let times: Vec<f64> = (0..5).map(|done| laps.after(done).lap_time).collect();
    assert_eq!(times, [45.0, 40.0, 39.5, 39.5, 39.5]);
    assert_eq!(laps.best().lap_time, 39.5);
    assert_eq!(laps.total(), 124.5);
    // The first one is never compared with the others, however fast it is.
    assert_eq!(drive(&[30.0, 41.0, 40.0]).unwrap().best().lap_time, 40.0);
    assert!(drive(&[45.0, 41.0]).is_none());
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
    let (chosen, laps) = rival_among([&broken, &lost, &slow, &fast], &track).unwrap();
    assert_eq!(chosen.root, fast.root);
    let lap = laps.best();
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
pub fn lap(length: f64, quarters: [f64; 4]) -> Record {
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
    // One who loses everywhere still has a worst place, and not the whole lap.
    let mine = lap(length, [11.0, 12.0, 14.0, 11.0]);
    let zones = losses(&compare(&mine, &ai, length));
    assert_eq!((zones[0].from, zones[0].to), (500.0, 750.0));
    assert!(zones.iter().all(|zone| zone.to - zone.from <= 250.0));
    let total: f64 = zones.iter().map(|zone| zone.lost).sum();
    assert!((total - 8.0).abs() < 1e-6, "{total}");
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
