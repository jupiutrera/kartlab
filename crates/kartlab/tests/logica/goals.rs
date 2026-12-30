//! The goals of a circuit: what counts for each one and what is kept of them.

use std::path::Path;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::drift::{DriftState, step_drift};
use kart_core::kart::{DT, KartParams, KartState};
use kart_core::race::{Racer, Start};
use kart_core::timetrial::record_filename;
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{SHOWCASE, eval_track, showcase_track, train_track};
use kart_train::run::RunPaths;
use kartlab::paths::Paths;
use kartlab::play::goals::{Done, Goals, TURBOS, is_big_turbo};
use kartlab::play::rival::rival_among;

use super::{Folder, harbor};

/// Hold a drift for `steps` and let go of it. Whether some step gave a turbo that counts.
fn sweep(steps: usize, launch: f64) -> bool {
    let mut kart = KartState {
        vx: 16.0,
        ..KartState::default()
    };
    let params = KartParams::default();
    let mut drift = DriftState::default();
    let mut big = 0;
    for step in 0..steps + 30 {
        drift.hold = step < steps;
        let before = drift;
        if step == 0 {
            drift.launch(launch);
        }
        step_drift(&mut kart, 0.5, 1.0, false, &params, DT, &mut drift);
        big += u32::from(is_big_turbo(&before, &drift));
    }
    assert!(big <= 1);
    assert_eq!(drift.push_id > 0, steps > 0 || launch > 0.0);
    big == 1
}

#[test]
fn only_the_turbos_of_a_long_drift_count() {
    assert!(!sweep(30, 0.0), "a cyan one");
    assert!(sweep(80, 0.0), "a yellow one");
    assert!(sweep(150, 0.0), "a magenta one");
    assert!(!sweep(0, 1.0), "that of the start");
}

/// The turbo of a drift, as the steps before and after it see it.
fn turbo(charge: f64) -> (DriftState, DriftState) {
    let mut before = DriftState {
        active: true,
        ..DriftState::default()
    };
    let cfg = before.params;
    before.time = cfg.charge_delay + charge * (cfg.full_time - cfg.charge_delay);
    let after = DriftState {
        push_id: 1,
        ..DriftState::default()
    };
    (before, after)
}

#[test]
fn three_turbos_must_be_in_the_same_lap() {
    let folder = Folder::new("goals-turbos");
    let (paths, track) = (Paths::new(&folder.0), harbor());
    let racer = Racer::new(Arc::clone(&track), Start::default());
    let mut goals = Goals::new(&paths, &track);
    let give = |goals: &mut Goals, charge: f64| {
        let (before, after) = turbo(charge);
        goals.follow(&racer, &before, &after)
    };
    assert_eq!(give(&mut goals, 0.5), Some(1));
    assert_eq!(give(&mut goals, 0.1), None);
    assert_eq!(give(&mut goals, 1.0), Some(2));
    goals.on_lap(true);
    assert_eq!(give(&mut goals, 1.0), Some(1), "another lap");
    assert_eq!(give(&mut goals, 1.0), Some(2));
    goals.begin();
    assert_eq!(give(&mut goals, 1.0), Some(1), "started again");
    assert!(!goals.done.turbos);
    give(&mut goals, 1.0);
    assert_eq!(give(&mut goals, 1.0), Some(TURBOS));
    assert!(goals.done.turbos);
    // Kept at once, without waiting for the line.
    assert!(Done::load(&paths, &track).turbos);
}

#[test]
fn a_clean_lap_has_no_grass_and_no_autopilot() {
    let folder = Folder::new("goals-clean");
    let (paths, track) = (Paths::new(&folder.0), harbor());
    let on = |lateral: f64| {
        let start = Start {
            lateral,
            ..Start::default()
        };
        Racer::new(Arc::clone(&track), start)
    };
    let (road, grass) = (on(0.0), on(track.half_width + 1.0));
    let still = DriftState::default();
    let mut goals = Goals::new(&paths, &track);
    goals.follow(&road, &still, &still);
    goals.follow(&grass, &still, &still);
    goals.follow(&road, &still, &still);
    assert!(!goals.on_lap(true), "one step on the grass");
    goals.follow(&road, &still, &still);
    assert!(!goals.on_lap(false), "not a lap of the player");
    assert_eq!(Done::load(&paths, &track), Done::default());
    goals.follow(&road, &still, &still);
    assert!(goals.on_lap(true));
    goals.follow(&road, &still, &still);
    assert!(!goals.on_lap(true), "said only the first time");
    let done = Done {
        clean: true,
        turbos: false,
    };
    assert_eq!(Done::load(&paths, &track), done);
}

#[test]
fn the_goals_are_kept_apart_from_the_record() {
    let folder = Folder::new("goals-file");
    let (paths, track) = (Paths::new(&folder.0), harbor());
    let name = record_filename(&track);
    let load = |text: &str| {
        folder.write(&format!("records/objetivos/{name}"), text);
        Done::load(&paths, &track)
    };
    assert_eq!(
        load(r#"{"clean":true,"turbos":true}"#),
        Done {
            clean: true,
            turbos: true
        }
    );
    // A newer or a damaged file is read as far as it goes.
    assert!(load(r#"{"turbos":true,"other":1}"#).turbos);
    assert_eq!(load("{"), Done::default());
    let other = showcase_track("canyon").unwrap();
    load(r#"{"clean":true}"#);
    assert_eq!(Done::load(&paths, &other), Done::default());
}

#[test]
fn only_what_can_be_done_is_a_goal() {
    let names = |done: Done, gold, turbos| -> Vec<&str> {
        let list = done.list(gold, turbos);
        list.into_iter().map(|(name, _)| name).collect()
    };
    let nothing = Done::default();
    let all = ["Oro", "Sin hierba", "3 turbos"];
    assert_eq!(names(nothing, Some(false), true), all);
    assert_eq!(names(nothing, Some(true), false), all[..2]);
    assert_eq!(names(nothing, None, false), all[1..2]);
    // What is done stays on the list.
    let turbos = Done {
        turbos: true,
        ..nothing
    };
    assert_eq!(names(turbos, None, false), all[1..]);
    assert_eq!(
        turbos.list(Some(true), true),
        [("Oro", true), ("Sin hierba", false), ("3 turbos", true)]
    );
}

/// The AI of the game does the three turbos on the circuits of the game, so the goal is there. The
/// autopilot, which never drifts, does none.
#[test]
fn the_three_turbos_can_be_done_on_the_circuits_of_the_game() {
    let run = RunPaths {
        root: Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/ia/de-serie"),
    };
    let showcase = SHOWCASE.iter().map(|design| showcase_track(design.key));
    let mut tracks: Vec<Arc<Track>> = showcase.flatten().collect();
    tracks.extend((0..3).map(|index| eval_track(index).unwrap()));
    tracks.push(train_track(1000, &TrackParams::default()).unwrap());
    for track in tracks {
        let (_, laps) = rival_among([&run], &track).unwrap();
        assert!(laps.turbos >= TURBOS, "{}: {}", track.name, laps.turbos);
    }
    let mut racer = Racer::new(harbor(), Start::default());
    let pilot = Autopilot::new(&racer.track, &racer.params);
    let mut drift = DriftState::default();
    while racer.laps() == 0 {
        let before = drift;
        let (steer, throttle) = pilot.act(&racer);
        racer.step_drifting(steer, throttle, &mut drift);
        assert!(!is_big_turbo(&before, &drift));
    }
}
