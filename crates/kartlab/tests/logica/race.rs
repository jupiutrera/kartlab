//! The rules of the race against the AI.

use std::path::Path;

use kart_core::env::EnvConfig;
use kart_core::rng::Rng;
use kart_core::trackfile::load_track_file;
use kart_train::policy::{Policy, SavedPolicy};
use kartlab::play::Banner;
use kartlab::play::drivers::Version;
use kartlab::play::session::COUNTDOWN_FRAMES;
use kartlab::play::standings::{
    Controls, DIFFICULTIES, Entrant, HumanRace, RaceOptions, classify, difficulty_of, gap,
    grid_slot, place_of, result_lines,
};

use super::{golden, harbor};

fn options(rivals: usize, laps: u32, difficulty: &str) -> RaceOptions {
    RaceOptions {
        laps,
        rivals,
        difficulty: difficulty_of(difficulty).unwrap(),
        collisions: true,
        kart_ramp: 3,
    }
}

fn race_on(track: &str, options: RaceOptions) -> Result<HumanRace, String> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
    let track = match track {
        "harbor" => harbor(),
        file => load_track_file(&folder.join(file)).unwrap(),
    };
    let version = Version::load(&golden("policy.json")).unwrap();
    HumanRace::new(track, &version, &EnvConfig::default(), options)
}

fn race(rivals: usize, laps: u32, difficulty: &str) -> HumanRace {
    race_on("harbor", options(rivals, laps, difficulty)).unwrap()
}

fn run(race: &mut HumanRace, steps: u32, input: Controls) {
    for _ in 0..steps {
        race.step(input);
    }
}

#[test]
fn an_entrant_counts_each_lap_once_and_finishes_once() {
    let mut e = Entrant::new("IA", 0, false, 1000.0, 2);
    assert_eq!(e.update(-4.0, 0.0), 0);
    assert_eq!(e.update(999.0, 40.0), 0);
    assert_eq!(e.update(1001.0, 41.0), 1);
    assert!(!e.finished() && e.laps_done() == 1);
    assert_eq!(e.lap_time_at(58.0), 17.0);
    assert_eq!(e.update(900.0, 45.0), 0, "back and forth adds no laps");
    assert_eq!(e.update(1005.0, 46.0), 0);
    assert_eq!(e.update(2001.0, 83.0), 1);
    assert_eq!(e.finish_time, Some(83.0));
    assert_eq!(e.update(3500.0, 120.0), 0);
    assert_eq!(e.lap_times().collect::<Vec<_>>(), [41.0, 42.0]);
    assert_eq!(e.best_lap(), Some(41.0));
    assert_eq!(
        e.lap_time_at(500.0),
        42.0,
        "the clock stays on the last lap"
    );
}

#[test]
fn finishers_go_first_by_time_then_the_rest_by_distance() {
    let mut field: Vec<Entrant> = ["near", "far", "slow", "fast"]
        .into_iter()
        .map(|name| Entrant::new(name, 0, false, 1000.0, 3))
        .collect();
    let states = [
        (400.0, 100.0),
        (2500.0, 100.0),
        (3000.0, 100.0),
        (3000.0, 90.0),
    ];
    for (entrant, (distance, time)) in field.iter_mut().zip(states) {
        entrant.update(distance, time);
    }
    assert_eq!(classify(&field), [3, 2, 1, 0]);
    assert_eq!(place_of(&field, 0), 4);
    let rows = result_lines(&field);
    assert!(rows[0].0.starts_with("1º  fast") && rows[2].0.contains("faltan 500 m"));
}

#[test]
fn difficulty_levels_are_ordered_and_the_champion_is_not_limited() {
    assert!(DIFFICULTIES.windows(2).all(|w| w[0].speed < w[1].speed));
    assert_eq!(difficulty_of("campeon").unwrap().speed, 1.0);
    assert_eq!(difficulty_of("imposible"), None);
    assert!(race(1, 1, "campeon").drivers[0].speed_cap.is_none());
    assert!(race(1, 1, "facil").drivers[0].speed_cap.is_some());
}

/// Limited, it would reach the corners without the speed it learnt to drift at.
#[test]
fn an_ai_that_drifts_is_slowed_down_instead_of_limited() {
    let version = Version::new(SavedPolicy {
        steps: 0,
        policy: Policy::new(22, 3, &[8], 0.0, &mut Rng::new(0)),
        reward_scale: None,
    });
    let config = EnvConfig {
        drift: true,
        ..EnvConfig::default()
    };
    let paces = DIFFICULTIES.map(|level| {
        let chosen = options(1, 1, level.key);
        let race = HumanRace::new(harbor(), &version, &config, chosen).unwrap();
        assert!(race.drivers[0].speed_cap.is_none());
        race.drivers[0].racer().pace
    });
    assert!(paces.windows(2).all(|pair| pair[0] < pair[1]), "{paces:?}");
    assert_eq!(paces[3], 1.0);
    assert_eq!(race(1, 1, "facil").drivers[0].racer().pace, 1.0);
}

#[test]
fn the_grid_is_two_by_two_with_the_player_last_and_in_their_own_colour() {
    let (first, second, third) = (grid_slot(0), grid_slot(1), grid_slot(2));
    assert!(first.0 == second.0 && first.0 > third.0 && first.1 == -second.1);
    let race = race(3, 3, "normal");
    assert_eq!((race.drivers.len(), race.entrants.len()), (3, 4));
    assert_eq!(race.me().name, "Tú");
    assert!(
        race.entrants[1..]
            .iter()
            .all(|e| e.distance >= race.me().distance)
    );
    let mut ramps: Vec<usize> = race.entrants.iter().map(|e| e.ramp).collect();
    assert_eq!(ramps[0], 3);
    ramps.sort_unstable();
    ramps.dedup();
    assert_eq!(ramps.len(), 4);
    assert_eq!(race.place, 3, "level with the last AI, and named first");
}

#[test]
fn the_countdown_freezes_everybody_and_a_held_drift_button_waits_for_its_release() {
    let mut race = race(3, 3, "normal");
    let held = Controls {
        steer: 0.0,
        throttle: 1.0,
        drift: true,
    };
    run(&mut race, COUNTDOWN_FRAMES, held);
    assert!(race.steps == 0 && race.human.time == 0.0 && race.human.kart.vx == 0.0);
    assert!(race.drivers.iter().all(|d| d.racer().kart.vx == 0.0));
    run(&mut race, 90, held);
    assert!(race.human.time > 0.0 && race.human.speed() > race.drift.params.entry_speed);
    run(&mut race, 10, Controls { steer: 1.0, ..held });
    assert!(!race.drift.active, "the button was never released");
    let steering = Controls {
        steer: 1.0,
        drift: false,
        ..held
    };
    run(&mut race, 3, steering);
    run(
        &mut race,
        2,
        Controls {
            drift: true,
            ..steering
        },
    );
    assert!(race.drift.active);
}

#[test]
fn a_player_standing_still_is_last_and_the_race_ends_after_the_ai() {
    let mut race = race(2, 1, "campeon");
    let mut finished_at = None;
    while race.ended_at.is_none() {
        race.step(Controls::default());
        assert!(race.time() < 300.0, "the race never ends");
        if finished_at.is_none() && race.entrants[1..].iter().any(Entrant::finished) {
            finished_at = Some(race.time());
        }
    }
    assert!((race.ended_at.unwrap() - finished_at.unwrap() - 25.0).abs() < 0.05);
    assert_eq!(race.final_place, race.entrants.len());
    assert!(race.results.last().unwrap().1);
    assert!(race.results_age() < 0.0);
    run(&mut race, 60, Controls::default());
    assert!(race.results_age() > 0.0);
}

#[test]
fn the_player_on_autopilot_beats_the_easy_ai_and_is_told_about_the_last_lap() {
    let mut race = race(2, 2, "facil");
    race.autopilot_on = true;
    let mut banners = Vec::new();
    while race.ended_at.is_none() {
        race.step(Controls::default());
        assert!(race.time() < 300.0);
        if let Some((banner, _)) = race.banner
            && banners.last() != Some(&banner)
        {
            banners.push(banner);
        }
    }
    assert_eq!(banners, [Banner::LastLap, Banner::Finish]);
    assert!(race.me().finished() && !race.manual());
    assert_eq!(race.final_place, 1);
    assert!(race.results[0].1 && race.results[0].0.starts_with("1º  Tú"));
}

#[test]
fn karts_bump_only_with_collisions_on_and_after_the_start() {
    for collisions in [true, false] {
        let chosen = RaceOptions {
            collisions,
            ..options(1, 3, "normal")
        };
        let mut race = race_on("harbor", chosen).unwrap();
        run(&mut race, COUNTDOWN_FRAMES + 60 * 5, Controls::default());
        let ai = race.drivers[0].racer().kart;
        race.human
            .displace(ai.x - race.human.kart.x, ai.y - race.human.kart.y + 0.8);
        (race.human.kart.vx, race.human.kart.vy) = (0.0, 0.0);
        let gap = |race: &HumanRace| {
            let ai = race.drivers[0].racer().kart;
            (race.human.kart.x - ai.x).hypot(race.human.kart.y - ai.y)
        };
        let before = gap(&race);
        race.bump(1.0); // inside the grace of the start
        assert_eq!(gap(&race), before);
        race.step(Controls::default());
        let pushed = (race.human.kart.vx, race.human.kart.vy) != (0.0, 0.0);
        assert_eq!(pushed, collisions, "collisions {collisions}");
    }
}

/// One passes everywhere 1.5 s after the other, at half the speed or not.
#[test]
fn the_gap_is_the_time_between_two_karts_at_the_same_place() {
    let new = || Entrant::new("IA", 0, false, 1000.0, 2);
    let (mut first, mut second) = (new(), new());
    let place = |time: f64| {
        if time < 20.0 {
            10.0 * time
        } else {
            20.0 * time - 200.0
        }
    };
    for step in 0..3000 {
        let time = f64::from(step) / 60.0;
        first.update(place(time) - 4.0, time);
        second.update(place(time - 1.5) - 4.0, time);
        let (gap, back) = (gap(&first, &second), gap(&second, &first));
        assert_eq!(gap, back);
        // Nothing to say until both have crossed the line.
        assert_eq!(gap.is_some(), second.distance >= 0.0, "{time}");
        assert!(
            gap.is_none_or(|gap| (gap - 1.5).abs() < 0.02),
            "{time}: {gap:?}"
        );
    }
}

#[test]
fn restarting_an_ai_in_place_never_lowers_the_standings() {
    let mut race = race(2, 3, "normal");
    run(&mut race, COUNTDOWN_FRAMES + 30, Controls::default());
    let length = race.human.track.length;
    race.drivers[0].env.racer.progress.distance = length * 1.3;
    race.step(Controls::default());
    let order = classify(&race.entrants);
    let distance = race.entrants[1].distance;
    assert!(order[0] == 1 && distance > length);
    race.drivers[0].restart_here();
    race.step(Controls::default());
    assert_eq!(classify(&race.entrants), order);
    assert!(race.entrants[1].distance >= distance - 2.0);
}

#[test]
fn level_crossings_are_refused_and_the_bridge_keeps_its_two_levels_apart() {
    let refused = race_on("ocho.json", options(1, 1, "normal"));
    assert!(refused.err().unwrap().contains("cruces"));
    let mut race = race_on("ocho_puente.json", options(1, 1, "normal")).unwrap();
    run(&mut race, COUNTDOWN_FRAMES + 20, Controls::default());
    let levels = race.human.track.levels.clone().unwrap();
    let at = |s| kart_core::race::Start {
        s,
        ..Default::default()
    };
    race.human.reset(at(levels.s_over));
    race.drivers[0].env.racer.reset(at(levels.s_under));
    let before = (race.human.kart, race.drivers[0].racer().kart);
    race.bump(500.0);
    assert_eq!((race.human.kart, race.drivers[0].racer().kart), before);
    race.drivers[0].env.racer.reset(at(levels.s_over));
    race.drivers[0].env.racer.kart.x += 0.4;
    race.bump(500.0);
    assert_ne!(race.human.kart, before.0, "on the same level they touch");
}
