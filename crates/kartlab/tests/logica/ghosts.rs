//! The race between versions of an AI.

use kart_core::env::EnvConfig;
use kartlab::play::drivers::{PolicyDriver, Version};
use kartlab::play::ghosts::GhostRace;

use super::{careful_policy, fixed, harbor};

fn race(versions: Vec<Version>, laps: u32) -> GhostRace {
    let driver = |version| PolicyDriver::new(version, harbor(), &EnvConfig::default()).unwrap();
    GhostRace::new(versions.into_iter().map(driver).collect(), laps)
}

fn able() -> Version {
    Version::new(careful_policy(2.4))
}

/// Four karts: the first one starts 11 m behind the line, on the second row.
#[test]
fn a_lap_ends_at_the_line_and_not_at_the_slot_of_the_grid() {
    let still = || fixed(0.0, 0.0);
    let mut race = race(vec![able(), still(), still(), still()], 2);
    let length = harbor().length;
    let mut laps = Vec::new();
    while !race.is_won() {
        let lap = race.entrant(0).laps_done();
        race.step();
        assert!(race.time() < 200.0);
        let s = race.drivers[0].racer().position.s;
        if race.entrant(0).laps_done() > lap {
            assert!(s < 1.0, "the lap ended {:.1} m before the line", length - s);
            laps.push(race.time());
        }
    }
    assert_eq!(laps.len(), 2);
    let entrant = race.entrant(0);
    assert_eq!(entrant.finish_time, Some(laps[1]));
    assert_eq!(entrant.best_lap(), Some(laps[1] - laps[0]));
    assert_eq!(
        race.lap(0),
        2,
        "after the end it goes on showing the last lap"
    );
}

#[test]
fn the_places_are_those_of_the_road_from_the_start() {
    let still = || fixed(0.0, 0.0);
    let mut race = race(vec![able(), still(), still(), still()], 1);
    // The best starts at the back, beside the second one.
    assert_eq!(race.order(), [2, 3, 0, 1]);
    let mut leads = None;
    for _ in 0..60 * 12 {
        race.step();
        let ahead = race.order()[0] == 0;
        let mine = race.drivers[0].race_distance();
        let others = race.drivers[1..].iter().map(PolicyDriver::race_distance);
        assert_eq!(ahead, mine > others.fold(f64::NEG_INFINITY, f64::max));
        if ahead && leads.is_none() {
            leads = Some(race.time());
        }
    }
    assert!(leads.is_some_and(|t| t > 0.5), "{leads:?}");
}

/// It starts its lap again, but the ones it has done are done.
#[test]
fn a_kart_sent_back_to_the_line_keeps_its_laps() {
    let mut race = race(vec![able(), fixed(0.0, 0.0)], 3);
    let length = harbor().length;
    while race.drivers[0].race_distance() < length + 100.0 {
        race.step();
        assert!(race.time() < 100.0);
    }
    race.drivers[0].version = fixed(0.0, 0.0);
    let restarts = race.drivers[0].restarts;
    while race.drivers[0].restarts == restarts {
        race.step();
    }
    assert!((race.drivers[0].race_distance() - length).abs() < 1e-6);
    assert_eq!((race.entrant(0).laps_done(), race.lap(0)), (1, 2));
    assert_eq!(race.order(), [0, 1]);
}
