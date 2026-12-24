//! When the player is told to be going the wrong way round.

use std::f64::consts::PI;

use kart_core::autopilot::Autopilot;
use kart_core::race::{Racer, Start};
use kart_core::tracksets::resolve_track;
use kartlab::play::wrongway::WrongWay;

use super::harbor;

/// `seconds` of a kart that starts like this, always with the same throttle.
fn drive(start: Start, throttle: f64, seconds: f64) -> (Racer, WrongWay) {
    let mut racer = Racer::new(harbor(), start);
    let mut wrong_way = WrongWay::default();
    for _ in 0..(seconds * 60.0) as u32 {
        racer.step(0.0, throttle);
        wrong_way.follow(&racer);
    }
    (racer, wrong_way)
}

const BACKWARDS: Start = Start {
    s: 60.0,
    lateral: 0.0,
    heading_offset: PI,
    speed: 10.0,
};

#[test]
fn it_is_said_after_a_second_and_until_the_kart_turns_round() {
    assert_eq!(drive(BACKWARDS, 1.0, 0.9).1.age(), None);
    let (mut racer, mut wrong_way) = drive(BACKWARDS, 1.0, 1.5);
    assert!(wrong_way.age().is_some_and(|age| (0.4..0.6).contains(&age)));
    // Stopped it still looks the wrong way.
    for _ in 0..240 {
        racer.step(0.0, 0.0);
        wrong_way.follow(&racer);
    }
    assert!(wrong_way.age().is_some());
    racer.kart.heading += PI;
    wrong_way.follow(&racer);
    assert_eq!(wrong_way.age(), None);
}

#[test]
fn backing_out_of_a_wall_or_standing_still_is_not_the_wrong_way() {
    let ahead = Start {
        speed: 0.0,
        heading_offset: 0.0,
        ..BACKWARDS
    };
    let (racer, wrong_way) = drive(ahead, -1.0, 3.0);
    assert!(racer.speed() < -2.0 && wrong_way.age().is_none());
    let still = Start {
        speed: 0.0,
        ..BACKWARDS
    };
    assert_eq!(drive(still, 0.0, 3.0).1.age(), None);
    // Far from the road there is no right way.
    let lost = Start {
        lateral: -45.0,
        ..BACKWARDS
    };
    assert_eq!(drive(lost, 1.0, 1.5).1.age(), None);
}

/// Also where the road crosses itself: the other way over the crossing is not this one.
#[test]
fn a_good_lap_is_never_the_wrong_way() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tracks/");
    for name in ["canyon", "ocho.json", "ocho_puente.json"] {
        let choice = match name.ends_with(".json") {
            true => format!("{root}{name}"),
            false => name.to_owned(),
        };
        let track = resolve_track(&choice).unwrap();
        let mut racer = Racer::new(track.clone(), Start::default());
        let pilot = Autopilot::new(&track, &racer.params);
        let mut wrong_way = WrongWay::default();
        while racer.laps() < 1 && racer.time < 120.0 {
            let (steer, throttle) = pilot.act(&racer);
            racer.step(steer, throttle);
            wrong_way.follow(&racer);
            assert_eq!(wrong_way.age(), None, "{name}: {}", racer.position.s);
        }
        assert_eq!(racer.laps(), 1, "{name}");
    }
}
