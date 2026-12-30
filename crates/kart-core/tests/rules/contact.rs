//! Karts bumping into each other: soft, and never through one another.

use std::f64::consts::{FRAC_PI_2, PI};

use kart_core::contact::{
    Body, Contact, MAX_DV_CONTACT, MAX_DV_STEP, PairState, START_GRACE, resolve,
};
use kart_core::kart::{DT, KartState};
use kart_core::race::Racer;

use crate::{harbor, racer_at};

/// Karts are two circles of 0.6 m, 0.45 m ahead of and behind the centre.
const TOUCH: f64 = 1.2;

fn body(x: f64, y: f64, heading: f64, speed: f64) -> Body {
    let mut kart = KartState::at(x, y, heading);
    kart.vx = speed * heading.cos();
    kart.vy = speed * heading.sin();
    Body {
        kart,
        level_z: 0.0,
        grace_until: 0.0,
    }
}

fn bump(human: &Body, ai: &Body) -> Option<Contact> {
    resolve(human, ai, &mut PairState::default(), 100.0, DT)
}

fn closest_circles(a: &KartState, b: &KartState) -> f64 {
    let circles = |k: &KartState| {
        [0.45, -0.45].map(|d| [k.x + d * k.heading.cos(), k.y + d * k.heading.sin()])
    };
    let mut closest = f64::INFINITY;
    for p in circles(a) {
        for q in circles(b) {
            closest = closest.min((p[0] - q[0]).hypot(p[1] - q[1]));
        }
    }
    closest
}

/// Both karts go straight on, bumping. The smallest gap between their circles.
fn run(human: &mut Body, ai: &mut Body, throttle: f64) -> f64 {
    let mut pair = PairState::default();
    let mut closest = f64::INFINITY;
    for i in 0..240 {
        for kart in [&mut human.kart, &mut ai.kart] {
            kart.x += kart.vx * DT;
            kart.y += kart.vy * DT;
        }
        closest = closest.min(closest_circles(&human.kart, &ai.kart));
        if let Some(contact) = resolve(human, ai, &mut pair, 100.0 + f64::from(i) * DT, DT) {
            for (kart, push, dv) in [
                (&mut human.kart, contact.push_human, contact.dv_human),
                (&mut ai.kart, contact.push_ai, contact.dv_ai),
            ] {
                kart.x += push[0];
                kart.y += push[1];
                kart.vx += dv[0];
                kart.vy += dv[1];
            }
        }
        human.kart.vx += throttle * DT;
    }
    closest
}

#[test]
fn karts_never_go_through_each_other() {
    for closing in [2.0, 10.0, 24.0, 40.0, 52.0] {
        let (mut human, mut ai) = (body(-12.0, 0.0, 0.0, closing), body(0.0, 0.0, 0.0, 0.0));
        assert!(run(&mut human, &mut ai, 0.0) >= 0.8 * TOUCH);
        assert!(human.kart.x < ai.kart.x, "from behind at {closing} m/s");
    }
    for ai_speed in [0.0, 12.0, 23.0] {
        let (mut human, mut ai) = (body(-9.0, 0.0, 0.0, 24.0), body(0.0, 0.0, 0.0, ai_speed));
        assert!(run(&mut human, &mut ai, 14.0) >= 0.8 * TOUCH);
        assert!(human.kart.x < ai.kart.x, "pushing a kart at {ai_speed} m/s");
    }
    for speed in [5.0, 13.0, 26.0] {
        let (mut human, mut ai) = (body(-15.0, 0.0, 0.0, speed), body(15.0, 0.0, PI, speed));
        assert!(run(&mut human, &mut ai, 0.0) >= 0.8 * TOUCH);
        assert!(human.kart.x < ai.kart.x, "head on at {speed} m/s");
    }
    for speed in [8.0, 26.0] {
        let (mut human, mut ai) = (body(0.0, -10.0, FRAC_PI_2, speed), body(0.0, 0.0, 0.0, 0.0));
        assert!(run(&mut human, &mut ai, 0.0) >= 0.8 * TOUCH);
        assert!(human.kart.y < ai.kart.y, "broadside at {speed} m/s");
    }
}

#[test]
fn a_bump_stops_the_approach_without_bouncing_and_spares_the_ai() {
    let (human, ai) = (body(0.0, 0.0, 0.0, 20.0), body(1.0, 0.0, 0.0, 0.0));
    let contact = bump(&human, &ai).unwrap();
    assert!((contact.dv_ai[0] - MAX_DV_STEP).abs() < 1e-12);
    let (human_speed, ai_speed) = (20.0 + contact.dv_human[0], contact.dv_ai[0]);
    assert!((human_speed - ai_speed).abs() < 1e-9);

    // Glued to it and closing in for two seconds, the AI still takes a bounded total.
    let mut pair = PairState::default();
    let pushed: f64 = (0..120)
        .map(|_| resolve(&human, &ai, &mut pair, 100.0, DT).unwrap().dv_ai[0])
        .sum();
    assert!((pushed - MAX_DV_CONTACT).abs() < 1e-9);
}

#[test]
fn karts_apart_at_other_heights_or_in_a_grace_window_do_not_touch() {
    let human = body(0.0, 0.0, 0.0, 0.0);
    assert!(bump(&human, &body(1.0, 0.0, 0.0, 0.0)).is_some());
    assert!(bump(&human, &body(3.0, 0.0, 0.0, 0.0)).is_none());
    let above = Body {
        level_z: 3.5,
        ..body(1.0, 0.0, 0.0, 0.0)
    };
    assert!(bump(&human, &above).is_none());
    let starting = Body {
        grace_until: START_GRACE,
        ..body(1.0, 0.0, 0.0, 0.0)
    };
    let at = |now| resolve(&human, &starting, &mut PairState::default(), now, DT);
    assert!(at(START_GRACE - 0.1).is_none() && at(START_GRACE + 0.1).is_some());
}

#[test]
fn a_nudge_moves_the_kart_and_its_place_on_the_track() {
    let track = harbor();
    let mut racer: Racer = racer_at(&track, 100.0, 0.0);
    let (x, y, _) = track.pose_at(100.0, 0.0);
    racer.displace(0.0, 0.5);
    assert!(((racer.kart.x - x).hypot(racer.kart.y - y) - 0.5).abs() < 1e-9);
    assert!((racer.position.s - 100.0).abs() < 2.0 && !racer.on_grass());
    let (x, y, _) = track.pose_at(100.0, track.half_width + 3.0);
    racer.displace(x - racer.kart.x, y - racer.kart.y);
    assert!(racer.on_grass());
}

/// Two stretches can pass close to each other. A kart pushed onto the other one has not driven
/// what there is between them.
#[test]
fn a_nudge_onto_another_stretch_earns_nothing() {
    let track = harbor();
    let mut racer = racer_at(&track, 100.0, 0.0);
    let mut nudge = |s: f64| {
        let (x, y, _) = track.pose_at(s, 0.0);
        racer.displace(x - racer.kart.x, y - racer.kart.y);
        assert!((racer.position.s - s).abs() < 0.1);
        racer.step(0.0, 0.0)
    };
    assert!((nudge(101.0) - 1.0).abs() < 0.1, "along the road it counts");
    for s in [300.0, 101.0] {
        assert_eq!(nudge(s), 0.0);
    }
    assert!(
        (nudge(102.0) - 1.0).abs() < 0.1,
        "and from there on, as always"
    );
    assert!((racer.progress.distance - 2.0).abs() < 0.1);
}
