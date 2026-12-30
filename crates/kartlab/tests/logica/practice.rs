//! Going over a stretch: where the attempts start, what their times are and when they end.

use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::kart::DT;
use kart_core::race::{Racer, Start};
use kart_core::timetrial::Record;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kartlab::play::practice::{BestLap, Event, Practice};
use kartlab::play::rival::{LapRecorder, Stretch, compare};

/// The laps that the autopilot drives, from standstill.
fn laps(track: &Arc<Track>, count: usize) -> Vec<Record> {
    let mut racer = Racer::new(Arc::clone(track), Start::default());
    let pilot = Autopilot::new(track, &racer.params);
    let mut recorder = LapRecorder::default();
    recorder.begin(&racer);
    let mut laps = Vec::new();
    while laps.len() < count {
        let (steer, throttle) = pilot.act(&racer);
        racer.step(steer, throttle);
        laps.extend(recorder.update(&racer));
    }
    laps
}

/// The stretch between two shares of the lap, with what is lost there.
fn stretch(track: &Track, mine: &Record, ai: &Record, from: f64, to: f64) -> Stretch {
    let parts = compare(mine, ai, track.length);
    let at = |share: f64| (share * parts.len() as f64).round() as usize;
    let inside = &parts[at(from)..at(to)];
    Stretch {
        from: inside[0].from,
        to: inside[inside.len() - 1].to,
        lost: inside.iter().map(|part| part.lost).sum(),
    }
}

/// One attempt driven by the autopilot: the time, and how long it took to come to the stretch.
fn attempt(practice: &mut Practice, racer: &mut Racer) -> (f64, f64) {
    let pilot = Autopilot::new(&racer.track, &racer.params);
    racer.reset(practice.begin());
    let mut arrival = 0.0;
    for _ in 0..60 * 120 {
        let (steer, throttle) = pilot.act(racer);
        racer.step(steer, throttle);
        match practice.follow(racer) {
            Some(Event::Enter) => arrival = racer.time,
            Some(Event::Done { time, .. }) => return (time, arrival),
            None => {}
        }
    }
    panic!("the attempt never ends");
}

#[test]
fn an_attempt_starts_where_the_player_was_and_is_timed_as_their_lap() {
    for name in ["harbor", "canyon", "tracks/ocho_puente.json"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let track = if name.ends_with(".json") {
            kart_core::trackfile::load_track_file(&path.join(name)).unwrap()
        } else {
            resolve_track(name).unwrap()
        };
        let driven = laps(&track, 2);
        let best = BestLap {
            lap: driven[1].clone(),
            before: Some(driven[0].clone()),
        };
        // In the middle, next to the line on both sides of it, and up to the line.
        for (from, to) in [(0.4, 0.5), (0.0, 0.1), (0.03, 0.12), (0.9, 1.0)] {
            let zone = stretch(&track, &best.lap, &driven[0], from, to);
            let mut practice = Practice::new(&track, zone, 1, best.clone(), driven[0].clone());
            assert!((practice.mine - practice.ai - zone.lost).abs() < 1e-9);
            let mut racer = Racer::new(Arc::clone(&track), practice.begin());
            // On top of the ghost and as fast as it was.
            let (lap, time) = practice.my_ghost();
            let (x, y, heading) = lap.pose_at(time);
            let gap = (racer.kart.x - x).hypot(racer.kart.y - y);
            assert!(gap < 0.05, "{name} {from}: {gap} m from the ghost");
            assert!((racer.kart.heading - heading).sin().abs() < 0.02);
            assert!(racer.speed() > 5.0, "{name} {from}: {}", racer.speed());
            // The AI goes past the same place at the same time.
            let (lap, time) = practice.ai_ghost();
            let (x, y, _) = lap.pose_at(time);
            let gap = (racer.kart.x - x).hypot(racer.kart.y - y);
            assert!(gap < 6.0, "{name} {from}: {gap} m from the AI");
            // Driven the same way, it takes the same.
            let (time, arrival) = attempt(&mut practice, &mut racer);
            assert!((2.9..=6.1).contains(&arrival), "{name} {from}: {arrival}");
            let off = time - practice.mine;
            assert!(off.abs() < 0.06, "{name} {from}: {off} s off");
        }
    }
}

#[test]
fn a_lap_from_standstill_is_gone_over_from_standstill() {
    let track = resolve_track("harbor").unwrap();
    let driven = laps(&track, 1);
    let best = BestLap {
        lap: driven[0].clone(),
        before: None,
    };
    let zone = stretch(&track, &best.lap, &driven[0], 0.0, 0.1);
    let mut practice = Practice::new(&track, zone, 1, best, driven[0].clone());
    let mut racer = Racer::new(Arc::clone(&track), practice.begin());
    assert!(racer.speed().abs() < 1.0 && racer.position.s < 1.0);
    assert_eq!(practice.time(), 0.0);
    let (time, arrival) = attempt(&mut practice, &mut racer);
    assert_eq!(arrival, 0.0, "the time runs from the start");
    assert!((time - practice.mine).abs() < 0.06, "{time}");
}

/// The first lap of the player ended on the grass or against the traffic: the attempt does not.
#[test]
fn an_attempt_never_starts_on_the_grass() {
    let track = resolve_track("harbor").unwrap();
    let driven = laps(&track, 2);
    // The same lap, off the road from second 8 to second 12.
    let samples: Vec<_> = driven[1]
        .samples()
        .iter()
        .map(|sample| {
            let mut sample = *sample;
            if (8.0..12.0).contains(&sample.t) {
                sample.x -= 2.0 * track.width * sample.heading.sin();
                sample.y += 2.0 * track.width * sample.heading.cos();
            }
            sample
        })
        .collect();
    let lap = Record::from_samples(driven[1].lap_time, &samples, driven[1].signature.clone());
    let best = BestLap {
        lap,
        before: Some(driven[0].clone()),
    };
    // In time to go back to the road before it, and with nothing but grass in reach.
    let at = |t: f64| {
        let next = samples.iter().find(|sample| sample.t >= t).unwrap();
        next.d
    };
    for (arrival, from_the_ghost) in [(13.0, true), (14.5, false)] {
        let zone = Stretch {
            from: at(arrival),
            to: at(20.0),
            lost: 0.0,
        };
        let mut practice = Practice::new(&track, zone, 1, best.clone(), driven[1].clone());
        let racer = Racer::new(Arc::clone(&track), practice.begin());
        assert!(!racer.on_grass() && racer.speed() >= 5.0, "{arrival}");
        let (lap, time) = practice.my_ghost();
        let (x, y, _) = lap.pose_at(time);
        let near = (racer.kart.x - x).hypot(racer.kart.y - y) < 0.05;
        assert_eq!(near, from_the_ghost, "{arrival}");
    }
}

#[test]
fn the_attempts_are_counted_and_the_best_one_stays() {
    let track = resolve_track("harbor").unwrap();
    let driven = laps(&track, 2);
    let best = BestLap {
        lap: driven[1].clone(),
        before: Some(driven[0].clone()),
    };
    let mut zone = stretch(&track, &best.lap, &best.lap, 0.4, 0.5);
    zone.lost = 0.5;
    let mut practice = Practice::new(&track, zone, 1, best, driven[1].clone());
    let mut racer = Racer::new(Arc::clone(&track), practice.begin());
    // Straight to the end of the stretch in so many seconds, always on the road.
    let mut run = |practice: &mut Practice, seconds: f64| {
        racer.reset(practice.begin());
        let start = racer.position.s;
        let mut events = Vec::new();
        while !practice.is_over() {
            racer.time += DT;
            racer.progress.distance = if racer.time < 3.0 {
                (zone.from - start) * racer.time / 3.0
            } else {
                zone.from - start + (zone.to - zone.from) * (racer.time - 3.0) / seconds
            };
            events.extend(practice.follow(&racer));
        }
        events
    };
    let mine = practice.mine;
    let mut last = |practice: &mut Practice, seconds: f64| {
        let events = run(practice, seconds);
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(events[0], Event::Enter);
        let Event::Done { time, best, beaten } = events[1] else {
            panic!("{events:?}");
        };
        assert!((time - seconds).abs() < 1e-3, "{time} {seconds}");
        (best, beaten)
    };
    assert_eq!(practice.attempt, 1);
    assert_eq!(last(&mut practice, mine + 0.3), (false, false));
    assert_eq!(practice.attempt, 1, "until the next one starts");
    assert_eq!(last(&mut practice, mine - 0.2), (true, false));
    assert_eq!(practice.attempt, 2);
    assert_eq!(last(&mut practice, mine - 0.1), (false, false));
    assert_eq!(last(&mut practice, mine - 0.5), (true, true));
    assert_eq!(last(&mut practice, mine - 0.6), (true, false), "only once");
    assert!((practice.best.unwrap() - (mine - 0.6)).abs() < 1e-3);
    // Started again half way, it is still the same attempt.
    practice.begin();
    assert_eq!(practice.attempt, 6);
    practice.begin();
    assert_eq!(practice.attempt, 6);
}
