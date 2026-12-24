//! What the simulation promises, whatever its numbers.

mod bridge;
mod contact;
mod crossings;
mod driving;
mod environment;
mod files;
mod kart;
mod pins;
mod progress;
mod sensors;
mod time_trial;
mod tracks;

use std::path::Path;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::race::{Racer, Start};
use kart_core::track::Track;
use kart_core::trackfile::load_track_file;
use kart_core::tracksets::showcase_track;

fn harbor() -> Arc<Track> {
    showcase_track("harbor").unwrap()
}

/// A track of the repository's `tracks` folder.
fn track_file(name: &str) -> Arc<Track> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
    load_track_file(&folder.join(name)).unwrap()
}

fn racer_at(track: &Arc<Track>, s: f64, speed: f64) -> Racer {
    let start = Start {
        s,
        speed,
        ..Start::default()
    };
    Racer::new(track.clone(), start)
}

/// Let the autopilot drive `laps` laps, calling `check` after each step.
fn drive_laps(track: &Arc<Track>, laps: u32, mut check: impl FnMut(&Racer)) -> Racer {
    let mut racer = Racer::new(track.clone(), Start::default());
    let pilot = Autopilot::new(track, &racer.params);
    while racer.laps() < laps {
        assert!(racer.time < 120.0 * f64::from(laps), "the lap never ends");
        let (steer, throttle) = pilot.act(&racer);
        racer.step(steer, throttle);
        check(&racer);
    }
    racer
}

/// Point the kart along `heading` keeping its speed: a sharp turn, in one step.
fn turn_onto(racer: &mut Racer, heading: f64) {
    let speed = racer.speed();
    racer.kart.heading = heading;
    racer.kart.vx = speed * heading.cos();
    racer.kart.vy = speed * heading.sin();
}
