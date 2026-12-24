//! The screens that only this version has: the swarm and the map of what is lost to the AI.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kart_core::env::EnvConfig;
use kart_core::timetrial::{Record, Sample, Signature};
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::palette::{palette, rgb};
use kart_render::surface::Surface;
use kart_render::ui;
use kart_train::policy::SavedPolicy;
use kartlab::app::{Key, Stage};
use kartlab::play::drivers::Version;
use kartlab::play::swarm::{Fate, PER_GROUP, SECONDS, Swarm};
use kartlab::screens::losses::LossesScreen;
use kartlab::screens::swarm::SwarmScreen;

fn track(name: &str) -> Arc<Track> {
    resolve_track(name).unwrap()
}

/// Four versions of a policy, each one braver than the one before and less sure.
fn versions() -> Vec<Version> {
    let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/policy.json");
    let version = |steps: u64, cruise: f32, log_std: f32| {
        let mut saved = SavedPolicy::load(&golden).unwrap();
        *saved.policy.actor.params.last_mut().unwrap() = cruise;
        saved.policy.log_std = vec![log_std; 2];
        saved.steps = steps;
        Version::new(saved)
    };
    vec![
        version(0, 3.6, 0.7),
        version(30_000, 3.0, 0.0),
        version(300_000, 2.4, -1.0),
        version(1_500_000, 2.0, -3.0),
    ]
}

fn palette_only(picture: &Surface) -> bool {
    let colours = &palette().rgb;
    picture.pixels.iter().all(|pixel| colours.contains(pixel))
}

/// Keep a picture, to look at it.
fn keep(canvas: &Surface, name: &str) {
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/pictures");
    std::fs::create_dir_all(&folder).unwrap();
    canvas
        .magnified(4)
        .save_png(&folder.join(format!("{name}.png")))
        .unwrap();
}

fn swarm_stage() -> Stage {
    let screen = SwarmScreen::new(versions(), track("harbor"), EnvConfig::default());
    Stage::new(Box::new(screen.unwrap()), false)
}

#[test]
fn the_swarm_paints_the_same_picture_every_time() {
    let mut stage = swarm_stage();
    stage.frames(300);
    assert!(palette_only(&stage.canvas));
    keep(&stage.canvas, "swarm_5s");
    let start = Instant::now();
    stage.frames(600);
    let each = start.elapsed().as_secs_f64() * 1000.0 / 600.0;
    println!("{each:.2} ms per frame");
    keep(&stage.canvas, "swarm_15s");
    let mut again = swarm_stage();
    again.frames(900);
    assert!(stage.canvas.pixels == again.canvas.pixels);
}

#[test]
fn a_version_does_not_hide_the_one_that_drives_like_it() {
    // The same AI twice: without lanes only one of them would show.
    let twins = {
        let every = versions();
        let best = every.last().unwrap();
        vec![
            every[0].clone(),
            every[1].clone(),
            best.clone(),
            best.clone(),
        ]
    };
    let screen = SwarmScreen::new(twins, track("plateau"), EnvConfig::default()).unwrap();
    let mut stage = Stage::new(Box::new(screen), false);
    stage.frames(900);
    keep(&stage.canvas, "swarm_twins");
    let count = |ink| {
        let road = &stage.canvas.pixels[320 * 34..320 * 150];
        road.iter().filter(|&&pixel| pixel == rgb(ink)).count()
    };
    let (third, last) = (count(ui::CYAN), count(ui::WHITE));
    assert!(third > 40 && last > 40, "{third} and {last} pixels");
}

#[test]
fn after_five_seconds_the_karts_are_not_a_blob() {
    for name in ["harbor", "canyon", "plateau"] {
        let track = track(name);
        let screen = SwarmScreen::new(versions(), track.clone(), EnvConfig::default()).unwrap();
        let mut swarm = Swarm::new(versions(), &track, &EnvConfig::default()).unwrap();
        (0..300).for_each(|_| swarm.step());
        let places: HashSet<(i32, i32)> = swarm
            .karts
            .iter()
            .filter(|kart| kart.fate != Fate::Waiting)
            .map(|kart| screen.pixel(kart))
            .collect();
        println!("{name}: {} places", places.len());
        assert!(places.len() >= 40, "{name}: {} places", places.len());
    }
}

#[test]
fn the_swarm_ends_and_enter_lets_another_one_loose() {
    let mut stage = swarm_stage();
    stage.press(Key::Enter);
    stage.frames(SECONDS as usize * 60);
    keep(&stage.canvas, "swarm_over");
    let over = stage.canvas.clone();
    stage.frames(30);
    assert!(stage.canvas.pixels == over.pixels, "nothing moves any more");
    stage.press(Key::Enter);
    let mut fresh = swarm_stage();
    fresh.frames(1);
    assert!(stage.canvas.pixels == fresh.canvas.pixels);
    stage.press(Key::Char('j'));
    assert!(stage.is_over());
    assert_eq!(versions().len() * PER_GROUP, 200);
}

/// A lap at `speed(share of the lap)` metres per second.
fn lap(track: &Arc<Track>, speed: impl Fn(f64) -> f64) -> Record {
    let mut samples = vec![Sample::default()];
    let (mut d, mut t) = (0.0, 0.0);
    while d < track.length {
        d += speed(d / track.length) / 60.0;
        t += 1.0 / 60.0;
        samples.push(Sample {
            t,
            d: d.min(track.length),
            ..Sample::default()
        });
    }
    Record::from_samples(t, &samples, Signature::of(track))
}

#[test]
fn the_map_paints_what_is_won_and_what_is_lost() {
    let red = rgb(ui::RED);
    let count = |canvas: &Surface| canvas.pixels.iter().filter(|&&pixel| pixel == red).count();
    for name in ["harbor", "canyon", "plateau"] {
        let track = track(name);
        let ai = lap(&track, |_| 20.0);
        let mine = lap(&track, |share| match (share * 10.0) as u32 {
            1 => 15.0,
            4 => 18.0,
            7 => 16.5,
            2 | 5 | 8 => 26.0,
            _ => 20.0,
        });
        let mut stage = Stage::new(Box::new(LossesScreen::new(&track, &mine, &ai)), false);
        stage.frames(1);
        assert!(palette_only(&stage.canvas));
        keep(&stage.canvas, &format!("losses_{name}"));
        assert!(count(&stage.canvas) > 100, "{name}");
        stage.press(Key::Escape);
        assert!(stage.is_over());

        let mut even = Stage::new(Box::new(LossesScreen::new(&track, &ai, &ai)), false);
        even.frames(1);
        // Only the legend is red.
        assert_eq!(count(&even.canvas), 50, "{name}");
    }
}
