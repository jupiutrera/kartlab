//! The view from above against what Python painted.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use kart_core::drift::DriftState;
use kart_core::kart::KartState;
use kart_core::race::WORLD_MARGIN;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::palette::rgb;
use kart_render::surface::Surface;
use kart_render::topdown::{TopDownView, TopKart, TrackMap};
use serde::Deserialize;

#[derive(Deserialize)]
struct Recorded {
    track: String,
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
struct Scene {
    follow: bool,
    size: (i32, i32),
    camera: (f64, f64),
    /// Pixel of the camera point.
    at: (f64, f64),
    /// x, y, heading, ink, lift, height of the road, sweep.
    karts: Vec<(f64, f64, f64, u8, f64, f64, Sweep)>,
    trail: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
struct Sweep {
    active: bool,
    direction: f64,
    time: f64,
    push_left: f64,
    push_total: f64,
    push_speed: f64,
    push_id: u32,
}

impl Sweep {
    fn state(&self) -> DriftState {
        DriftState {
            active: self.active,
            direction: self.direction,
            time: self.time,
            push_left: self.push_left,
            push_total: self.push_total,
            push_speed: self.push_speed,
            push_id: self.push_id,
            ..DriftState::default()
        }
    }
}

fn track(choice: &str) -> Arc<Track> {
    if choice.ends_with(".json") {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(choice);
        resolve_track(file.to_str().expect("the path is text")).expect("a valid track")
    } else {
        resolve_track(choice).expect("a known track")
    }
}

fn recorded(name: &str) -> Recorded {
    let mut all: BTreeMap<String, Recorded> = common::golden_json("topdown.json");
    all.remove(name).expect("the track was recorded")
}

fn check(name: &str) {
    let recorded = recorded(name);
    let track = track(&recorded.track);
    let rows = recorded.scenes.len().div_ceil(2) as i32;
    let mut sheet = Surface::new(640, 180 * rows);
    let mut views: BTreeMap<(i32, i32), TopDownView> = BTreeMap::new();
    for (number, scene) in recorded.scenes.iter().enumerate() {
        let view = views
            .entry(scene.size)
            .or_insert_with(|| TopDownView::new(&track, scene.size));
        let sweeps: Vec<DriftState> = scene.karts.iter().map(|k| k.6.state()).collect();
        let karts: Vec<TopKart> = scene
            .karts
            .iter()
            .zip(&sweeps)
            .map(|(&(x, y, heading, ink, lift, road, _), drift)| TopKart {
                kart: KartState {
                    x,
                    y,
                    heading,
                    ..KartState::default()
                },
                colour: rgb(ink),
                lift,
                drift: Some(drift),
                road,
            })
            .collect();
        let mut tile = Surface::new(320, 180);
        view.draw(&mut tile, &karts, scene.camera, scene.follow, &scene.trail);
        assert_eq!(tile.clip(), tile.rect(), "the clip is put back");
        let at = view.to_screen(scene.camera.0, scene.camera.1);
        assert!(
            (at.0 - scene.at.0).abs() < 1e-9 && (at.1 - scene.at.1).abs() < 1e-9,
            "scene {number}: {at:?}"
        );
        sheet.blit(&tile, 320 * (number as i32 % 2), 180 * (number as i32 / 2));
    }
    let size = (320, 180);
    let ppm = f64::from(size.1) / 90.0;
    let map = TrackMap::new(&track, ppm, WORLD_MARGIN, true);
    common::assert_picture(&map.surface, &format!("map_{name}.png"), 0);
    common::assert_picture(&sheet, &format!("topdown_{name}.png"), 0);
}

#[test]
fn a_plain_circuit_looks_as_python_painted_it() {
    check("harbor");
}

#[test]
fn a_generated_circuit_looks_as_python_painted_it() {
    check("eval7");
}

#[test]
fn a_flat_crossing_looks_as_python_painted_it() {
    check("eight");
}

#[test]
fn a_bridge_and_its_tunnel_look_as_python_painted_them() {
    check("bridge");
}

#[test]
fn the_edge_line_stops_where_the_other_road_covers_it() {
    let track = track("tracks/ocho.json");
    let map = TrackMap::new(&track, 4.0, 20.0, false);
    let crossing = &track.crossings[0];
    let edge = |distance: f64| {
        let (x, y, _) = track.pose_at(crossing.s_a + distance, track.half_width - 0.15);
        let (px, py) = map.to_px(x, y);
        map.surface
            .get(px.round_ties_even() as i32, py.round_ties_even() as i32)
    };
    const EDGE: u32 = 0x00E2_E4DC;
    assert_ne!(edge(0.0), EDGE, "no line across the other road");
    assert!((0..40).any(|step| edge(20.0 + 0.5 * f64::from(step)) == EDGE));
}

#[test]
fn karts_in_the_tunnel_are_hidden_from_above() {
    let track = track("tracks/ocho_puente.json");
    let levels = track.levels.as_ref().expect("a bridge");
    let kart = |s: f64| {
        let (x, y, heading) = track.pose_at(s, 0.0);
        KartState {
            x,
            y,
            heading,
            ..KartState::default()
        }
    };
    let mut on_bridge = TopKart::new(kart(levels.s_over), rgb(16));
    on_bridge.road = levels.deck_height;
    let camera = (on_bridge.kart.x, on_bridge.kart.y);
    let mut view = TopDownView::new(&track, (320, 180));
    let mut paint = |karts: &[TopKart]| {
        let mut canvas = Surface::new(320, 180);
        view.draw(&mut canvas, karts, camera, true, &[]);
        canvas.pixels
    };
    let alone = paint(&[on_bridge]);
    let under = TopKart::new(kart(levels.s_under), rgb(47));
    assert_eq!(alone, paint(&[on_bridge, under]));
    let outside = TopKart::new(kart(levels.s_under - 25.0), rgb(47));
    assert_ne!(alone, paint(&[on_bridge, outside]));
}
