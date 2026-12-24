//! The bridge and the tunnel against what Python painted of them.

mod common;

use std::path::Path;
use std::sync::Arc;

use kart_core::kart::KartState;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::bridge::{BridgePart, BridgeRenderer};
use kart_render::camera::{BROADCAST, CHASE, Camera, CameraKind, CameraPose, Projection};
use kart_render::palette::{Variant, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use serde::Deserialize;

#[derive(Deserialize)]
struct Recorded {
    columns: i32,
    views: Vec<View>,
}

#[derive(Deserialize)]
struct View {
    name: String,
    lens: String,
    variant: String,
    pose: [f64; 4],
    parts: Vec<(f64, i32)>,
    inside: bool,
    bias: f64,
}

fn bridge_track() -> Arc<Track> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks/ocho_puente.json");
    resolve_track(file.to_str().expect("the path is text")).expect("a valid track")
}

#[test]
fn the_bridge_is_painted_as_python_painted_it_from_everywhere() {
    let recorded: Recorded = common::golden_json("bridge.json");
    assert!(recorded.views.len() >= 60);
    let rows = (recorded.views.len() as i32 + recorded.columns - 1) / recorded.columns;
    let mut sheet = Surface::new(320 * recorded.columns, 180 * rows);
    let theirs = Surface::load_png(&common::golden("bridge.png")).expect("the picture");
    let mut bridge = BridgeRenderer::new(&bridge_track(), (0.55, -0.35));
    let mut tile = Surface::new(320, 180);
    let mut wrong = Vec::new();
    for (number, view) in recorded.views.iter().enumerate() {
        let lens = if view.lens == "chase" {
            CHASE
        } else {
            BROADCAST
        };
        let [x, y, heading, z] = view.pose;
        let pose = CameraPose {
            x,
            y,
            heading,
            z,
            ..CameraPose::default()
        };
        bridge.set_variant(Variant::from_key(&view.variant).expect("a variant"));
        let mut parts: Vec<BridgePart> = Vec::new();
        bridge.prepare(&pose, &Projection::new(320, 180, lens), &mut parts);
        parts.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));
        tile.fill(rgb(30));
        for part in &parts {
            bridge.draw(part, &mut tile);
        }

        let label = format!("{number} {} ({})", view.name, view.variant);
        assert_eq!(bridge.camera_in_tunnel, view.inside, "{label}");
        assert!(
            (bridge.kart_bias(&pose) - view.bias).abs() < 1e-9,
            "{label}"
        );
        let ours: Vec<(f64, i32)> = parts.iter().map(|p| (p.depth, p.order)).collect();
        assert_eq!(ours.len(), view.parts.len(), "parts of {label}");
        for (mine, python) in ours.iter().zip(&view.parts) {
            assert!(
                (mine.0 - python.0).abs() < 1e-9 && mine.1 == python.1,
                "{label}: {mine:?} is {python:?} in Python"
            );
        }

        let (column, row) = (
            number as i32 % recorded.columns,
            number as i32 / recorded.columns,
        );
        sheet.blit(&tile, 320 * column, 180 * row);
        let mut reference = Surface::new(320, 180);
        reference.blit_part(&theirs, Rect::new(320 * column, 180 * row, 320, 180), 0, 0);
        let differ = common::differing(&tile, &reference);
        if differ > 0 {
            let at: Vec<_> = (0..180)
                .flat_map(|y| (0..320).map(move |x| (x, y)))
                .filter(|&(x, y)| tile.get(x, y) != reference.get(x, y))
                .map(|(x, y)| (x, y, tile.get(x, y), reference.get(x, y)))
                .collect();
            wrong.push(format!("{label}: {differ} {at:x?}"));
        }
    }
    // The tiles after the last view are black in both.
    let recording = std::env::var_os("KARTLAB_RECORD").is_some();
    assert!(wrong.is_empty() || recording, "pixels differ in {wrong:#?}");
    common::assert_picture(&sheet, "bridge.png", 0);
}

fn kart_on(track: &Track, s: f64) -> KartState {
    let (x, y, heading) = track.pose_at(s, 0.0);
    KartState::at(x, y, heading)
}

/// The height of a camera that has watched a kart standing at `s` for two seconds.
fn height_at(kind: CameraKind, track: &Track, s: f64) -> f64 {
    let (mut camera, kart) = (Camera::new(kind), kart_on(track, s));
    (0..120).fold(0.0, |_, _| camera.update(&kart, 1.0 / 60.0, track).z)
}

#[test]
fn the_cameras_ride_over_the_bridge_and_the_chase_one_ducks_under_it() {
    let track = bridge_track();
    let levels = track.levels.as_ref().expect("a bridge");
    let deck = levels.deck_height;
    let (over, under) = (levels.s_over, levels.s_under);

    let chase = CameraKind::Chase;
    assert!((height_at(chase, &track, over) - deck).abs() < 0.05);
    assert_eq!(height_at(chase, &track, over - levels.reach - 20.0), 0.0);
    let ducked = height_at(chase, &track, under + 2.0);
    assert!(ducked < 0.0 && CHASE.height + ducked < levels.ceiling);
    assert_eq!(height_at(chase, &track, under - 40.0), 0.0);

    assert!((height_at(CameraKind::Broadcast, &track, over) - deck).abs() < 0.05);
    assert_eq!(height_at(CameraKind::Broadcast, &track, under + 2.0), 0.0);
    assert_eq!(height_at(CameraKind::Top, &track, over), 0.0);
}

#[test]
fn the_camera_height_has_no_jumps_on_the_way_over_and_through() {
    let track = bridge_track();
    let levels = track.levels.as_ref().expect("a bridge");
    for (middle, half, limit) in [
        (levels.s_over, levels.reach + 20.0, 0.1),
        (levels.s_under, levels.tunnel_half + 40.0, 0.15),
    ] {
        let mut camera = Camera::new(CameraKind::Chase);
        let mut previous: Option<f64> = None;
        // 24 m/s: one frame every 0.4 m.
        for k in 0..(2.0 * half / 0.4) as usize {
            let kart = kart_on(&track, middle - half + 0.4 * k as f64);
            let z = camera.update(&kart, 1.0 / 60.0, &track).z;
            let step = previous.map_or(0.0, |last| (z - last).abs());
            assert!(step < limit, "a jump of {step} m at frame {k}");
            previous = Some(z);
        }
    }
}

#[test]
fn the_broadcast_camera_keeps_to_its_road_through_a_flat_crossing() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks/ocho.json");
    let track = resolve_track(file.to_str().expect("the path is text")).expect("a valid track");
    let crossing = track.crossings[0];
    // 3 m off the middle of each road the nearest point belongs to the other road for a few
    // metres: a camera that forgot which road it follows would swing towards it.
    for middle in [crossing.s_a, crossing.s_b] {
        let mut camera = Camera::new(CameraKind::Broadcast);
        for k in 0..200 {
            let (x, y, heading) = track.pose_at(middle - 30.0 + 0.3 * f64::from(k), 3.0);
            let pose = camera.update(&KartState::at(x, y, heading), 1.0 / 60.0, &track);
            let off = (pose.heading - heading)
                .sin()
                .atan2((pose.heading - heading).cos());
            assert!(off.abs() < 0.2, "{off} rad off at frame {k}");
        }
    }
}
