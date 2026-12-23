//! The bridge and the tunnel against what Python painted of them.

mod common;

use std::path::Path;
use std::sync::Arc;

use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::bridge::{BridgePart, BridgeRenderer};
use kart_render::camera::{BROADCAST, CHASE, CameraPose, Projection};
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
        let pose = CameraPose { x, y, heading, z };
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
    assert!(wrong.is_empty(), "pixels differ in {wrong:#?}");
    common::assert_picture(&sheet, "bridge.png", 0);
}
