//! Shapes, colours, letters and cameras are the ones of the Python version.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use common::{assert_picture, golden_json};
use kart_core::kart::KartState;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::camera::{Camera, CameraKind, Projection};
use kart_render::palette::{Variant, ink, palette, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, Text};
use kart_render::{bigtext, draw, font};
use serde::Deserialize;

#[derive(Deserialize)]
struct Shape {
    kind: String,
    #[serde(default)]
    points: Vec<(f64, f64)>,
    #[serde(default)]
    rect: Option<[i32; 4]>,
    #[serde(default)]
    width: i32,
    rows: Vec<u64>,
}

#[test]
fn shapes_cover_the_same_pixels() {
    const WHITE: u32 = 0x00FF_FFFF;
    let shapes: Vec<Shape> = golden_json("primitives.json");
    assert!(shapes.len() > 400);
    let mut wrong = Vec::new();
    for (number, shape) in shapes.iter().enumerate() {
        let mut surface = Surface::new(60, 40);
        match shape.kind.as_str() {
            "line" => draw::line(
                &mut surface,
                WHITE,
                shape.points[0],
                shape.points[1],
                shape.width,
            ),
            "polygon" => draw::polygon(&mut surface, WHITE, &shape.points),
            "circle" => draw::circle(&mut surface, WHITE, shape.points[0], shape.width),
            _ => {
                let [x, y, w, h] = shape.rect.expect("an ellipse has a rectangle");
                draw::ellipse(&mut surface, WHITE, Rect::new(x, y, w, h));
            }
        }
        let rows = (0..40).map(|y| {
            (0..60)
                .filter(|&x| surface.get(x, y) != 0)
                .map(|x| 1u64 << x)
                .sum::<u64>()
        });
        if !rows.eq(shape.rows.iter().copied()) {
            wrong.push(format!(
                "{number} {} {:?} {}",
                shape.kind, shape.points, shape.width
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        shapes.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_ring_is_an_ellipse_without_its_inside() {
    let rect = Rect::new(3, 2, 44, 20);
    let mut ring = Surface::new(60, 40);
    draw::ellipse(&mut ring, 1, rect);
    draw::ring(&mut ring, 2, rect, 2);
    let count = |colour| ring.pixels.iter().filter(|&&pixel| pixel == colour).count();
    let mut inside = Surface::new(60, 40);
    draw::ellipse(&mut inside, 1, rect.inflated(-4, -4));
    assert_eq!(
        count(1),
        inside.pixels.iter().filter(|&&pixel| pixel == 1).count()
    );
    assert!(count(2) > 150);
}

#[derive(Deserialize)]
struct Colours {
    remap: BTreeMap<String, Vec<u8>>,
    fog: BTreeMap<String, Vec<u8>>,
    samples: Vec<[u8; 3]>,
    quantized: Vec<u8>,
}

#[test]
fn light_and_fog_pick_the_same_inks() {
    let golden: Colours = golden_json("palette.json");
    for variant in Variant::ALL {
        assert_eq!(
            palette().remap(variant).as_slice(),
            golden.remap[variant.key()],
            "{variant:?}"
        );
        assert_eq!(
            palette().fog_table(variant).as_slice(),
            golden.fog[variant.key()],
            "{variant:?}"
        );
    }
    for (&[r, g, b], &ink) in golden.samples.iter().zip(&golden.quantized) {
        assert_eq!(palette().quantize(r, g, b), ink);
    }
}

#[derive(Deserialize)]
struct Line {
    text: String,
    widths: [i32; 4],
    wrap: [Vec<String>; 3],
    clip: Vec<String>,
    short: [String; 2],
    tail: String,
}

#[derive(Deserialize)]
struct Texts {
    texts: Vec<Line>,
    glyphs: BTreeMap<char, Vec<String>>,
    clocks: Vec<(Option<f64>, String)>,
    decimals: Vec<(f64, String, String)>,
    counts: Vec<(u64, String)>,
}

#[test]
fn text_is_measured_and_wrapped_the_same() {
    let golden: Texts = golden_json("text.json");
    for (&letter, rows) in &golden.glyphs {
        let glyph = font::glyph(letter, false);
        let drawn: Vec<String> = glyph
            .rows
            .iter()
            .map(|row| {
                (0..glyph.width)
                    .map(|k| if row >> k & 1 == 1 { '#' } else { '.' })
                    .collect()
            })
            .collect();
        assert_eq!(&drawn, rows, "{letter}");
    }
    for line in &golden.texts {
        let text = line.text.as_str();
        let widths =
            [(1, false), (1, true), (3, false), (3, true)].map(|(s, t)| ui::measure_at(text, s, t));
        assert_eq!(widths, line.widths, "{text}");
        assert_eq!(
            [40, 90, 150].map(|width| ui::wrap(text, width, 1)),
            line.wrap,
            "{text}"
        );
        assert_eq!(ui::wrap_clip(text, 70, 2, 1), line.clip, "{text}");
        assert_eq!(
            [30, 80].map(|width| ui::ellipsize(text, width)),
            line.short,
            "{text}"
        );
        assert_eq!(ui::ellipsize_start(text, 80), line.tail, "{text}");
    }
    for (seconds, shown) in &golden.clocks {
        // On purpose, the only one that is not the same: Python showed sixty seconds.
        let shown = if *seconds == Some(59.999) {
            "1:00,00"
        } else {
            shown
        };
        assert_eq!(ui::fmt_clock(*seconds), shown);
    }
    for (value, one, two) in &golden.decimals {
        assert_eq!(
            (&ui::fmt_decimal(*value, 1), &ui::fmt_decimal(*value, 2)),
            (one, two)
        );
    }
    for (value, shown) in &golden.counts {
        assert_eq!(&ui::fmt_count(*value), shown);
    }
}

#[test]
fn a_clock_never_shows_sixty_seconds() {
    let times = [
        (59.994, "0:59,99"),
        (59.996, "1:00,00"),
        (119.999, "2:00,00"),
        (3599.999, "60:00,00"),
    ];
    for (seconds, shown) in times {
        assert_eq!(ui::fmt_clock(Some(seconds)), shown);
    }
    for (seconds, shown) in [(59.4, "0:59"), (59.6, "1:00"), (187.0, "3:07")] {
        assert_eq!(ui::fmt_minutes(seconds), shown);
    }
}

#[test]
fn the_interface_kit_paints_the_same() {
    let mut canvas = Surface::filled(320, 180, rgb(30));
    let c = &mut canvas;
    ui::plate(c, Rect::new(4, 4, 80, 40), ui::SLATE);
    ui::text(c, "Vuelta 3", 8, 8, ui::YELLOW);
    Text::new("0:46,22")
        .ink(ui::WHITE)
        .scale(2)
        .tabular()
        .draw(c, 8, 20);
    Text::new("¡Ñandú!")
        .scale(2)
        .outline(ui::NIGHT)
        .shadow(ui::STONE)
        .center()
        .draw(c, 150, 10);
    Text::new("Récord")
        .ink(ui::GREEN)
        .outline(ui::NIGHT)
        .right()
        .draw(c, 316, 10);
    Text::new("fuera del lienzo")
        .ink(ui::RED)
        .shadow(ui::NIGHT)
        .draw(c, -20, 176);
    ui::tag(c, "IA", 90, 30, ui::TEXT, ui::SLATE);
    ui::caption(c, "Pulsa Intro", 160, 50, ui::TEXT, ui::SLATE);
    ui::keycap(c, "ESC", 200, 40, ui::TEXT);
    ui::frame(c, Rect::new(230, 30, 40, 20), ui::CYAN);
    for (k, value) in [0.0, 0.33, 1.0, 1.7].into_iter().enumerate() {
        ui::bar(c, Rect::new(4, 60 + 8 * k as i32, 60, 6), value, ui::ORANGE);
    }
    for (k, value) in [0.0, 0.33, -0.5, -1.7].into_iter().enumerate() {
        ui::bar_centered(c, Rect::new(70, 60 + 8 * k as i32, 61, 6), value, ui::CYAN);
    }
    use Icon::{Check, Cross, Dot, Down, Left, Pause, Play, Right, Ring, Up, Warn};
    for (k, symbol) in [
        Check, Cross, Right, Left, Up, Down, Play, Pause, Dot, Ring, Warn,
    ]
    .into_iter()
    .enumerate()
    {
        let x = 140 + 9 * k as i32;
        if k % 2 == 1 {
            ui::icon_outlined(c, symbol, x, 62, ui::WHITE, ui::NIGHT);
        } else {
            ui::icon(c, symbol, x, 62, ui::WHITE);
        }
    }
    for level in 0..6 {
        ui::dither(c, Rect::new(140 + 25 * level, 75, 23, 17), level, ui::NAVY);
    }
    ui::dither(c, Rect::new(300, 150, 60, 60), 2, ui::NIGHT);
    let story = "Un kart que aprende a conducir sin ver nunca un píxel de la pantalla";
    ui::paragraph(c, story, 4, 100, 120, ui::WHITE);
    let mut rolling = ui::Rolling::default();
    let steps = [(98, 0.0), (99, 1.0), (100, 1.03), (100, 1.05), (100, 2.0)];
    for (step, (value, now)) in steps.into_iter().enumerate() {
        rolling.draw(c, value, 150, 100 + 14 * step as i32, ui::WHITE, 1, now);
    }
    assert_picture(&canvas, "ui.png", 0);
}

#[test]
fn big_letters_paint_the_same() {
    let mut canvas = Surface::filled(320, 180, rgb(ink::SKY));
    let c = &mut canvas;
    bigtext::draw_centered(c, "3", 5, bigtext::GOLD, true, (30, 30));
    bigtext::draw_centered(c, "Última vuelta", 2, bigtext::AMBER, false, (150, 30));
    bigtext::draw_centered(c, "¡META!", 3, bigtext::GREEN, false, (250, 60));
    let width = bigtext::size("º", 2, true).0;
    bigtext::draw_at(c, "º", 2, bigtext::SILVER, true, 319 - width, 1);
    bigtext::countdown(c, 20, 180, 60, &[Rect::new(120, 40, 60, 60)]);
    bigtext::countdown_at(c, 184, 180, 60, 110, &[Rect::new(0, 90, 40, 20)]);
    bigtext::banner_at(c, "ÚLTIMA VUELTA", 0.1, 2.5, bigtext::AMBER, 150, &[]);
    assert_picture(&canvas, "bigtext.png", 0);
}

/// Text, cell, pop, share, y, panels in use, and the answer: cell and centre.
type Place = (String, i32, i32, f64, i32, usize, i32, i32, i32);

#[derive(Deserialize)]
struct Signs {
    panels: Vec<[i32; 4]>,
    places: Vec<Place>,
}

#[test]
fn signs_dodge_the_panels_the_same_way() {
    let golden: Signs = golden_json("signs.json");
    let panels: Vec<Rect> = golden
        .panels
        .iter()
        .map(|&[x, y, w, h]| Rect::new(x, y, w, h))
        .collect();
    for (text, cell, pop, share, y, count, expected, x_expected, y_expected) in golden.places {
        let spot = bigtext::place_sign(&text, cell, pop, share, (160, y), &panels[..count]);
        assert_eq!(
            spot,
            (expected, (x_expected, y_expected)),
            "{text} {cell} {pop} {count}"
        );
    }
}

fn track(name: &str) -> Arc<Track> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let choice = if name.ends_with(".json") {
        root.join(name).display().to_string()
    } else {
        name.to_owned()
    };
    resolve_track(&choice).expect("the track exists")
}

/// Camera, frame, world points and where each one lands: x, y and depth.
type Sight = (String, usize, Vec<[f64; 3]>, Vec<[f64; 3]>);

#[derive(Deserialize)]
struct Drive {
    karts: Vec<[f64; 3]>,
    poses: BTreeMap<String, Vec<[f64; 4]>>,
    projected: Vec<Sight>,
}

#[test]
fn cameras_follow_the_same_way() {
    let golden: BTreeMap<String, Drive> = golden_json("cameras.json");
    for (name, drive) in &golden {
        let track = track(name);
        for kind in CameraKind::ALL {
            let mut camera = Camera::new(kind);
            let projection = Projection::new(320, 180, kind.lens());
            for (k, &[x, y, heading]) in drive.karts.iter().enumerate() {
                let pose = camera.update(&KartState::at(x, y, heading), 1.0 / 20.0, &track);
                let expected = drive.poses[kind.key()][k];
                for (ours, theirs) in [pose.x, pose.y, pose.heading, pose.z]
                    .into_iter()
                    .zip(expected)
                {
                    assert!(
                        (ours - theirs).abs() < 1e-6,
                        "{name} {kind:?} frame {k}: {pose:?} {expected:?}"
                    );
                }
                let sights = drive
                    .projected
                    .iter()
                    .filter(|s| s.0 == kind.key() && s.1 == k);
                for (point, expected) in sights.flat_map(|s| s.2.iter().zip(&s.3)) {
                    let seen = projection.from(&pose).project(point[0], point[1], point[2]);
                    for (ours, theirs) in [seen.x, seen.y, seen.depth].into_iter().zip(expected) {
                        assert!(
                            (ours - theirs).abs() < 1e-3 * theirs.abs().max(1.0),
                            "{kind:?} {k}"
                        );
                    }
                }
            }
        }
    }
}
