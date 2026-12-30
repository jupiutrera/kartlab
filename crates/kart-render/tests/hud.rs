//! The driving HUD: pixels against the Python version, and the rules it keeps.

mod common;

use std::sync::Arc;

use kart_core::kart::KartState;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::camera::CameraKind;
use kart_render::hud::{Goal, Hud, HudInfo, Smoothed, TrialHud, format_delta, free_rect};
use kart_render::palette::{Variant, palette, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W};

const DT: f64 = 1.0 / 60.0;
const LONG: &str =
    "Hay versiones nuevas en el entrenamiento y otra más que no cabe en el lienzo del juego";

fn track(choice: &str) -> Arc<Track> {
    let choice = if choice.ends_with(".json") {
        format!("{}/../../{choice}", env!("CARGO_MANIFEST_DIR"))
    } else {
        choice.to_owned()
    };
    resolve_track(&choice).expect("the track exists")
}

/// An empty frame of the flat background the references are painted on.
fn frame() -> Surface {
    Surface::filled(CANVAS_W, CANVAS_H, rgb(30))
}

/// Fail unless the frames, one under the other, are the golden picture `name`.
fn assert_strip(frames: &[Surface], name: &str) {
    let mut strip = Surface::new(CANVAS_W, CANVAS_H * frames.len() as i32);
    for (picture, k) in frames.iter().zip(0..) {
        let inks = &palette().rgb;
        assert!(
            picture.pixels.iter().all(|pixel| inks.contains(pixel)),
            "{name}, frame {k}: not a palette ink"
        );
        strip.blit(picture, 0, k * CANVAS_H);
    }
    common::assert_picture(&strip, name, 0);
}

fn karts(road: &Track, count: usize) -> Vec<KartVisual> {
    (0..count)
        .map(|k| {
            let (x, y, heading) = road.pose_at(30.0 + 47.0 * k as f64, 2.0 - k as f64);
            KartVisual {
                kart: KartState::at(x, y, heading),
                ramp: k,
                ..KartVisual::default()
            }
        })
        .collect()
}

fn full() -> HudInfo {
    HudInfo {
        laps: 1,
        lap_time: 62.5,
        best_lap: Some(61.0),
        speed: 31.0,
        label: "Conducción libre".to_owned(),
        extra: ["Puerto", "Contrarreloj, fantasma", "H: ayuda"]
            .map(str::to_owned)
            .to_vec(),
        ..HudInfo::default()
    }
}

fn trial(laps: Option<i64>, record: Option<f64>, delta: Option<f64>) -> Option<TrialHud> {
    Some(TrialHud {
        laps,
        record,
        delta,
        goal: None,
    })
}

/// A frame of a new HUD.
fn drawn(info: &HudInfo, count: usize, now: f64, choice: &str) -> Surface {
    let road = track(choice);
    let mut canvas = frame();
    Hud::new(&road).draw(&mut canvas, &karts(&road, count), info, DT, now);
    canvas
}

#[test]
fn panels_match_the_reference() {
    let ahead = trial(None, Some(60.0), Some(-0.42));
    let mut frames = vec![
        drawn(&HudInfo::default(), 1, 10.0, "harbor"),
        drawn(
            &HudInfo {
                trial: ahead,
                camera: CameraKind::Broadcast,
                variant: Variant::Night,
                ..full()
            },
            3,
            10.0,
            "harbor",
        ),
    ];
    let mut add = |info: &HudInfo, count, now, choice| {
        frames.push(drawn(info, count, now, choice));
    };
    for (laps, record, delta) in [
        (Some(3), None, None),
        (Some(3), Some(60.0), None),
        (None, Some(60.0), Some(0.003)),
        (None, Some(60.0), Some(1.5)),
        (Some(1), Some(60.0), Some(-0.001)),
        (Some(3), Some(71.11), Some(12.34)),
    ] {
        let info = HudInfo {
            trial: trial(laps, record, delta),
            ..full()
        };
        add(&info, 1, 10.0, "harbor");
    }
    let bare = HudInfo {
        lap_panel: false,
        label_panel: false,
        ..HudInfo::default()
    };
    add(&bare, 1, 10.0, "harbor");
    let race = HudInfo {
        lap_panel: false,
        label: "Carrera contra la IA".to_owned(),
        ..HudInfo::default()
    };
    add(&race, 1, 10.0, "harbor");
    let racing_the_clock = HudInfo {
        trial: Some(TrialHud {
            goal: Some(Goal {
                name: "PLATA",
                time: Some(45.1),
                ink: 8,
            }),
            ..trial(Some(3), Some(46.22), Some(-0.42)).unwrap()
        }),
        lap_panel: true,
        ..bare
    };
    add(&racing_the_clock, 1, 10.0, "harbor");
    let wordy = HudInfo {
        label: "Una versión con un nombre larguísimo".to_owned(),
        ramp: 9,
        extra: vec![LONG.to_owned(), "H: ayuda".to_owned()],
        speed: 123.0,
        camera: CameraKind::Top,
        variant: Variant::Sunset,
        ..HudInfo::default()
    };
    add(&wordy, 1, 10.0, "harbor");
    for now in [0.0, 0.3, 0.69] {
        let info = HudInfo {
            trial: ahead,
            ..full()
        };
        add(&info, 1, now, "harbor");
    }
    let crossing = HudInfo {
        label: "Lazo".to_owned(),
        ..HudInfo::default()
    };
    add(&crossing, 4, 10.0, "tracks/ocho.json");
    // The speed eases towards its value.
    let road = track("harbor");
    let mut hud = Hud::new(&road);
    for k in 0..8 {
        let info = HudInfo {
            speed: if k == 0 { 0.0 } else { 31.0 },
            ..HudInfo::default()
        };
        let mut canvas = frame();
        hud.draw(&mut canvas, &karts(&road, 1), &info, DT, 10.0);
        if k == 1 || k == 7 {
            frames.push(canvas);
        }
    }
    assert_strip(&frames, "hud_panels.png");
}

/// A frame with a notice of `age` seconds and more panels in its way.
fn notice(text: &str, age: f64, blocks: &[(i32, i32, i32, i32)]) -> (Surface, Hud) {
    let road = track("harbor");
    let mut hud = Hud::new(&road);
    hud.notify(text, 100.0);
    let mut canvas = frame();
    let now = 100.0 + age;
    hud.draw(&mut canvas, &karts(&road, 1), &HudInfo::default(), DT, now);
    for &(x, y, w, h) in blocks {
        hud.reserve(Rect::new(x, y, w, h));
    }
    hud.draw_notice(&mut canvas, now);
    (canvas, hud)
}

#[test]
fn notices_match_the_reference() {
    let mut frames = Vec::new();
    for age in [0.0, 0.1, 0.2, 1.5, 2.8, 2.95, 3.0, 3.1] {
        frames.push(notice("Nueva versión: 401k pasos", age, &[]).0);
    }
    frames.push(notice(LONG, 1.0, &[]).0);
    type Blocks = [(i32, i32, i32, i32)];
    let ways: [&Blocks; 4] = [
        &[(100, 0, 120, 20)],
        &[(0, 0, 320, 95)],
        &[(0, 0, 215, 180), (215, 0, 105, 120)],
        &[(0, 0, 320, 100), (0, 100, 320, 80)],
    ];
    for blocks in ways {
        frames.push(notice("Sin récord", 1.0, blocks).0);
        frames.push(notice("Sin récord", 0.1, blocks).0);
    }
    assert_strip(&frames, "hud_notices.png");
}

#[test]
fn diagnostics_match_the_reference() {
    let nine: Vec<(String, f64)> = (0..9)
        .map(|k| (format!("parte{k}"), 10.0 + f64::from(k)))
        .collect();
    let nine: Vec<(&str, f64)> = nine.iter().map(|(name, ms)| (name.as_str(), *ms)).collect();
    let usual = [("suelo", 1.234), ("interfaz", 0.45)];
    let every = [
        ("cielo", 0.05),
        ("suelo", 1.25),
        ("sprites", 2.0),
        ("chispas", 0.0),
        ("interfaz", 0.4),
        ("escalado", 1.9),
    ];
    let hud = Hud::new(&track("harbor"));
    let frames: Vec<Surface> = [
        (None, &usual[..], false),
        (Some(59.6), &every[..], false),
        (Some(30.0), &nine[..], true),
        (Some(0.0), &[][..], false),
    ]
    .into_iter()
    .map(|(fps, timings, light)| {
        let mut canvas = frame();
        hud.draw_diagnostics(&mut canvas, fps, timings, light);
        canvas
    })
    .collect();
    assert_strip(&frames, "hud_diagnostics.png");
}

#[test]
fn the_gap_to_the_record_has_its_sign_and_a_decimal_comma() {
    assert_eq!(format_delta(-0.42), "−0,42");
    assert_eq!(format_delta(1.034), "+1,03");
    assert_eq!(format_delta(-0.001), "+0,00");
    assert_eq!(format_delta(0.0), "+0,00");
}

#[test]
fn a_shown_number_eases_to_its_value_without_jumping() {
    let mut speed = Smoothed::new(10.0);
    assert_eq!(speed.update(50.0, DT), 50.0);
    let next = speed.update(0.0, DT);
    assert!(next > 40.0 && next < 50.0);
    assert!(
        (0..200)
            .map(|_| speed.update(0.0, DT))
            .last()
            .unwrap_or(1.0)
            < 1e-6
    );
}

#[test]
fn a_plate_goes_to_the_first_free_spot_or_where_it_covers_least() {
    let taken = [Rect::new(0, 0, 100, 50)];
    let spots = [(10, 10), (200, 10), (250, 10)];
    assert_eq!(free_rect(20, 10, spots, &taken), Rect::new(200, 10, 20, 10));
    let spots = [(10, 10), (90, 10)];
    assert_eq!(free_rect(20, 10, spots, &taken), Rect::new(90, 10, 20, 10));
    assert_eq!(
        free_rect(20, 10, [(315, 175)], &[]),
        Rect::new(300, 170, 20, 10)
    );
}

#[test]
fn every_panel_of_a_frame_is_reserved_and_none_covers_another() {
    let road = track("harbor");
    let mut hud = Hud::new(&road);
    let info = HudInfo {
        trial: trial(None, Some(60.0), Some(-0.2)),
        ..full()
    };
    let mut canvas = frame();
    for _ in 0..2 {
        hud.draw(&mut canvas, &[], &info, DT, 10.0);
    }
    let panels = hud.reserved();
    assert_eq!(panels.len(), 4, "time trial, model, speed and map");
    for (i, a) in panels.iter().enumerate() {
        assert!(panels[i + 1..].iter().all(|b| !a.overlaps(b)), "{a:?}");
    }
    assert!(
        panels[0].x < 90 && panels[0].y < 20,
        "the laps at the top left"
    );
}

#[test]
fn a_notice_is_forgotten_after_its_time() {
    let (_, hud) = notice("Sin récord", 2.9, &[]);
    assert_eq!(hud.notice(), Some("Sin récord"));
    let (_, hud) = notice("Sin récord", 3.1, &[]);
    assert_eq!((hud.notice(), hud.notice_rect()), (None, None));
}
