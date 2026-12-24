//! The panels of the screens: pixels against the Python version, and the rules they keep.

mod sheet;

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use kart_core::drift::DriftState;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::bigtext::{self, AMBER, GOLD, GREEN};
use kart_render::hud::{Hud, HudInfo, TrialHud};
use kart_render::palette::rgb;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui;
use kartlab::panels::brain::{BrainData, BrainPanel, Side};
use kartlab::panels::chart::{MetricsReader, MetricsRow, RewardChart};
use kartlab::panels::choices::{Choice, Choices};
use kartlab::panels::overlays::{self, HelpRow, Standing};
use kartlab::panels::racehud::{self, Results};
use kartlab::panels::title::{MenuEntry, TitleScreen, veil};
use kartlab::play::drivers::format_steps;
use kartlab::play::sabotage::{Sabotage, Trick};
use sheet::{assert_strip, frame, palette_only};

fn harbor() -> std::sync::Arc<Track> {
    resolve_track("harbor").expect("a showcase track")
}

type Blocks = [(i32, i32, i32, i32)];
/// Lap and laps, total, lap, best and the panels in the way of a lap bar.
type Bar<'a> = ((i64, i64), &'a str, &'a str, Option<&'a str>, &'a Blocks);
/// Title, place, rows, age and the panels in the way of a results card.
type Card<'a> = (&'a str, Option<usize>, &'a [(&'a str, u8)], f64, &'a Blocks);

/// A canvas and a HUD with some panels already taken.
fn stage(blocks: &[(i32, i32, i32, i32)]) -> (Surface, Hud) {
    let mut hud = Hud::new(&harbor());
    for &(x, y, w, h) in blocks {
        hud.reserve(Rect::new(x, y, w, h));
    }
    (frame(), hud)
}

const LONG: &str =
    "Una versión entrenada durante muchísimo más tiempo que todas las anteriores juntas";

fn standing(ramp: usize, label: &'static str, note: &'static str) -> Standing<'static> {
    Standing { ramp, label, note }
}

fn row(steps: f64, reward: f64) -> MetricsRow {
    [("steps", steps), ("reward_mean", reward)]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

fn chart_rows() -> Vec<MetricsRow> {
    (1..30)
        .map(|k| row(10_000.0 * f64::from(k), f64::from(k * k - 3)))
        .collect()
}

#[test]
fn overlays_match_the_reference() {
    let mut frames = Vec::new();
    for amount in [0.0, 0.1, 0.2, 0.5, 0.75, 1.0, 1.7] {
        let mut canvas = frame();
        overlays::dim(&mut canvas, amount);
        frames.push(canvas);
    }
    for age in [-0.1, 0.0, 0.05, 0.2, 0.45, 1.0, 1.7, 1.99, 2.0] {
        let (mut canvas, mut hud) = stage(&[]);
        let lines = ["401k pasos", "Ya da la vuelta entera"];
        let life = overlays::CARD_SECONDS;
        overlays::card(&mut canvas, &mut hud, "Versión 3 de 8", &lines, age, life);
        frames.push(canvas);
    }
    let cards: [(&str, &[&str], &Blocks); 4] = [
        ("Sin entrenar", &[], &[]),
        (LONG, &[LONG], &[]),
        ("Progresión", &["Desde sin entrenar"], &[(60, 30, 200, 70)]),
        (
            "Progresión",
            &["Desde sin entrenar"],
            &[(0, 0, 200, 180), (220, 60, 100, 60)],
        ),
    ];
    for (title, lines, blocks) in cards {
        let (mut canvas, mut hud) = stage(blocks);
        overlays::card(&mut canvas, &mut hud, title, lines, 1.0, 4.0);
        frames.push(canvas);
    }
    for (steps, subtitle) in [
        (0, "pasos de entrenamiento"),
        (1_503_232, "pasos de entrenamiento"),
        (20_000_000, "x"),
    ] {
        let (mut canvas, mut hud) = stage(&[]);
        overlays::counter(&mut canvas, &mut hud, steps, subtitle);
        frames.push(canvas);
    }
    let rows = [
        standing(1, "IA 1", "2/3"),
        standing(2, "IA 2", "2/3"),
        standing(3, "Tú", "1/3"),
        standing(0, "1,5M pasos", "META"),
        standing(4, "IA 4", "1/3"),
    ];
    let long = [standing(9, LONG, "5/5")];
    for (rows, focus, at) in [
        (&rows[..], None, (3, 3)),
        (&rows[..], Some(2), (3, 3)),
        (&rows[..1], Some(0), (100, 60)),
        (&long[..], None, (3, 3)),
    ] {
        let (mut canvas, mut hud) = stage(&[]);
        overlays::standings(&mut canvas, &mut hud, rows, at, focus);
        frames.push(canvas);
    }
    let names = ["Sin entrenar", "20k pasos", "100k pasos", "401k pasos"];
    let many: Vec<String> = (1..9).map(|k| format!("{}k pasos", k * 100)).collect();
    let many: Vec<&str> = many.iter().map(String::as_str).collect();
    let twice = [&many[..], &many[..]].concat();
    for (names, current) in [
        (&names[..], 0),
        (&names[..], 2),
        (&names[..], 3),
        (&names[..1], 0),
        (&many[..], 4),
        (&twice[..], 11),
    ] {
        let (mut canvas, mut hud) = stage(&[]);
        overlays::timeline(&mut canvas, &mut hud, names, current);
        frames.push(canvas);
    }
    let chart = RewardChart {
        size: (92, 56),
        log_x: true,
    };
    for (rows, marker) in [(Vec::new(), 0), (chart_rows(), 120_000)] {
        let (mut canvas, mut hud) = stage(&[]);
        overlays::chart_panel(&mut canvas, &mut hud, chart, &rows, Some(marker));
        frames.push(canvas);
    }
    assert_strip(&frames, "overlays.png");
}

fn help_row(key: &'static str, action: &'static str, heading: bool) -> HelpRow<'static> {
    HelpRow {
        key,
        action,
        heading,
    }
}

#[test]
fn help_plates_match_the_reference() {
    let driving = vec![
        help_row("W / ↑", "Acelerar", false),
        help_row("S / ↓", "Frenar", false),
        help_row("Mayús", "Derrapar", false),
        help_row("", "", false),
        help_row("H", "Ayuda", false),
    ];
    let keys = vec![
        help_row("Cámaras", "", true),
        help_row("C", "Cambiar de cámara", false),
        help_row("V", "Día, atardecer, noche", false),
        help_row("Esc", "Salir", false),
        help_row("F11", "Pantalla completa", false),
        help_row("R", "Volver a empezar", false),
        help_row("Ver", "", true),
        help_row("B", "Cerebro", false),
    ];
    let both = [driving, keys.clone()];
    let one = [keys.clone()];
    let three = [keys.clone(), keys.clone(), keys];
    let frames: Vec<Surface> = [
        (None, &both[..]),
        (Some("Ayuda"), &both[..]),
        (Some("Un título"), &one[..]),
        (None, &three[..]),
    ]
    .into_iter()
    .map(|(title, columns)| {
        let mut canvas = frame();
        canvas.blit(&overlays::build_help(title, columns), 0, 0);
        canvas
    })
    .collect();
    assert_strip(&frames, "help.png");
}

#[test]
fn race_hud_matches_the_reference() {
    let mut frames = Vec::new();
    for place in 1..=5 {
        let (mut canvas, mut hud) = stage(&[]);
        racehud::position(&mut canvas, &mut hud, place, 5, 5.0);
        frames.push(canvas);
    }
    for age in [-1.0, 0.0, 0.1, 0.2, 0.29, 0.3] {
        let (mut canvas, mut hud) = stage(&[]);
        racehud::position(&mut canvas, &mut hud, 8, 12, age);
        frames.push(canvas);
    }
    let bars: [Bar; 5] = [
        ((1, 3), "0:10,00", "0:10,00", None, &[]),
        ((2, 3), "1:23,45", "0:30,12", Some("0:29,80"), &[]),
        (
            (2, 3),
            "1:23,45",
            "0:30,12",
            Some("0:29,80"),
            &[(3, 3, 110, 40)],
        ),
        ((2, 3), "1:23,45", "0:30,12", None, &[(220, 3, 97, 40)]),
        (
            (10, 10),
            "12:23,45",
            "1:30,12",
            Some("1:29,80"),
            &[(3, 3, 80, 40), (230, 3, 87, 40)],
        ),
    ];
    for (laps, total, lap, best, blocks) in bars {
        let (mut canvas, mut hud) = stage(blocks);
        racehud::lap_counter(&mut canvas, &mut hud, laps, total, lap, best);
        frames.push(canvas);
    }
    let counts: [(i64, &Blocks, Option<i32>); 14] = [
        (0, &[], None),
        (30, &[], None),
        (59, &[], None),
        (60, &[], None),
        (121, &[], None),
        (179, &[], None),
        (180, &[], None),
        (200, &[], None),
        (233, &[], None),
        (234, &[], None),
        (20, &[(100, 40, 120, 60)], None),
        (182, &[(0, 0, 320, 100)], None),
        (20, &[], Some(105)),
        (190, &[(100, 90, 120, 30)], Some(105)),
    ];
    for (number, blocks, y) in counts {
        let (mut canvas, hud) = stage(blocks);
        racehud::countdown(&mut canvas, &mut hud.clone(), number, 180, 60, y);
        frames.push(canvas);
    }
    let banners: [(&str, _, &[f64], Option<i32>); 3] = [
        (
            "ÚLTIMA VUELTA",
            AMBER,
            &[-0.1, 0.0, 0.1, 1.0, 2.2, 2.45, 2.5],
            None,
        ),
        ("¡META!", GREEN, &[0.0, 1.0, 2.3], None),
        ("¡META!", GOLD, &[1.0], Some(105)),
    ];
    for (text, look, ages, y) in banners {
        for &age in ages {
            let (mut canvas, hud) = stage(&[]);
            racehud::banner(&mut canvas, &mut hud.clone(), text, age, look, y);
            frames.push(canvas);
        }
    }
    let (mut canvas, hud) = stage(&[(3, 3, 140, 70), (180, 3, 137, 60)]);
    racehud::banner(
        &mut canvas,
        &mut hud.clone(),
        "ÚLTIMA VUELTA",
        1.0,
        AMBER,
        None,
    );
    frames.push(canvas);
    assert_strip(&frames, "race.png");
}

fn race_rows() -> Vec<(String, u8)> {
    let mut rows: Vec<(String, u8)> = (1..8)
        .map(|i| {
            (
                format!("{i}º  IA {i}  1:2{i},45  mejor 0:4{i},10"),
                ui::TEXT,
            )
        })
        .collect();
    rows.push(("1º  Tú  1:20,00  mejor 0:40,00".to_owned(), ui::YELLOW));
    rows
}

const TRIAL_ROWS: [(&str, u8); 4] = [
    ("Total  1:20,00", ui::TEXT),
    ("Mejor vuelta   0:26,10", ui::YELLOW),
    ("¡Nuevo récord!", ui::GREEN),
    ("Antes: 1:21,50", ui::STONE_LIGHT),
];

/// The buttons of a race from the menu: the widest row there is.
fn next() -> Choices {
    Choices::over(vec![
        Choice::Repeat,
        Choice::NextTrack,
        Choice::Rules,
        Choice::Menu,
    ])
}

#[test]
fn results_match_the_reference() {
    let owned = race_rows();
    let race: Vec<(&str, u8)> = owned
        .iter()
        .map(|(text, ink)| (text.as_str(), *ink))
        .collect();
    let one = [("Una frase sola", ui::TEXT)];
    let cases: [Card; 10] = [
        ("Resultados", Some(1), &race, 1.0, &[]),
        ("Resultados", None, &TRIAL_ROWS, 1.0, &[]),
        ("Meta", Some(4), &TRIAL_ROWS, 1.0, &[]),
        ("Meta", Some(2), &TRIAL_ROWS, 0.0, &[]),
        ("Meta", Some(2), &TRIAL_ROWS, 0.1, &[]),
        ("Meta", Some(3), &TRIAL_ROWS, 0.3, &[]),
        ("Meta", None, &one, 1.0, &[]),
        (
            "Meta",
            Some(1),
            &TRIAL_ROWS,
            1.0,
            &[(0, 0, 130, 60), (200, 100, 120, 80)],
        ),
        ("Meta", None, &TRIAL_ROWS, 1.0, &[(100, 0, 120, 75)]),
        ("Resultados", Some(8), &race, 1.0, &[(0, 0, 320, 30)]),
    ];
    let frames: Vec<Surface> = cases
        .into_iter()
        .map(|(title, place, lines, age, blocks)| {
            let (mut canvas, mut hud) = stage(blocks);
            let what = Results {
                title,
                place,
                lines,
            };
            racehud::results(&mut canvas, &mut hud, &what, &mut next(), age);
            canvas
        })
        .collect();
    assert_strip(&frames, "results.png");
}

/// The observation the reference generator builds.
struct Sample {
    rays: Vec<f64>,
    speed: f64,
    error: f64,
    slip: f64,
    wheel: f64,
    extra: bool,
}

impl Sample {
    fn new(count: usize) -> Self {
        Self {
            rays: (0..count).map(|k| (k + 1) as f64 / count as f64).collect(),
            speed: 0.62,
            error: 0.3,
            slip: -0.2,
            wheel: 0.5,
            extra: true,
        }
    }

    fn observation(&self) -> Vec<f32> {
        let mut out = self.rays.clone();
        out.extend([self.speed, self.error.sin(), self.error.cos(), 0.1, 0.2]);
        if self.extra {
            out.extend([self.wheel, self.slip]);
        }
        out.into_iter().map(|value| value as f32).collect()
    }
}

fn wave(count: usize, offset: f64, scale: f64) -> Vec<f64> {
    (0..count)
        .map(|k| offset + scale * (k as f64 / 9.0).sin() + 0.002 * k as f64)
        .collect()
}

fn data<'a>(
    observation: Option<&'a [f32]>,
    action: (f64, f64),
    values: Option<&'a [f64]>,
) -> BrainData<'a> {
    BrainData {
        observation,
        action,
        drift: None,
        values,
        samples: 150,
        looks_at: None,
        sabotage: untouched(),
    }
}

fn untouched() -> &'static Sabotage {
    static NOTHING: OnceLock<Sabotage> = OnceLock::new();
    NOTHING.get_or_init(Sabotage::default)
}

/// The colour in the middle of the end of a ray, for the panel at (3, 20).
fn tip(canvas: &Surface, sample: &Sample, ray: usize) -> u32 {
    let angle = -PI / 2.0 + PI * ray as f64 / 10.0;
    let reach = sample.rays[ray].sqrt();
    let x = 50.0 - angle.sin() * 40.0 * reach;
    let y = 40.0 - angle.cos() * 26.0 * reach;
    canvas.get(
        3 + x.round_ties_even() as i32,
        20 + y.round_ties_even() as i32,
    )
}

#[test]
fn the_panel_shows_what_it_looks_at_and_what_is_blinded() {
    let sample = Sample::new(11);
    let observation = sample.observation();
    let mut sabotage = Sabotage::default();
    sabotage.toggle(Trick::BlindLeft);
    let mut panel = BrainPanel::default().with_sabotage_keys();
    assert!(panel.size().1 > BrainPanel::default().size().1 && panel.size().1 <= 145);
    let plain = data(Some(&observation), (0.3, 0.6), Some(&[1.0, 2.0]));
    for (ray, others) in [(0, 1..11), (3, 4..11), (9, 0..9)] {
        let what = BrainData {
            looks_at: Some(ray),
            sabotage: &sabotage,
            ..plain
        };
        let canvas = brain_frame(&mut panel, (3, 20), &what, 1);
        assert!(palette_only(&canvas));
        assert_eq!(tip(&canvas, &sample, ray), rgb(ui::WHITE));
        for other in others {
            let grey = tip(&canvas, &sample, other) == rgb(ui::STONE_LIGHT);
            assert_eq!(grey, other >= 6, "ray {other}");
        }
        let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/pictures");
        std::fs::create_dir_all(&folder).unwrap();
        let picture = folder.join(format!("brain_looks_at_{ray}.png"));
        canvas.magnified(4).save_png(&picture).unwrap();
    }
}

fn brain_frame(panel: &mut BrainPanel, at: (i32, i32), what: &BrainData, times: usize) -> Surface {
    let mut canvas = frame();
    for _ in 0..times {
        canvas = frame();
        panel.draw(&mut canvas, None, at, what);
    }
    canvas
}

/// The turbo earned takes the place of the wheel, and it is yellow while the kart drifts.
#[test]
fn the_panel_shows_the_drift_of_a_kart_that_has_the_button() {
    let sample = Sample::new(11);
    let observation = sample.observation();
    let plain = data(Some(&observation), (0.3, 0.6), Some(&[1.0, 2.0]));
    let sliding = DriftState {
        active: true,
        direction: 1.0,
        time: 1.3,
        ..DriftState::default()
    };
    let resting = DriftState::default();
    let mut pictures = Vec::new();
    for (name, drift) in [
        ("none", None),
        ("resting", Some(&resting)),
        ("sliding", Some(&sliding)),
    ] {
        let what = BrainData { drift, ..plain };
        let canvas = brain_frame(&mut BrainPanel::default(), (3, 20), &what, 1);
        assert!(palette_only(&canvas));
        let yellow = |canvas: &Surface| {
            let (width, height) = BrainPanel::default().size();
            let row = 20 + height - 10;
            (row..row + 8)
                .flat_map(|y| (3 + width / 2..3 + width).map(move |x| (x, y)))
                .filter(|&(x, y)| canvas.get(x, y) == rgb(ui::YELLOW))
                .count()
        };
        assert_eq!(yellow(&canvas) > 0, name == "sliding", "{name}");
        let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/pictures");
        std::fs::create_dir_all(&folder).unwrap();
        let picture = folder.join(format!("brain_drift_{name}.png"));
        canvas.magnified(4).save_png(&picture).unwrap();
        pictures.push(canvas.pixels);
    }
    assert!(pictures[0] != pictures[1] && pictures[1] != pictures[2]);
}

#[test]
fn brain_panel_matches_the_reference() {
    let usual = Sample::new(11).observation();
    let short = usual[..15].to_vec();
    let mut frames = Vec::new();
    let mut add = |observation: Option<&[f32]>, action, values: Option<&[f64]>, times| {
        let what = data(observation, action, values);
        frames.push(brain_frame(
            &mut BrainPanel::default(),
            (3, 20),
            &what,
            times,
        ));
    };
    let none: &[f64] = &[];
    add(None, (0.0, 0.0), Some(none), 1);
    add(Some(&short), (0.0, 0.0), Some(none), 1);
    add(Some(&usual), (0.4, 0.7), None, 1);
    add(Some(&usual), (-0.4, -0.7), Some(none), 1);
    add(Some(&usual), (0.0, 0.0), Some(&[1.0]), 1);
    add(Some(&usual), (1.0, 1.0), Some(&[1.0, 1.4]), 1);
    add(Some(&usual), (-1.0, -1.0), Some(&wave(40, 5.0, 2.0)), 1);
    add(Some(&usual), (0.004, 0.0), Some(&wave(150, 20.0, 6.0)), 25);
    add(
        Some(&usual),
        (0.006, -0.004),
        Some(&wave(150, -0.2, 3.0)),
        6,
    );
    add(Some(&usual), (0.0, 0.5), Some(&[-8.0; 60]), 30);
    add(Some(&usual), (0.0, 0.5), Some(&[0.0; 60]), 3);

    let extreme = [
        Sample {
            rays: vec![0.0; 11],
            speed: 2.5,
            error: PI - 0.01,
            slip: 1.0,
            wheel: -1.0,
            extra: true,
        },
        Sample {
            rays: vec![1.0; 11],
            speed: -0.1,
            error: -PI / 2.0,
            slip: -1.0,
            wheel: 1.0,
            extra: true,
        },
        Sample {
            rays: vec![-1.0, 2.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.0, 1.0, 0.5, 0.05],
            error: 0.001,
            ..Sample::new(11)
        },
        Sample {
            extra: false,
            error: -0.7,
            ..Sample::new(11)
        },
    ];
    let actions = [(3.0, -3.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
    for (sample, action) in extreme.iter().zip(actions) {
        add(Some(&sample.observation()), action, Some(none), 1);
    }
    for (rays, fov, range) in [(5, 90.0, 40.0), (1, 180.0, 60.0), (21, 270.0, 120.0)] {
        let observation = Sample::new(rays).observation();
        let what = data(Some(&observation), (0.0, 0.0), Some(none));
        let mut panel = BrainPanel::new(rays, fov, range);
        frames.push(brain_frame(&mut panel, (3, 20), &what, 1));
    }
    let mut panel = BrainPanel::default();
    panel.open(0.0);
    let area = Rect::new(0, 0, 320, 180);
    for (side, now, top, bottom) in [
        (Side::Left, 0.0, 20, 170),
        (Side::Left, 0.1, 20, 170),
        (Side::Left, 1.0, 3, 177),
        (Side::Right, 0.1, 45, 157),
        (Side::Right, 1.0, 50, 100),
    ] {
        let at = panel.position(area, side, top, bottom, now);
        let what = data(Some(&usual), (0.2, 0.3), Some(none));
        frames.push(brain_frame(&mut panel, at, &what, 1));
    }
    assert_strip(&frames, "brain.png");
}

#[test]
fn reward_chart_matches_the_reference() {
    let rows = chart_rows();
    let many: Vec<MetricsRow> = (1..500)
        .map(|k| {
            let k = f64::from(k);
            row(4096.0 * k, 40.0 * k.ln() - 90.0 + 8.0 * (k / 3.0).sin())
        })
        .collect();
    let mut frames = Vec::new();
    let mut add = |rows: &[MetricsRow], marker, size, log_x| {
        let mut canvas = frame();
        RewardChart { size, log_x }.draw(&mut canvas, (7, 5), rows, marker);
        frames.push(canvas);
    };
    for log_x in [false, true] {
        add(&[], None, (88, 54), log_x);
        add(&rows[..1], Some(10_000), (88, 54), log_x);
        add(&rows[..2], Some(15_000), (88, 54), log_x);
        add(&rows, None, (88, 54), log_x);
        add(&rows, Some(0), (88, 54), log_x);
        add(&rows, Some(120_000), (92, 56), log_x);
        add(&many, Some(1_000_000), (160, 90), log_x);
        add(&many, Some(90_000_000), (92, 56), log_x);
    }
    let flat: Vec<MetricsRow> = (1..5).map(|k| row(1000.0 * f64::from(k), 5.0)).collect();
    add(&flat, None, (60, 40), false);
    let holes: Vec<MetricsRow> = (1..12)
        .map(|k| {
            let reward = if k % 3 == 0 {
                f64::NAN
            } else {
                -0.3 * f64::from(k)
            };
            row(1000.0 * f64::from(k), reward)
        })
        .collect();
    add(&holes, Some(4000), (60, 40), true);
    add(&[row(0.0, -0.3), row(1.0, -0.2)], Some(0), (88, 40), true);
    assert_strip(&frames, "chart.png");
}

/// A long training has a tick at ten million, close to the right edge of the panel.
#[test]
fn the_labels_of_the_reward_chart_do_not_touch_its_edge() {
    let edge_of = |last: f64| {
        let mut canvas = frame();
        let chart = RewardChart {
            size: (88, 54),
            log_x: true,
        };
        let rows = [row(8192.0, -40.0), row(last, 150.0)];
        chart.draw(&mut canvas, (7, 5), &rows, None);
        (5..5 + 54)
            .map(|y| canvas.get(7 + 88 - 1, y))
            .collect::<Vec<_>>()
    };
    let clean = edge_of(900_000.0);
    for last in [1_000_000.0, 10_000_000.0, 10_500_000.0, 12_000_000.0] {
        assert_eq!(edge_of(last), clean, "{last}");
    }
}

fn entries() -> Vec<MenuEntry> {
    [
        ("watch", "Ver a la IA", "Mira conducir a una versión"),
        (
            "race",
            "Carrera de versiones",
            "Las versiones corren juntas",
        ),
        (
            "progression",
            "Progresión",
            "Desde sin entrenar hasta la última",
        ),
        (
            "vsai",
            "Carrera contra la IA",
            "Corre contra karts de la IA",
        ),
    ]
    .into_iter()
    .map(|(key, name, description)| MenuEntry {
        key,
        name,
        description,
    })
    .collect()
}

#[test]
fn title_matches_the_reference() {
    let mut screen = TitleScreen::new(entries());
    let mut chosen = 0;
    let mut frames = Vec::new();
    for (now, selected) in [
        (0.0, 0),
        (0.3, 0),
        (0.55, 0),
        (0.75, 0),
        (1.0, 1),
        (1.3, 2),
        (2.0, 3),
        (5.0, 0),
        (5.2, 0),
        (5.45, 1),
        (5.9, 0),
        (10.3, 0),
    ] {
        screen.move_by(selected - chosen);
        chosen = selected;
        let mut canvas = frame();
        let versions = "8 versiones, hasta 1,5M pasos";
        let hint = "↑↓ elegir, Intro empezar, H ayuda";
        screen.draw(&mut canvas, now, versions, hint);
        frames.push(canvas);
    }
    for extra in [0, 70, 120] {
        let mut canvas = frame();
        veil(&mut canvas, extra);
        frames.push(canvas);
    }
    assert_strip(&frames, "title.png");
}

// -- rules -------------------------------------------------------------------------------------

#[test]
fn versions_runs_and_settings_are_named_in_spanish() {
    for (steps, short, name, count) in [
        (0, "0", "Sin entrenar", "0"),
        (1, "1", "1 paso", "1"),
        (512, "512", "512 pasos", "512"),
        (20_000, "20k", "20k pasos", "20.000"),
        (999_999, "999k", "999k pasos", "999.999"),
        (1_200_000, "1,2M", "1,2M pasos", "1.200.000"),
    ] {
        assert_eq!(format_steps(steps), short);
        assert_eq!(overlays::version_name(steps), name);
        assert_eq!(overlays::count_steps(steps), count);
    }
    assert_eq!(overlays::toggle_text("Sensores", true), "Sensores: Sí");
    assert_eq!(overlays::toggle_text("Cerebro", false), "Cerebro: No");
    for (folder, title) in [
        (
            "runs/2026-11-04_2159_random-tracks",
            "Todos los circuitos, 4 nov",
        ),
        ("runs/2026-11-04_2159_mi-receta", "mi-receta, 4 nov"),
        ("2026-01-31_0001_a_b c", "a_b c, 31 ene"),
        ("runs/otro", "otro"),
        ("runs/2026-12-09_1200_", "2026-12-09_1200_"),
        ("runs/2026-13-09_1200_x", "2026-13-09_1200_x"),
    ] {
        assert_eq!(overlays::run_title(Path::new(folder)), title);
    }
}

fn overlapped(hud: &Hud, rect: Rect) -> impl Iterator<Item = &Rect> {
    hud.reserved()
        .iter()
        .filter(move |panel| panel.overlaps(&rect))
}

fn assert_apart(panels: &[Rect], state: &str) {
    for (i, a) in panels.iter().enumerate() {
        for b in &panels[i + 1..] {
            assert!(!a.overlaps(b), "{state}: {a:?} covers {b:?}");
        }
    }
}

#[test]
fn a_notice_covers_no_panel_in_any_screen() {
    let rows = [
        standing(1, "IA 1", "2/3"),
        standing(2, "IA 2", "2/3"),
        standing(3, "Tú", "1/3"),
    ];
    let trial = Some(TrialHud {
        record: Some(60.0),
        last: Some(61.0),
        delta: Some(-0.2),
        goal: None,
    });
    let states = [
        HudInfo {
            label: "Conducción libre".to_owned(),
            extra: vec!["Puerto".to_owned()],
            ..HudInfo::default()
        },
        HudInfo {
            trial,
            label: "Piloto".to_owned(),
            ..HudInfo::default()
        },
        HudInfo {
            lap_panel: false,
            label: "Carrera contra la IA".to_owned(),
            ..HudInfo::default()
        },
        HudInfo {
            lap_panel: false,
            label_panel: false,
            ..HudInfo::default()
        },
    ];
    let mut hud = Hud::new(&harbor());
    for info in &states {
        for text in [
            "Sin récord",
            "Hay versiones nuevas en el entrenamiento y otra más",
        ] {
            let mut canvas = frame();
            hud.notify(text, 10.0);
            hud.draw(&mut canvas, &[], info, 1.0 / 60.0, 10.0);
            if !info.lap_panel {
                overlays::standings(&mut canvas, &mut hud, &rows, (3, 3), Some(2));
                racehud::lap_counter(&mut canvas, &mut hud, (1, 3), "0:10,00", "0:10,00", None);
                racehud::position(&mut canvas, &mut hud, 3, 3, 5.0);
            }
            assert_apart(hud.reserved(), text);
            hud.draw_notice(&mut canvas, 10.0);
            let rect = hud.notice_rect().expect("the notice shows");
            assert_eq!(overlapped(&hud, rect).next(), None, "{text}: {rect:?}");
        }
    }
}

#[test]
fn a_notice_finds_room_even_with_the_brain_and_the_chart() {
    let mut hud = Hud::new(&harbor());
    let mut canvas = frame();
    let info = HudInfo {
        label: "Versión 401k pasos".to_owned(),
        extra: ["Puerto", "Versión 1 de 8", "H: ayuda"]
            .map(str::to_owned)
            .to_vec(),
        ..HudInfo::default()
    };
    hud.draw(&mut canvas, &[], &info, 1.0 / 60.0, 10.0);
    let none: &[f64] = &[];
    let mut brain = BrainPanel::default();
    let what = data(None, (0.0, 0.0), Some(none));
    brain.draw(&mut canvas, Some(&mut hud), (3, 47), &what);
    let chart = RewardChart {
        size: (92, 56),
        log_x: true,
    };
    overlays::chart_panel(&mut canvas, &mut hud, chart, &[], None);
    hud.notify("Nueva versión: 401k pasos", 10.0);
    hud.draw_notice(&mut canvas, 10.0);
    let rect = hud.notice_rect().expect("the notice shows");
    assert_eq!(overlapped(&hud, rect).next(), None);
}

#[test]
fn a_card_steers_clear_of_the_reward_chart() {
    let (mut canvas, mut hud) = stage(&[]);
    let chart = RewardChart {
        size: (92, 56),
        log_x: true,
    };
    overlays::chart_panel(&mut canvas, &mut hud, chart, &[], None);
    let plate = hud.reserved()[0];
    let lines = ["Desde sin entrenar hasta la última"];
    let card = overlays::card(&mut canvas, &mut hud, "Sin entrenar", &lines, 1.0, 4.0);
    assert!(!card.expect("the card shows").overlaps(&plate));
}

#[test]
fn the_race_panels_have_their_own_places() {
    let (mut canvas, mut hud) = stage(&[]);
    let rows = [
        standing(1, "IA 1", "2/3"),
        standing(2, "IA 2", "2/3"),
        standing(3, "Tú", "1/3"),
        standing(4, "IA 4", "META"),
    ];
    overlays::standings(&mut canvas, &mut hud, &rows, (3, 3), Some(2));
    let best = Some("0:29,80");
    racehud::lap_counter(&mut canvas, &mut hud, (2, 3), "1:23,45", "0:30,12", best);
    racehud::position(&mut canvas, &mut hud, 3, 4, 5.0);
    assert_apart(hud.reserved(), "race");
    let place = hud.reserved()[2];
    assert!(
        place.bottom() < 159 && place.right() <= 320,
        "above the speed"
    );
}

#[test]
fn the_big_signs_and_the_results_cover_no_panel_with_seven_versions_racing() {
    let rows: Vec<String> = (1..8).map(|i| format!("{}k pasos", i * 100)).collect();
    let rows: Vec<Standing> = rows
        .iter()
        .enumerate()
        .map(|(ramp, label)| Standing {
            ramp,
            label,
            note: "1/2",
        })
        .collect();
    let info = HudInfo {
        label: "Carrera de versiones".to_owned(),
        extra: ["Puerto", "2 vueltas", "Sigues a 1,5M pasos"]
            .map(str::to_owned)
            .to_vec(),
        lap_panel: false,
        ..HudInfo::default()
    };
    let mut hud = Hud::new(&harbor());
    let mut canvas = frame();
    let mut drawn = 0;
    let panels = |canvas: &mut Surface, hud: &mut Hud| {
        hud.draw(canvas, &[], &info, 1.0 / 60.0, 10.0);
        overlays::standings(canvas, hud, &rows, (3, 3), Some(1));
    };
    for step in (0..241).step_by(5) {
        panels(&mut canvas, &mut hud);
        if let Some(sign) = racehud::countdown(&mut canvas, &mut hud.clone(), step, 180, 60, None) {
            drawn += 1;
            assert_eq!(overlapped(&hud, sign).next(), None, "{step}");
        }
    }
    assert!(drawn > 20);
    for age in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0] {
        for text in ["ÚLTIMA VUELTA", "¡META!"] {
            panels(&mut canvas, &mut hud);
            let sign = racehud::banner(&mut canvas, &mut hud.clone(), text, age, AMBER, None)
                .expect("the banner shows");
            assert_eq!(overlapped(&hud, sign).next(), None, "{text} {age}");
        }
    }
}

#[test]
fn the_results_card_covers_no_panel_of_a_view_from_above() {
    // The two data blocks and the lap bar, the right one as wide as its longest label.
    for right in [(232, 27, 85, 48), (200, 27, 117, 57)] {
        let (mut canvas, mut hud) = stage(&[(3, 27, 80, 48), right]);
        racehud::lap_counter(&mut canvas, &mut hud, (3, 3), "1:20,00", "0:26,10", None);
        let others = hud.reserved().to_vec();
        let what = Results {
            title: "Resultados",
            place: None,
            lines: &TRIAL_ROWS,
        };
        let card = racehud::results(&mut canvas, &mut hud, &what, &mut next(), 1.0);
        let card = card.expect("the card shows");
        assert!(canvas.rect().union(&card) == canvas.rect());
        assert!(
            others.iter().all(|panel| !panel.overlaps(&card)),
            "{card:?}"
        );
    }
}

#[test]
fn the_time_trial_panel_never_changes_width_nor_reaches_the_lap_bar() {
    let mut hud = Hud::new(&harbor());
    let mut canvas = frame();
    let mut widths = Vec::new();
    for (record, last, delta) in [
        (None, None, None),
        (Some(46.22), Some(46.22), Some(-0.42)),
        (Some(71.11), Some(111.11), Some(12.34)),
        (Some(60.0), Some(59.99), Some(0.0)),
    ] {
        let info = HudInfo {
            lap_panel: false,
            trial: Some(TrialHud {
                record,
                last,
                delta,
                goal: None,
            }),
            ..HudInfo::default()
        };
        for laps in [1, 3] {
            hud.draw(&mut canvas, &[], &info, 1.0 / 60.0, 10.0);
            widths.push(hud.reserved()[0].w);
            let lap = (laps, 3);
            let best = Some("0:46,22");
            racehud::lap_counter(&mut canvas, &mut hud, lap, "2:19,78", "0:46,22", best);
            assert_apart(hud.reserved(), "trial");
        }
    }
    widths.dedup();
    assert_eq!(widths.len(), 1);
}

#[test]
fn the_help_plates_of_the_game_fit_the_canvas() {
    let rows: Vec<HelpRow> = (0..16)
        .map(|_| help_row("Mayús + ↑↓", "Cambiar la versión que se ve", false))
        .collect();
    let panel = overlays::build_help(None, &[rows.clone(), rows]);
    assert!(panel.width() <= 320 && panel.height() <= 180);
}

#[test]
fn a_notice_does_not_cover_the_countdown_nor_jump_around_it() {
    let (mut canvas, mut hud) = stage(&[]);
    hud.notify("Sin récord en este circuito", 0.0);
    let mut places = Vec::new();
    for step in 0..150 {
        hud.begin_frame();
        let sign = racehud::countdown(&mut canvas, &mut hud, step, 180, 60, None);
        hud.draw_notice(&mut canvas, f64::from(step as i32) / 60.0);
        let notice = hud.notice_rect().expect("still up");
        assert!(sign.is_none_or(|sign| !sign.overlaps(&notice)), "{step}");
        if places.last() != Some(&notice) {
            places.push(notice);
        }
    }
    assert!(places.len() <= 2, "it moved {} times", places.len() - 1);
}

#[test]
fn countdown_and_banners_draw_their_words_without_bold() {
    let (mut canvas, hud) = stage(&[]);
    // A third of a second in, the pop is over.
    let sign =
        racehud::countdown(&mut canvas, &mut hud.clone(), 200, 180, 60, None).expect("shows");
    assert_eq!(sign.size(), bigtext::size("¡YA!", 6, false));
    let sign =
        racehud::banner(&mut canvas, &mut hud.clone(), "¡META!", 0.5, AMBER, None).expect("shows");
    assert_eq!(sign.size(), bigtext::size("¡META!", 4, false));
}

#[test]
fn ray_colours_run_from_warm_to_cool_and_the_panel_stays_in_its_rectangle() {
    let observation = Sample::new(11).observation();
    let values = [1.0, 2.0];
    let mut panel = BrainPanel::default();
    let (w, h) = panel.size();
    assert!(w <= 320 / 3 && h <= 180 * 2 / 3);
    let before = frame();
    let mut after = frame();
    let what = data(Some(&observation), (0.0, 0.0), Some(&values));
    panel.draw(&mut after, None, (10, 10), &what);
    let inside = Rect::new(10, 10, w, h);
    let mut changed = 0;
    for y in 0..180 {
        for x in 0..320 {
            if before.get(x, y) != after.get(x, y) {
                assert!(inside.contains((x, y)), "painted outside at {x}, {y}");
                changed += 1;
            }
        }
    }
    assert!(changed > inside.area() / 2);
    assert!(!after.pixels.contains(&rgb(ui::RED)), "red means error");
}

#[test]
fn the_action_bars_follow_the_action() {
    let observation = Sample::new(11).observation();
    let none: &[f64] = &[];
    let mut panel = BrainPanel::default();
    let mut lit = |action, ink| {
        let what = data(Some(&observation), action, Some(none));
        let canvas = brain_frame(&mut panel, (0, 0), &what, 1);
        canvas.pixels.iter().filter(|&&p| p == rgb(ink)).count()
    };
    let idle = lit((0.0, 0.0), ui::BLUE);
    assert!(lit((1.0, 0.0), ui::BLUE) > idle && lit((-1.0, 0.0), ui::BLUE) > idle);
    let (none, half, full) = (
        lit((0.0, 0.0), ui::GREEN),
        lit((0.0, 0.5), ui::GREEN),
        lit((0.0, 1.0), ui::GREEN),
    );
    assert!(full > half && half > none);
}

#[test]
fn the_brain_panel_slides_in_from_its_edge_and_stays_in_the_free_space() {
    let mut panel = BrainPanel::default();
    let area = Rect::new(0, 0, 320, 180);
    panel.open(0.0);
    let (hidden, _) = panel.position(area, Side::Left, 20, 170, 0.0);
    let (x, y) = panel.position(area, Side::Left, 20, 170, 1.0);
    assert!(hidden < 0 && x >= 0);
    assert!(y >= 20 && y <= 170 - panel.size().1 + 20);
    let (right, _) = panel.position(area, Side::Right, 20, 170, 1.0);
    assert!(right + panel.size().0 <= area.right() && right > area.center_x());
}

#[test]
fn the_metrics_reader_waits_for_whole_lines() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("panels-metrics.csv");
    let write = |text: &str| std::fs::write(&path, text).expect("the file can be written");
    write("steps,reward_mean\n4096,1.5\nx,2\n8192,nan\n12288,3");
    let mut reader = MetricsReader::new(&path);
    assert!(reader.refresh());
    let steps: Vec<f64> = reader.rows().iter().map(|row| row["steps"]).collect();
    assert_eq!(steps, [4096.0, 8192.0]);
    assert!(!reader.refresh());
    let mut missing = MetricsReader::new(path.with_extension("none"));
    assert!(!missing.refresh() && missing.rows().is_empty());
}
