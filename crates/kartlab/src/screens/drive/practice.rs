//! What going over a stretch adds to the driving screen: the times of the attempts, what there is
//! to say about them and the lines where they start and stop. The rules are in
//! [`crate::play::practice`].

use kart_core::track::Track;
use kart_render::font::measure_at;
use kart_render::hud::{Hud, format_delta};
use kart_render::palette::Ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, fmt_clock};

use crate::play::practice::{Event, Practice};
use crate::sound::Cue;

/// The lines across the road.
pub const LINE: Ink = ui::YELLOW;
/// How thick they are (m).
pub const LINE_WIDTH: f64 = 0.8;

/// A name, a time and its colour.
pub type Row = (&'static str, String, Ink);

fn title(practice: &Practice) -> &'static str {
    match practice.number {
        1 => "TU PEOR TRAMO",
        2 => "TRAMO 2",
        _ => "TRAMO 3",
    }
}

/// The time of this attempt goes apart, bigger.
pub fn time(practice: &Practice) -> (String, Ink) {
    let ink = match practice.age() {
        Some(_) if practice.time() < practice.mine => ui::GREEN,
        Some(_) => ui::ORANGE,
        None => ui::WHITE,
    };
    (fmt_clock(Some(practice.time())), ink)
}

/// The times to beat.
pub fn rows(practice: &Practice) -> [Row; 3] {
    let gold = practice.best.map_or(ui::STONE, |_| ui::YELLOW);
    [
        ("MEJOR", fmt_clock(practice.best), gold),
        ("ANTES", fmt_clock(Some(practice.mine)), ui::STONE_LIGHT),
        ("IA", fmt_clock(Some(practice.ai)), ui::STONE_LIGHT),
    ]
}

/// In the 3D view, where the panel of the lap goes.
pub fn panel(canvas: &mut Surface, hud: &mut Hud, practice: &Practice) {
    let rows = rows(practice);
    let names = rows.iter().map(|(name, _, _)| ui::measure(name)).max();
    let table = names.unwrap_or(0) + 6 + measure_at("0:00,00", 1, true);
    let w = table.max(ui::measure(title(practice))) + 8;
    let h = 41 + 9 * rows.len() as i32;
    let (x, y) = (3, 3);
    ui::plate(canvas, hud.reserve(Rect::new(x, y, w, h)), ui::SLATE);
    ui::text(canvas, title(practice), x + 4, y + 4, ui::YELLOW);
    let attempt = format!("Intento {}", practice.attempt);
    ui::text(canvas, &attempt, x + 4, y + 13, ui::TEXT);
    let (time, ink) = time(practice);
    Text::new(&time)
        .ink(ink)
        .scale(2)
        .tabular()
        .draw(canvas, x + 4, y + 23);
    for ((name, value, ink), row) in rows.iter().zip(0..) {
        let y = y + 40 + 9 * row;
        ui::text(canvas, name, x + 4, y, ui::STONE_LIGHT);
        Text::new(value)
            .ink(*ink)
            .right()
            .tabular()
            .draw(canvas, x + w - 4, y);
    }
}

/// What to play when something happens in an attempt, and what to say if it has ended.
pub fn react(practice: &Practice, event: Event) -> (Cue, Option<String>) {
    let Event::Done { time, best, beaten } = event else {
        return (Cue::Count, None);
    };
    let cue = match (beaten, best) {
        (true, _) => Cue::Record,
        (false, true) => Cue::Lap,
        (false, false) => Cue::Back,
    };
    let gap = format_delta(time - practice.mine);
    (cue, Some(format!("Intento {}: {gap} s", practice.attempt)))
}

/// The two lines of the stretch, across the road. On a bridge they would be on the ground under
/// it.
pub fn lines(practice: &Practice, track: &Track) -> Vec<[(f64, f64); 2]> {
    let on_the_ground = practice
        .lines()
        .into_iter()
        .filter(|&s| track.height_at(s) == 0.0);
    on_the_ground.map(|s| across(track, s)).collect()
}

/// Both ends of a line across the road.
fn across(track: &Track, s: f64) -> [(f64, f64); 2] {
    [1.0, -1.0].map(|side| {
        let (x, y, _) = track.pose_at(s, side * track.half_width);
        (x, y)
    })
}
