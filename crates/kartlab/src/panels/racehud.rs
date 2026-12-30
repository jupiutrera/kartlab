//! Race HUD: position, lap bar, countdown, banners and results.
//!
//! Shared by the race against the AI and the time trial. The big place, the 3-2-1 and the
//! banners are the interface letters drawn with a bigger cell (`kart_render::bigtext`). All of
//! them keep clear of the panels reserved in the [`Hud`]; a view without the driving HUD (seen
//! from above) keeps one anyway, and calls [`Hud::begin_frame`] itself.

use kart_render::bigtext::{self, AMBER, BANNER_SECONDS, COOL, Look, place_look, pop_extra};
use kart_render::font::measure_at;
use kart_render::hud::{Hud, free_rect};
use kart_render::palette::Ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

use super::choices::Choices;
use super::goals;
use crate::play::goals::Goal;
use crate::play::tips::Tips;

/// The speed plate of the HUD starts here: the place sits above it.
const SPEED_TOP: i32 = 159;
/// A tip takes this long to come in (s).
const TIP_IN: f64 = 0.25;
/// Where the bottom of a tip goes, in the 3D view.
pub const TIP_BOTTOM: i32 = CANVAS_H - 3;

/// `1º`, `2º`...
pub fn ordinal(place: usize) -> String {
    format!("{place}º")
}

/// The place in the bottom right corner, above the speed: a big number with a small "º" and
/// "/total", gold for the first, then silver, bronze and cooler. It pops when it changes, `age`
/// seconds ago.
pub fn position(canvas: &mut Surface, hud: &mut Hud, place: usize, total: usize, age: f64) {
    let look = place_look(place);
    let cell = 4 + pop_extra(age);
    let (number, of) = (place.to_string(), format!("/{total}"));
    let (number_w, number_h) = bigtext::size(&number, cell, true);
    let (mark_w, _) = bigtext::size("º", 2, false);
    let (of_w, of_h) = bigtext::size(&of, 2, false);
    let (right, bottom) = (CANVAS_W - 2, SPEED_TOP - 2);
    let x = right - mark_w.max(of_w) - number_w + cell;
    let top = bottom - number_h;
    hud.reserve(Rect::new(x, top, right - x, bottom - top));
    bigtext::draw_at(canvas, &number, cell, look, true, x, top);
    bigtext::draw_at(canvas, "º", 2, look, false, x + number_w - cell, top);
    bigtext::draw_at(
        canvas,
        &of,
        2,
        COOL,
        false,
        x + number_w - cell,
        bottom - of_h,
    );
}

/// `x` nudged sideways, away from the panels it would touch (the time-trial panel sits at the
/// left of the top bar).
pub fn clear_of_panels(panels: &[Rect], mut x: i32, y: i32, w: i32, h: i32) -> i32 {
    let mut panels = panels.to_vec();
    panels.sort_by_key(|panel| panel.x);
    for _ in 0..2 {
        for panel in &panels {
            let bar = Rect::new(x, y, w, h);
            if bar.overlaps(panel) {
                x = if panel.center_x() < bar.center_x() {
                    panel.right() + 3
                } else {
                    panel.x - 3 - w
                };
            }
        }
    }
    x.max(3).min(CANVAS_W - 3 - w)
}

/// A bar at the top centre: the lap and the total, then the time of this lap and the best one. It
/// replaces the lap panel of the driving HUD; the notices go just below.
pub fn lap_counter(
    canvas: &mut Surface,
    hud: &mut Hud,
    (lap, laps): (i64, i64),
    total_time: &str,
    lap_time: &str,
    best: Option<&str>,
) {
    let left = [format!("VUELTA {lap}/{laps}"), format!("Vuelta {lap_time}")];
    let right = [
        format!("Total {total_time}"),
        best.map_or(String::new(), |best| format!("Mejor {best}")),
    ];
    let width = (0..2)
        .map(|row| ui::measure(&left[row]) + ui::measure(&right[row]))
        .max()
        .unwrap_or(0);
    let (w, y) = (width + 20, 3);
    let x = clear_of_panels(hud.reserved(), (CANVAS_W - w) / 2, y, w, 21);
    ui::plate(canvas, hud.reserve(Rect::new(x, y, w, 21)), ui::SLATE);
    let inks = [(ui::YELLOW, ui::WHITE), (ui::STONE_LIGHT, ui::STONE_LIGHT)];
    for (row, (left_ink, right_ink)) in inks.into_iter().enumerate() {
        let ty = y + 4 + 8 * row as i32;
        Text::new(&left[row])
            .ink(left_ink)
            .tabular()
            .draw(canvas, x + 5, ty);
        Text::new(&right[row])
            .ink(right_ink)
            .right()
            .tabular()
            .draw(canvas, x + w - 5, ty);
    }
}

/// 3, 2, 1 in big digits, then "¡YA!" for a moment, clear of the panels. `sign_y` moves it from
/// its usual height.
pub fn countdown(
    canvas: &mut Surface,
    hud: &mut Hud,
    frame: i64,
    start_frames: i64,
    fps: i64,
    sign_y: Option<i32>,
) -> Option<Rect> {
    let sign = match sign_y {
        Some(y) => bigtext::countdown_at(canvas, frame, start_frames, fps, y, hud.reserved()),
        None => bigtext::countdown(canvas, frame, start_frames, fps, hud.reserved()),
    };
    sign.map(|rect| hud.reserve(rect))
}

/// A word across the upper half ("ÚLTIMA VUELTA", "¡META!"): pops in, holds and leaves.
pub fn banner(
    canvas: &mut Surface,
    hud: &mut Hud,
    text: &str,
    age: f64,
    look: Look,
    sign_y: Option<i32>,
) -> Option<Rect> {
    let panels = hud.reserved();
    let sign = match sign_y {
        Some(y) => bigtext::banner_at(canvas, text, age, BANNER_SECONDS, look, y, panels),
        None => bigtext::banner(canvas, text, age, BANNER_SECONDS, look, panels),
    };
    sign.map(|rect| hud.reserve(rect))
}

/// What the player sees while going the wrong way round, `age` seconds after noticing.
pub fn wrong_way(canvas: &mut Surface, hud: &mut Hud, age: f64, sign_y: Option<i32>) {
    // It pops in as a banner and stays.
    let age = age.min(BANNER_SECONDS / 2.0);
    banner(canvas, hud, "DIRECCIÓN CONTRARIA", age, AMBER, sign_y);
}

/// What to press, on a plate between the minimap and the speed that comes up from below. The
/// bottom of the plate is at `bottom`.
pub fn tip(canvas: &mut Surface, hud: &mut Hud, tips: &Tips, bottom: i32) {
    let (Some((_, age)), Some(text)) = (tips.shown(), tips.text()) else {
        return;
    };
    let width: i32 = text.iter().map(|(piece, _)| ui::measure(piece) + 1).sum();
    let (w, h) = (width + 13, 15);
    let out = (1.0 - ui::ease_out(age / TIP_IN)) * f64::from(CANVAS_H + h - bottom);
    let y = bottom - h;
    // Centred, or with some air to the panel at its side.
    let x = clear_of_panels(hud.reserved(), (CANVAS_W - w) / 2 - 1, y, w + 2, h) + 1;
    let plate = Rect::new(x, y + out.round_ties_even() as i32, w, h);
    ui::plate(canvas, hud.reserve(plate), ui::NAVY);
    let mut x = plate.x + 7;
    for (piece, ink) in &text {
        x += ui::text(canvas, piece, x, plate.y + 4, *ink) + 1;
    }
}

/// What the results card says.
#[derive(Clone, Copy, Debug)]
pub struct Results<'a> {
    pub title: &'a str,
    pub place: Option<usize>,
    /// The rows of the table, cells apart by two spaces; a row with one cell is a sentence that
    /// spans the columns.
    pub lines: &'a [(&'a str, Ink)],
    /// The goals of the circuit, in a row of their own under the table.
    pub goals: &'a [Goal],
}

/// The cells of a row: apart by two spaces or more.
fn cells(line: &str) -> Vec<&str> {
    let mut cells = Vec::new();
    let mut rest = line;
    while let Some(at) = rest.find("  ") {
        cells.push(&rest[..at]);
        rest = rest[at..].trim_start_matches(' ');
    }
    cells.push(rest);
    cells
}

/// Top left corner of the card: centred if no panel is there, else the nearest spot that touches
/// none. It only depends on the panels, so the card stays put while they do.
fn results_spot(w: i32, h: i32, panels: &[Rect]) -> Rect {
    let mut offsets: Vec<(i32, i32)> = (-96..97)
        .step_by(8)
        .flat_map(|dx| (-72..97).step_by(4).map(move |dy| (dx, dy)))
        .collect();
    offsets.sort_by_key(|&(dx, dy)| dx * dx + dy * dy);
    let (x0, y0) = ((CANVAS_W - w) / 2, (CANVAS_H - h) / 2);
    free_rect(
        w,
        h,
        offsets.into_iter().map(|(dx, dy)| (x0 + dx, y0 + dy)),
        panels,
    )
}

/// The results panel: a big place (if any), the title, the table and what can be done next,
/// `age` seconds after the finish. Returns where the card is once it shows.
pub fn results(
    canvas: &mut Surface,
    hud: &mut Hud,
    what: &Results,
    next: &mut Choices,
    age: f64,
) -> Option<Rect> {
    let alpha = (age / 0.4).clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return None;
    }
    let rows: Vec<(Vec<&str>, Ink)> = what
        .lines
        .iter()
        .map(|&(line, ink)| (cells(line), ink))
        .collect();
    let mut widths = vec![0; rows.iter().map(|(cells, _)| cells.len()).max().unwrap_or(1)];
    let mut sentence_w = 0;
    for (cells, _) in &rows {
        if let [sentence] = cells[..] {
            sentence_w = sentence_w.max(ui::measure(sentence));
        } else {
            for (width, cell) in widths.iter_mut().zip(cells) {
                *width = (*width).max(measure_at(cell, 1, true));
            }
        }
    }
    let gap = 8;
    let table_w = widths.iter().sum::<i32>() + gap * (widths.len() as i32 - 1);
    let badge = what.place.map(|place| {
        let text = ordinal(place);
        let size = bigtext::size(&text, 3, true);
        (text, place_look(place), size)
    });
    let badge_size = badge.as_ref().map(|&(_, _, size)| size);
    let (buttons_w, buttons_h) = next.row_size();
    let head_w = measure_at(what.title, 2, false) + badge_size.map_or(0, |(w, _)| w + 8);
    let goals_w = goals::width(what.goals);
    let w = table_w
        .max(sentence_w)
        .max(head_w)
        .max(buttons_w)
        .max(goals_w)
        + 24;
    let top_h = badge_size.map_or(0, |(_, h)| h).max(14);
    // A sentence after the table gets a little air.
    let airy: Vec<bool> = (0..rows.len())
        .map(|k| k > 0 && rows[k].0.len() == 1 && rows[k - 1].0.len() > 1)
        .collect();
    let air = 3 * airy.iter().filter(|&&gap| gap).count() as i32;
    let goals_h = if what.goals.is_empty() { 0 } else { 12 };
    let h = 8 + top_h + 8 + 9 * rows.len() as i32 + air + goals_h + 6 + buttons_h + 7;
    let card = results_spot(w, h, hud.reserved());
    let x = card.x;
    let y = card.y + ((1.0 - alpha) * 12.0).round_ties_even() as i32;
    ui::plate(canvas, hud.reserve(Rect::new(x, y, w, h)), ui::NAVY);
    canvas.fill_rect(Rect::new(x + 1, y + 1, 3, h - 2), rgb(ui::YELLOW));
    let mut left = x + 12;
    if let Some((text, look, (badge_w, _))) = &badge {
        bigtext::draw_at(canvas, text, 3, *look, true, left, y + 6);
        left += badge_w + 8;
    }
    Text::new(what.title)
        .ink(ui::WHITE)
        .scale(2)
        .draw(canvas, left, y + 8 + (top_h - 14) / 2);
    let mut row_y = y + 8 + top_h + 8;
    for ((cells, ink), airy) in rows.iter().zip(airy) {
        if airy {
            row_y += 3;
        }
        if let [sentence] = cells[..] {
            ui::text(canvas, sentence, x + 12, row_y, *ink);
        } else {
            let mut cursor = x + 12;
            for (cell, width) in cells.iter().zip(&widths) {
                Text::new(cell)
                    .ink(*ink)
                    .tabular()
                    .draw(canvas, cursor, row_y);
                cursor += width + gap;
            }
        }
        row_y += 9;
    }
    if goals_h > 0 {
        goals::row(canvas, what.goals, x + 12, row_y + 3);
        row_y += goals_h;
    }
    next.draw_row(canvas, x + 12, row_y + 6);
    Some(card)
}
