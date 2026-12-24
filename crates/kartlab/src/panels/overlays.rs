//! Panels, cards and counters painted over the world, shared by the screens and the videos.
//!
//! Every panel reserves its rectangle in the [`Hud`], so that notices, cards and big lettering
//! keep clear of it.

use std::path::Path;

use kart_render::bigtext;
use kart_render::font::{self, measure_at};
use kart_render::hud::Hud;
use kart_render::palette::kart_ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, Text, ease_out, rgb};

use crate::play::drivers::format_steps;
use crate::play::training::player_name;
use kart_render::{CANVAS_H, CANVAS_W};

use super::chart::{MetricsRow, RewardChart};

/// How long a card stays up by default (s).
pub const CARD_SECONDS: f64 = 2.0;
/// The longest name in the standings (px).
const STANDING_NAME: i32 = 90;
/// Room for the arrow at each end of a timeline that does not fit (px).
const ARROW: i32 = 8;
const MONTHS: [&str; 12] = [
    "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic",
];

pub fn ease_in_out(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    3.0 * t * t - 2.0 * t * t * t
}

/// A version of the AI as the player knows it.
pub fn version_name(steps: u64) -> String {
    if steps == 0 {
        return "Sin entrenar".to_owned();
    }
    let noun = if steps == 1 { "paso" } else { "pasos" };
    format!("{} {noun}", format_steps(steps))
}

/// Exact step counter with Spanish thousands separators: `1.503.232`.
pub fn count_steps(steps: u64) -> String {
    ui::fmt_count(steps)
}

/// A setting notice, always in the same form: `Sensores: Sí`.
pub fn toggle_text(name: &str, value: bool) -> String {
    format!("{name}: {}", if value { "Sí" } else { "No" })
}

/// A training as the player knows it: `Todos los circuitos, 4 nov` for the folder
/// `2026-11-04_2159_random-tracks`. The folder name itself never goes on screen.
pub fn run_title(run: &Path) -> String {
    let name = run.file_name().map_or_else(
        || run.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    dated_title(&name).unwrap_or_else(|| player_name(&name).to_owned())
}

/// `label, day month` of a folder called `yyyy-mm-dd_hhmm_label`.
fn dated_title(name: &str) -> Option<String> {
    let mut parts = name.splitn(3, '_');
    let (date, time, label) = (parts.next()?, parts.next()?, parts.next()?);
    let digits = |text: &str, count: usize| {
        (text.len() == count && text.bytes().all(|c| c.is_ascii_digit()))
            .then(|| text.parse::<usize>().ok())
            .flatten()
    };
    let mut date = date.split('-');
    digits(date.next()?, 4)?;
    let month = digits(date.next()?, 2)?;
    let day = digits(date.next()?, 2)?;
    digits(time, 4)?;
    if date.next().is_some() || label.is_empty() {
        return None;
    }
    let month = MONTHS.get(month.checked_sub(1)?)?;
    Some(format!("{}, {day} {month}", player_name(label)))
}

/// Cover the canvas with dark ink in dither steps: 0 leaves it as it is, 1 is black.
pub fn dim(canvas: &mut Surface, amount: f64) {
    if amount > 0.003 {
        let level = (amount.min(1.0) * 4.0).round_ties_even() as i32;
        let whole = canvas.rect();
        ui::dither(canvas, whole, level, ui::NIGHT);
    }
}

/// A centred title card that steps up while it comes in and goes out, `age` seconds after it
/// appeared. Returns where it went, if it shows.
pub fn card(
    canvas: &mut Surface,
    hud: &mut Hud,
    title: &str,
    lines: &[&str],
    age: f64,
    life: f64,
) -> Option<Rect> {
    let (fade_in, fade_out) = (0.45, 0.4);
    let alpha = ease_out(age / fade_in) * ((life - age) / fade_out).clamp(0.0, 1.0);
    if alpha <= 0.003 {
        return None;
    }
    let title = font::ellipsize_at(title, CANVAS_W - 40, 2);
    let body: Vec<String> = lines
        .iter()
        .map(|line| font::ellipsize(line, CANVAS_W - 40))
        .collect();
    let w = body
        .iter()
        .map(|line| ui::measure(line))
        .fold(measure_at(&title, 2, false), i32::max)
        + 22;
    let h = 8 + 14 + 6 + 9 * body.len() as i32 + 4;
    let spots = [0, 28, 56].into_iter().flat_map(|dy| {
        [0, -30, -60, -90, -120, 30, 60].map(|dx| ((CANVAS_W - w) / 2 + dx, 64 - h / 2 + dy))
    });
    let rect = hud.reserve(hud.free_rect(w, h, spots));
    let (x, y) = (
        rect.x,
        rect.y + ((1.0 - alpha) * 12.0).round_ties_even() as i32,
    );
    ui::plate(canvas, Rect::new(x, y, w, h), ui::NAVY);
    canvas.fill_rect(Rect::new(x + 1, y + 1, 3, h - 2), rgb(ui::YELLOW));
    Text::new(&title)
        .ink(ui::WHITE)
        .scale(2)
        .draw(canvas, x + 12, y + 8);
    for (line, row) in body.iter().zip(0..) {
        ui::text(canvas, line, x + 12, y + 28 + 9 * row, ui::STONE_LIGHT);
    }
    Some(rect)
}

/// Top centre panel with the training step counter.
pub fn counter(canvas: &mut Surface, hud: &mut Hud, steps: u64, subtitle: &str) {
    let number = count_steps(steps);
    let w = measure_at(&number, 2, true).max(ui::measure(subtitle)) + 16;
    let x = (CANVAS_W - w) / 2;
    ui::plate(canvas, hud.reserve(Rect::new(x, 3, w, 33)), ui::SLATE);
    Text::new(&number)
        .ink(ui::WHITE)
        .scale(2)
        .center()
        .tabular()
        .draw(canvas, CANVAS_W / 2, 7);
    Text::new(subtitle)
        .ink(ui::STONE_LIGHT)
        .center()
        .draw(canvas, CANVAS_W / 2, 24);
}

/// A row of the ranking.
#[derive(Clone, Copy, Debug)]
pub struct Standing<'a> {
    pub ramp: usize,
    pub label: &'a str,
    pub note: &'a str,
}

/// Ranking panel with its top left at `at`, the first row first. `focus` is the row to highlight
/// (the kart the camera follows, or the player).
pub fn standings(
    canvas: &mut Surface,
    hud: &mut Hud,
    rows: &[Standing],
    at: (i32, i32),
    focus: Option<usize>,
) {
    let widest = |text: fn(&Standing) -> i32| rows.iter().map(text).max().unwrap_or(0);
    let label_w = widest(|row| ui::measure(row.label)).min(STANDING_NAME);
    // With seconds, the panel is as wide with "0,4 s" as with "12,3 s".
    let seconds = rows.iter().any(|row| row.note.ends_with(" s"));
    let least = if seconds { ui::measure("88,8 s") } else { 0 };
    let note_w = widest(|row| ui::measure(row.note)).max(least);
    let w = 4 + 7 + 9 + label_w + 10 + note_w + 4;
    let h = 9 * rows.len() as i32 + 5;
    ui::plate(canvas, hud.reserve(Rect::new(at.0, at.1, w, h)), ui::SLATE);
    for (i, row) in rows.iter().enumerate() {
        let y = at.1 + 3 + 9 * i as i32;
        let chosen = focus == Some(i);
        if chosen {
            // A marker besides the colour.
            ui::icon(canvas, Icon::Right, at.0 + 1, y + 1, ui::YELLOW);
        }
        ui::text(canvas, &(i + 1).to_string(), at.0 + 8, y, ui::STONE_LIGHT);
        ui::icon_outlined(
            canvas,
            Icon::Dot,
            at.0 + 15,
            y + 1,
            kart_ink(row.ramp),
            ui::NIGHT,
        );
        let ink = if chosen { ui::YELLOW } else { ui::TEXT };
        let label = ui::ellipsize(row.label, label_w);
        ui::text(canvas, &label, at.0 + 24, y, ink);
        Text::new(row.note)
            .ink(ui::STONE_LIGHT)
            .right()
            .draw(canvas, at.0 + w - 4, y);
    }
}

/// The reward chart, centred on the right edge.
pub fn chart_panel(
    canvas: &mut Surface,
    hud: &mut Hud,
    chart: RewardChart,
    rows: &[MetricsRow],
    marker: Option<u64>,
) {
    let (w, h) = chart.size;
    let rect = hud.reserve(Rect::new(CANVAS_W - 3 - w, (CANVAS_H - h) / 2, w, h));
    chart.draw(canvas, (rect.x, rect.y), rows, marker);
}

/// Bottom strip with the versions on the way, between the panels at both sides; the current one
/// is highlighted. If they do not all fit, the ones around it, with an arrow where there are more.
pub fn timeline(canvas: &mut Surface, hud: &mut Hud, names: &[&str], current: usize) {
    let h = 15;
    let y = CANVAS_H - 3 - h;
    let (mut left, mut right) = (0, CANVAS_W);
    for panel in hud.reserved().iter().filter(|panel| panel.bottom() > y) {
        if panel.x + panel.w / 2 < CANVAS_W / 2 {
            left = left.max(panel.right());
        } else {
            right = right.min(panel.x);
        }
    }
    let widths: Vec<i32> = names.iter().map(|name| ui::measure(name)).collect();
    let room = right - left - 20;
    let taken = |from: usize, to: usize, gap: i32| {
        widths[from..to].iter().sum::<i32>() + gap * (to - from) as i32 - gap
    };
    let gap = (3..=8)
        .rev()
        .find(|&gap| taken(0, names.len(), gap) <= room);
    let (mut from, mut to) = (0, names.len());
    if gap.is_none() {
        (from, to) = (current, current + 1);
        loop {
            let fits = |from, to| taken(from, to, 8) <= room - 2 * ARROW;
            let (before, after) = (from, to);
            if to < names.len() && fits(from, to + 1) {
                to += 1;
            }
            if from > 0 && fits(from - 1, to) {
                from -= 1;
            }
            if (from, to) == (before, after) {
                break;
            }
        }
    }
    let arrows = if gap.is_none() { 2 * ARROW } else { 0 };
    let gap = gap.unwrap_or(8);
    let w = taken(from, to, gap) + arrows + 10;
    let x = left + (right - left - w) / 2;
    ui::plate(canvas, hud.reserve(Rect::new(x, y, w, h)), ui::SLATE);
    if from > 0 {
        ui::icon(canvas, Icon::Left, x + 4, y + 4, ui::STONE_LIGHT);
    }
    if to < names.len() {
        ui::icon(canvas, Icon::Right, x + w - 8, y + 4, ui::STONE_LIGHT);
    }
    let mut cursor = x + 5 + arrows / 2;
    for i in from..to {
        let ink = match i.cmp(&current) {
            std::cmp::Ordering::Equal => ui::YELLOW,
            std::cmp::Ordering::Less => ui::TEXT,
            std::cmp::Ordering::Greater => ui::STONE,
        };
        ui::text(canvas, names[i], cursor, y + 3, ink);
        if i == current {
            ui::hline(canvas, cursor, y + 11, widths[i], ui::YELLOW);
        }
        cursor += widths[i] + gap;
    }
}

/// 3, 2, 1 before `start_frames` and "¡YA!" right after, in big letters, clear of the panels.
pub fn countdown(
    canvas: &mut Surface,
    hud: &mut Hud,
    frame: i64,
    start_frames: i64,
    fps: i64,
) -> Option<Rect> {
    let sign = bigtext::countdown(canvas, frame, start_frames, fps, hud.reserved());
    sign.map(|rect| hud.reserve(rect))
}

/// A row of a help plate.
#[derive(Clone, Copy, Debug)]
pub struct HelpRow<'a> {
    pub key: &'a str,
    pub action: &'a str,
    /// The key is the title of a group of rows.
    pub heading: bool,
}

/// A help plate: columns side by side, each with the width its own rows need.
pub fn build_help(title: Option<&str>, columns: &[Vec<HelpRow>]) -> Surface {
    let widths: Vec<(i32, i32)> = columns
        .iter()
        .map(|column| {
            let keys = column.iter().filter(|row| !row.heading);
            let key_w = keys.map(|row| ui::measure(row.key)).max().unwrap_or(0) + 6;
            let actions = column.iter().map(|row| ui::measure(row.action));
            (key_w, key_w + actions.max().unwrap_or(0))
        })
        .collect();
    let gap = 8;
    let lines = columns.iter().map(Vec::len).max().unwrap_or(0) as i32;
    let columns_w: i32 = widths.iter().map(|&(_, w)| w).sum();
    let width = (columns_w + gap * (columns.len() as i32 - 1) + 16).min(CANVAS_W - 4);
    let top = if title.is_some() { 26 } else { 9 };
    let height = top + lines * 9 + 6;
    let mut panel = Surface::new(width, height);
    ui::plate(&mut panel, Rect::new(0, 0, width, height), ui::NAVY);
    panel.fill_rect(Rect::new(1, 1, width - 2, 2), rgb(ui::YELLOW));
    if let Some(title) = title {
        Text::new(title)
            .ink(ui::WHITE)
            .scale(2)
            .draw(&mut panel, 8, 8);
    }
    let mut x = 8;
    for (column, (key_w, column_w)) in columns.iter().zip(widths) {
        for (row, y) in column.iter().zip((top..).step_by(9)) {
            if row.heading {
                ui::text(&mut panel, row.key, x, y, ui::YELLOW);
            } else {
                ui::text(&mut panel, row.key, x, y, ui::WHITE);
                ui::text(&mut panel, row.action, x + key_w, y, ui::STONE_LIGHT);
            }
        }
        x += column_w + gap;
    }
    panel
}

/// The keys of a screen, in two columns: the first `left` rows go on the left.
pub fn help_plate(rows: &[(&str, &str)], left: usize) -> Surface {
    fn column<'a>(rows: &[(&'a str, &'a str)]) -> Vec<HelpRow<'a>> {
        rows.iter()
            .map(|&(key, action)| HelpRow {
                key,
                action,
                heading: false,
            })
            .collect()
    }
    let plate = build_help(None, &[column(&rows[..left]), column(&rows[left..])]);
    // As wide as it can be: something did not fit.
    debug_assert!(plate.width() < CANVAS_W - 4, "the help is cut");
    plate
}

/// A help plate in the middle of a dimmed frame.
pub fn draw_help(canvas: &mut Surface, plate: &Surface) {
    dim(canvas, 0.5);
    let (w, h) = plate.size();
    canvas.blit(plate, (CANVAS_W - w) / 2, (CANVAS_H - h) / 2);
}
