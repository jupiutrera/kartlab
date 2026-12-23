//! What the pages share: the hooks a page has and the pieces they draw with.

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out, rgb};

use super::hub::Hub;
use crate::app::Key;

pub const W: i32 = kart_render::CANVAS_W;
/// Top of the capitals of a heading.
pub const HEADING_Y: i32 = 14;
/// Top of the capitals of the line of key hints.
pub const HINT_Y: i32 = 171;

/// One page of the menu.
pub trait Page {
    fn name(&self) -> &'static str;

    /// Which of its lines, cards or colours is marked: when it changes, it is heard.
    fn mark(&self) -> usize;

    /// What is chosen, on a picker.
    fn chosen(&self) -> Option<&str> {
        None
    }

    /// Extra darkness (0 to 255) over the backdrop, for pages with much to read.
    fn dim(&self) -> i32 {
        0
    }

    /// The kart of the backdrop would get in the way.
    fn hides_backdrop_kart(&self) -> bool {
        false
    }

    /// The training line goes in a strip along the top.
    fn shows_status(&self) -> bool {
        true
    }

    /// It comes on screen.
    fn enter(&mut self, hub: &Hub);

    fn key(&mut self, key: Key, hub: &mut Hub);

    fn motion(&mut self, _pos: (i32, i32), _hub: &mut Hub) {}

    fn click(&mut self, _pos: (i32, i32), _hub: &mut Hub) {}

    /// A notch of the wheel: `away` from the player or towards them.
    fn wheel(&mut self, _away: bool, _hub: &mut Hub) {}

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub);
}

/// -1 for up and left (arrows or WASD), 1 for down and right.
pub fn vertical(key: Key) -> Option<i32> {
    match key {
        Key::Up | Key::Char('w') => Some(-1),
        Key::Down | Key::Char('s') => Some(1),
        _ => None,
    }
}

pub fn horizontal(key: Key) -> Option<i32> {
    match key {
        Key::Left | Key::Char('a') => Some(-1),
        Key::Right | Key::Char('d') => Some(1),
        _ => None,
    }
}

/// Move `at` by `delta` in a list of `count`, round the ends.
pub fn wrapped(at: usize, delta: i32, count: usize) -> usize {
    (at as i32 + delta).rem_euclid(count.max(1) as i32) as usize
}

/// A thin scroll bar at `x`, from `top` and `height` pixels high, for `(first, shown, all)` rows.
pub fn scroll_bar(
    canvas: &mut Surface,
    (x, top, height): (i32, i32, i32),
    (first, shown, all): (usize, usize, usize),
) {
    let bar = round(f64::from(height) * shown as f64 / all as f64).max(6);
    let free = f64::from(height - bar) * first as f64 / (all - shown) as f64;
    canvas.fill_rect(Rect::new(x, top, 3, height), rgb(ui::SLATE));
    canvas.fill_rect(Rect::new(x, top + round(free), 3, bar), rgb(ui::YELLOW));
}

pub fn row_at(rects: &[Rect], pos: (i32, i32)) -> Option<usize> {
    rects.iter().position(|rect| rect.contains(pos))
}

/// Python's `round`, to pixels.
pub fn round(value: f64) -> i32 {
    value.round_ties_even() as i32
}

/// The title of a page, sliding in as the page gets older.
pub fn heading(canvas: &mut Surface, text: &str, age: f64) {
    let slide = round((1.0 - ease_out(age / 0.35)) * -20.0);
    Text::new(text)
        .ink(ui::YELLOW)
        .scale(2)
        .outline(ui::NIGHT)
        .shadow(ui::NIGHT)
        .center()
        .draw(canvas, W / 2, HEADING_Y + slide);
}

/// A list row: the label on the left and, maybe, a value on the right. The chosen one is yellow
/// and wraps its value in arrows.
pub fn row(canvas: &mut Surface, rect: Rect, chosen: bool, label: &str, value: Option<&str>) {
    ui::plate(canvas, rect, if chosen { ui::YELLOW } else { ui::SLATE });
    let ink = if chosen { ui::NIGHT } else { ui::TEXT };
    ui::text(canvas, label, rect.x + 5, rect.y + 3, ink);
    if let Some(value) = value {
        // Clear of the label, arrows included.
        let room = rect.w - ui::measure(label) - 32;
        let value = ui::ellipsize(value, room);
        let shown = if chosen {
            format!("← {value} →")
        } else {
            value
        };
        Text::new(&shown)
            .ink(if chosen { ui::NIGHT } else { ui::YELLOW })
            .right()
            .draw(canvas, rect.right() - 5, rect.y + 3);
    }
}

/// A button with a lit base line when it can be pressed.
pub fn button(canvas: &mut Surface, rect: Rect, label: &str, off: bool, chosen: bool) {
    let lit = chosen && !off;
    ui::plate(canvas, rect, if lit { ui::YELLOW } else { ui::SLATE });
    let ink = match (off, chosen) {
        (true, _) => ui::STONE,
        (false, true) => ui::NIGHT,
        (false, false) => ui::TEXT,
    };
    Text::new(label).ink(ink).center().draw(
        canvas,
        rect.center_x(),
        rect.y + (rect.h - 7).div_euclid(2) + 1,
    );
    if !off && !chosen {
        ui::hline(
            canvas,
            rect.x + 1,
            rect.bottom() - 2,
            rect.w - 2,
            ui::YELLOW,
        );
    }
}

pub fn hint(canvas: &mut Surface, text: &str) {
    let shown = ui::ellipsize(text, W - 6);
    ui::caption(canvas, &shown, W / 2, HINT_Y, ui::STONE_LIGHT, ui::SLATE);
}

/// Why a button is off, in the place of the hint.
pub fn reason(canvas: &mut Surface, text: &str) {
    let shown = ui::ellipsize(text, W - 20);
    let plate = ui::caption(canvas, &shown, W / 2 + 4, HINT_Y, ui::ORANGE, ui::SLATE);
    ui::icon_outlined(
        canvas,
        ui::Icon::Warn,
        plate.x - 7,
        HINT_Y + 1,
        ui::ORANGE,
        ui::NIGHT,
    );
}
