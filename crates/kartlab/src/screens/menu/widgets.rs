//! What the pages share: the hooks a page has and the pieces they draw with.

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out, rgb};

use super::hub::Hub;
use crate::app::Key;
pub use crate::panels::widgets::{
    HINT_Y, button, hint, horizontal, medal_ink, row, row_at, vertical, wrapped,
};

pub const W: i32 = kart_render::CANVAS_W;
/// Top of the capitals of a heading.
pub const HEADING_Y: i32 = 14;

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
