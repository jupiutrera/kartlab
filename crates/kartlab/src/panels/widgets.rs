//! Rows, buttons and the keys that move among them, the same in the menus and over a game.

use kart_render::CANVAS_W;
use kart_render::palette::Ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text};

use crate::app::Key;
use crate::play::rival::Medal;

/// Top of the capitals of the line of key hints.
pub const HINT_Y: i32 = 171;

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

pub fn row_at(rects: &[Rect], pos: (i32, i32)) -> Option<usize> {
    rects.iter().position(|rect| rect.contains(pos))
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

/// The colour of a medal.
pub fn medal_ink(medal: Medal) -> Ink {
    match medal {
        Medal::Gold => ui::YELLOW,
        Medal::Silver => ui::WHITE,
        Medal::Bronze => ui::ORANGE,
    }
}

pub fn hint(canvas: &mut Surface, text: &str) {
    let shown = ui::ellipsize(text, CANVAS_W - 6);
    ui::caption(
        canvas,
        &shown,
        CANVAS_W / 2,
        HINT_Y,
        ui::STONE_LIGHT,
        ui::SLATE,
    );
}
