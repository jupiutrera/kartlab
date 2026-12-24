//! The goals of a circuit, in a row: a yellow dot for each one that is done and a ring for each
//! one that is not, with its name.

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, rgb};

use crate::play::goals::Goal;

const ICON: i32 = 8;
const GAP: i32 = 8;
/// Side of the squares of a card, and from one to the next.
const PIP: (i32, i32) = (3, 5);

pub fn width(goals: &[Goal]) -> i32 {
    let names = goals.iter().map(|(name, _)| ICON + ui::measure(name));
    names.sum::<i32>() + GAP * (goals.len() as i32 - 1).max(0)
}

pub fn row(canvas: &mut Surface, goals: &[Goal], mut x: i32, y: i32) {
    for &(name, done) in goals {
        let (icon, ink) = if done {
            (Icon::Dot, ui::YELLOW)
        } else {
            (Icon::Ring, ui::STONE_LIGHT)
        };
        ui::icon(canvas, icon, x, y + 1, ink);
        x = x + ICON + ui::text(canvas, name, x + ICON, y, ink) + GAP;
    }
}

/// Only how many there are and how many are done, where there is no room for the names. They end
/// at `right`.
pub fn pips(canvas: &mut Surface, goals: &[Goal], right: i32, y: i32) {
    let (side, step) = PIP;
    let left = right - step * goals.len() as i32 + step - side;
    for (&(_, done), k) in goals.iter().zip(0..) {
        let ink = if done { ui::YELLOW } else { ui::STONE };
        canvas.fill_rect(Rect::new(left + step * k, y, side, side), rgb(ink));
    }
}
