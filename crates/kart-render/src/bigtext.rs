//! Big pixel-art lettering: the place, the 3-2-1 countdown, the banners.
//!
//! It is the interface font drawn with a bigger cell: every lit pixel of the 5x7 glyph becomes a
//! `cell` x `cell` block, so the big digits are the same letters as the small ones. The letters
//! have a dark outline and a drop shadow one cell wide, and the fill is shaded in three bands of
//! ink (light on top, saturated in the middle, deep at the bottom), like the lettering of 16-bit
//! games. A single digit, the place, is bold (strokes two cells thick); words are not, because an
//! outline around bold strokes closes the inner gaps of the A, the Y and the exclamation marks.

use crate::font::{self, CAP_TOP, GLYPH_H};
use crate::palette::{Ink, ink, rgb};
use crate::rect::Rect;
use crate::surface::Surface;
use crate::ui::NIGHT;
use crate::{CANVAS_H, CANVAS_W};

/// Three bands of ink, top to bottom.
pub type Look = [Ink; 3];

pub const GOLD: Look = [28, ink::YELLOW, ink::AMBER];
pub const SILVER: Look = [ink::WHITE, ink::MIST, ink::STONE_LIGHT];
pub const BRONZE: Look = [23, 22, 21];
pub const COOL: Look = [48, 47, 46];
pub const EMBER: Look = [62, 22, ink::ORANGE];
pub const AMBER: Look = [23, ink::AMBER, ink::ORANGE];
pub const GREEN: Look = [ink::LEAF_LIGHT, 31, 30];
pub const PAPER: Look = SILVER;

const POP_SECONDS: f64 = 0.3;
/// Extra cells added to the cell size, one step after another.
const POP_STEPS: [i32; 4] = [3, 2, 1, 0];
/// Seconds a banner stays.
pub const BANNER_SECONDS: f64 = 2.5;

/// Look of a finishing place: gold, silver, bronze, then cool blues.
pub fn place_look(place: usize) -> Look {
    match place {
        1 => GOLD,
        2 => SILVER,
        3 => BRONZE,
        _ => COOL,
    }
}

/// Extra cells of a "pop" that is `age` seconds old: a jump up, then back in steps.
pub fn pop_extra(age: f64) -> i32 {
    if !(0.0..POP_SECONDS).contains(&age) {
        return 0;
    }
    let step = (age / (POP_SECONDS / POP_STEPS.len() as f64)) as usize;
    POP_STEPS[step.min(POP_STEPS.len() - 1)]
}

/// The text as a grid of cells, without the empty accent rows.
struct Grid {
    w: i32,
    h: i32,
    lit: Vec<bool>,
}

impl Grid {
    fn new(text: &str, bold: bool) -> Self {
        let w = font::measure(text);
        let mut lit = vec![false; (w * GLYPH_H) as usize];
        for (at, glyph) in font::layout(text, false) {
            for (row, bits) in glyph.rows.iter().enumerate() {
                for column in (0..glyph.width).filter(|column| bits >> column & 1 == 1) {
                    let cell = row * w as usize + (at + column) as usize;
                    lit[cell] = true;
                    if bold && at + column + 1 < w {
                        lit[cell + 1] = true;
                    }
                }
            }
        }
        let first = lit
            .iter()
            .position(|&cell| cell)
            .map_or(CAP_TOP, |cell| cell as i32 / w);
        lit.drain(..(first * w) as usize);
        Self {
            w,
            h: GLYPH_H - first,
            lit,
        }
    }

    fn at(&self, x: i32, y: i32) -> bool {
        (0..self.w).contains(&x) && (0..self.h).contains(&y) && self.lit[(y * self.w + x) as usize]
    }

    /// Whether the cell or any of the eight around it is lit.
    fn near(&self, x: i32, y: i32) -> bool {
        (y - 1..=y + 1).any(|y| (x - 1..=x + 1).any(|x| self.at(x, y)))
    }
}

/// Pixel size of a text drawn with `cell`, outline and shadow included.
pub fn size(text: &str, cell: i32, bold: bool) -> (i32, i32) {
    let grid = Grid::new(text, bold);
    ((grid.w + 3) * cell, (grid.h + 3) * cell)
}

/// Draw `text` with its top left corner (that of the outline) at `x`, `y`.
pub fn draw_at(
    canvas: &mut Surface,
    text: &str,
    cell: i32,
    look: Look,
    bold: bool,
    x: i32,
    y: i32,
) -> Rect {
    let cell = cell.max(1);
    let grid = Grid::new(text, bold);
    let rows: Vec<i32> = (0..grid.h)
        .filter(|&y| (0..grid.w).any(|x| grid.at(x, y)))
        .collect();
    let (top, height) = (
        rows.first().copied().unwrap_or(0),
        (rows.len() as i32).max(1),
    );
    // Cells of the padded grid, whose cell (0, 0) is the corner of the outline.
    for row in 0..grid.h + 3 {
        for column in 0..grid.w + 3 {
            let (gx, gy) = (column - 1, row - 1);
            let inside = column < grid.w + 2 && row < grid.h + 2;
            let ink = if grid.at(gx, gy) {
                let band = (0..2)
                    .find(|band| gy < top + (band + 1) * height / 3)
                    .unwrap_or(2);
                look[band as usize]
            } else if (inside && grid.near(gx, gy))
                || (inside && column > 0 && row > 0 && grid.near(gx - 1, gy - 1))
            {
                NIGHT
            } else {
                continue;
            };
            canvas.fill_rect(
                Rect::new(x + column * cell, y + row * cell, cell, cell),
                rgb(ink),
            );
        }
    }
    Rect::new(x, y, (grid.w + 3) * cell, (grid.h + 3) * cell)
}

/// Draw `text` centred on a point. Returns the rectangle it takes.
pub fn draw_centered(
    canvas: &mut Surface,
    text: &str,
    cell: i32,
    look: Look,
    bold: bool,
    center: (i32, i32),
) -> Rect {
    let (w, h) = size(text, cell.max(1), bold);
    let rect = Rect::centered(center, w, h);
    draw_at(canvas, text, cell, look, bold, rect.x, rect.y)
}

/// Largest cell up to `cell` that keeps `text` within `share` of the canvas width.
pub fn fit_cell(text: &str, cell: i32, share: f64, bold: bool) -> i32 {
    let columns = size(text, 1, bold).0;
    cell.min((f64::from(CANVAS_W) * share / f64::from(columns)) as i32)
        .max(1)
}

fn is_clear(rect: Rect, avoid: &[Rect]) -> bool {
    avoid.iter().all(|panel| !rect.overlaps(panel))
}

/// The point nearest to `center` where a rectangle of this size touches none of `avoid` and stays
/// on the canvas, searched on a 2 px lattice.
fn free_center(size: (i32, i32), center: (i32, i32), avoid: &[Rect]) -> Option<(i32, i32)> {
    const MARGIN: i32 = 2;
    let mut best: Option<(i32, (i32, i32))> = None;
    for x in (MARGIN + size.0 / 2..=CANVAS_W - MARGIN - size.0 / 2).step_by(2) {
        for y in (MARGIN + size.1 / 2..=CANVAS_H - MARGIN - size.1 / 2).step_by(2) {
            let distance = (x - center.0).pow(2) + (y - center.1).pow(2);
            let nearer = best.is_none_or(|(least, _)| distance < least);
            if nearer && is_clear(Rect::centered((x, y), size.0, size.1), avoid) {
                best = Some((distance, (x, y)));
            }
        }
    }
    best.filter(|_| size.0 <= CANVAS_W - 2 * MARGIN && size.1 <= CANVAS_H - 2 * MARGIN)
        .map(|(_, spot)| spot)
}

/// Where and how big a sign is drawn so that it covers no panel: its cell and its centre.
///
/// The settled size (without the pop) looks for the free spot nearest to `center`, shrinking the
/// cell until one exists; the centre then stays put while the pop grows the cell, as far as it
/// still fits there. With nothing free at the smallest cell, the default spot is used.
pub fn place_sign(
    text: &str,
    cell: i32,
    pop: i32,
    share: f64,
    center: (i32, i32),
    avoid: &[Rect],
) -> (i32, (i32, i32)) {
    let clear_at = |cell: i32, spot: (i32, i32)| {
        let (w, h) = size(text, cell, false);
        is_clear(Rect::centered(spot, w, h), avoid)
    };
    let settled = (2..=fit_cell(text, cell, share, false))
        .rev()
        .find_map(|cell| {
            let spot = if clear_at(cell, center) {
                Some(center)
            } else {
                free_center(size(text, cell, false), center, avoid)
            };
            spot.map(|spot| (cell, spot))
        });
    let Some((cell_settled, spot)) = settled else {
        return (1, center);
    };
    let grown = (cell_settled + 1..=fit_cell(text, cell + pop, share, false))
        .rev()
        .find(|&cell| clear_at(cell, spot));
    (grown.unwrap_or(cell_settled), spot)
}

/// 3, 2, 1 in big digits at the centre, then "¡YA!" for a moment. It keeps clear of the
/// rectangles in `avoid` (the panels) and returns where it was drawn.
pub fn countdown(
    canvas: &mut Surface,
    frame: i64,
    start_frames: i64,
    fps: i64,
    avoid: &[Rect],
) -> Option<Rect> {
    countdown_at(canvas, frame, start_frames, fps, 68, avoid)
}

/// A [`countdown`] centred on row `y`.
pub fn countdown_at(
    canvas: &mut Surface,
    frame: i64,
    start_frames: i64,
    fps: i64,
    y: i32,
    avoid: &[Rect],
) -> Option<Rect> {
    if frame >= start_frames + (0.9 * fps as f64).round_ties_even() as i64 {
        return None;
    }
    let (text, look, age) = if frame < start_frames {
        let left = (start_frames - frame) as f64 / fps as f64;
        let number = left.ceil();
        let look = [AMBER, EMBER, GOLD][(number as usize).min(3) - 1];
        // Seconds since the digit appeared.
        (format!("{number:.0}"), look, 1.0 - (left - (number - 1.0)))
    } else {
        (
            "¡YA!".to_owned(),
            GREEN,
            (frame - start_frames) as f64 / fps as f64,
        )
    };
    let (cell, center) = place_sign(&text, 6, pop_extra(age), 0.7, (CANVAS_W / 2, y), avoid);
    Some(draw_centered(canvas, &text, cell, look, false, center))
}

/// A word across the upper half ("ÚLTIMA VUELTA", "¡META!"): pops in, holds, leaves after `life`
/// seconds. It keeps clear of the rectangles in `avoid` and returns where it was drawn.
pub fn banner(
    canvas: &mut Surface,
    text: &str,
    age: f64,
    life: f64,
    look: Look,
    avoid: &[Rect],
) -> Option<Rect> {
    banner_at(canvas, text, age, life, look, 56, avoid)
}

/// A [`banner`] centred on row `y`.
pub fn banner_at(
    canvas: &mut Surface,
    text: &str,
    age: f64,
    life: f64,
    look: Look,
    y: i32,
    avoid: &[Rect],
) -> Option<Rect> {
    if !(0.0..life).contains(&age) {
        return None;
    }
    let (cell, center) = place_sign(text, 4, pop_extra(age), 0.85, (CANVAS_W / 2, y), avoid);
    let leaving = ((age - (life - 0.4)) / 0.4).max(0.0);
    let slide = (leaving * f64::from(CANVAS_W) / 2.0).round_ties_even() as i32;
    Some(draw_centered(
        canvas,
        text,
        cell,
        look,
        false,
        (center.0 + slide, center.1),
    ))
}
