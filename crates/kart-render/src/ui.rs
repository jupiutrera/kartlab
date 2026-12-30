//! Pixel interface kit: the 16-bit look for everything that is not the world.
//!
//! The interface is drawn on the same 320x180 grid as the world, with the 64 colours of the
//! palette and nothing else, and the whole canvas is then magnified by the same integer factor.
//! A pixel of text is therefore a pixel of the world: no smoothing, no vector fonts, no
//! translucent panels, no rounded corners.
//!
//! Style rules:
//!
//! - Integer coordinates and integer scales (1 to 4 for text).
//! - Flat plates with a 1 px border in the darkest ink ([`NIGHT`]); text over art gets a 1 px
//!   outline in the same ink.
//! - One font ([`crate::font`]), upper case, Spanish decimal comma.
//! - Red only means error, and colour is never the only signal: states carry a shape or a word.
//! - Veils darken with a dither pattern, never with a blend.

use crate::font::{self, CAP_TOP};
use crate::palette::{Ink, ink};
use crate::rect::Rect;
use crate::surface::Surface;

pub use crate::font::{LINE, ellipsize, ellipsize_start, measure, measure_at, wrap, wrap_clip};
pub use crate::palette::rgb;

// -- roles: palette inks by use ------------------------------------------------------------

/// Borders, outlines, holes: the darkest ink.
pub const NIGHT: Ink = ink::BLACK;
/// Plates.
pub const SLATE: Ink = ink::ASPHALT;
/// A raised plate, a pressed key.
pub const SLATE_LIGHT: Ink = ink::ASPHALT_LIGHT;
/// Muted text, guides, zero values.
pub const STONE: Ink = ink::STONE;
/// Secondary text.
pub const STONE_LIGHT: Ink = ink::STONE_LIGHT;
/// Main text.
pub const TEXT: Ink = ink::MIST;
/// The brightest highlight.
pub const WHITE: Ink = ink::WHITE;
/// Title bars, screens.
pub const NAVY: Ink = ink::NAVY;
pub const NAVY_LIGHT: Ink = ink::DUSK;
/// What to look at now, the best value.
pub const YELLOW: Ink = ink::YELLOW;
/// The main kart, warnings.
pub const ORANGE: Ink = ink::ORANGE;
/// Correct, ahead.
pub const GREEN: Ink = 31;
/// Errors only.
pub const RED: Ink = ink::KERB_RED;
pub const BLUE: Ink = 47;
pub const CYAN: Ink = 48;
pub const LIME: Ink = ink::LEAF_LIGHT;
pub const PURPLE: Ink = ink::PURPLE;

// -- numbers in Spanish --------------------------------------------------------------------

/// Decimal comma: `1.5` -> `1,5`.
pub fn comma(text: &str) -> String {
    text.replace('.', ",")
}

/// `fmt_decimal(0.5, 2)` -> `0,50`. A negative zero is shown without sign.
pub fn fmt_decimal(value: f64, digits: usize) -> String {
    let shown = format!("{value:.digits$}");
    let zero = shown.bytes().all(|c| matches!(c, b'-' | b'0' | b'.'));
    comma(if zero {
        shown.trim_start_matches('-')
    } else {
        &shown
    })
}

/// Minutes and seconds, these with `digits` decimals. Seconds that round up to 60 are a minute.
fn fmt_time(seconds: f64, digits: usize) -> String {
    let mut minutes = (seconds / 60.0).floor() as i64;
    let width = if digits == 0 { 2 } else { digits + 3 };
    let mut rest = format!("{:0width$.digits$}", seconds.rem_euclid(60.0));
    if rest.starts_with("60") {
        minutes += 1;
        rest.replace_range(..1, "0");
    }
    comma(&format!("{minutes}:{rest}"))
}

/// A lap time as `1:23,45`; `-:--,--` when there is none.
pub fn fmt_clock(seconds: Option<f64>) -> String {
    seconds.map_or_else(|| "-:--,--".to_owned(), |seconds| fmt_time(seconds, 2))
}

/// Minutes and whole seconds, for long times: `3:07`.
pub fn fmt_minutes(seconds: f64) -> String {
    fmt_time(seconds, 0)
}

/// `count` with its noun in the right number: `1 vuelta`, `3 vueltas`.
pub fn plural(count: u64, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

/// Thousands separated by dots: `1503232` -> `1.503.232`.
pub fn fmt_count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (k, digit) in digits.chars().enumerate() {
        if k > 0 && (digits.len() - k).is_multiple_of(3) {
            out.push('.');
        }
        out.push(digit);
    }
    out
}

/// Cubic ease out of a 0..1 progress (cut to that range).
pub fn ease_out(t: f64) -> f64 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

// -- text ----------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}

/// A line of text and how to draw it.
///
/// ```
/// # use kart_render::{surface::Surface, ui::{Text, NIGHT, WHITE}};
/// # let mut canvas = Surface::new(320, 180);
/// Text::new("¡META!").ink(WHITE).scale(2).outline(NIGHT).center().draw(&mut canvas, 160, 40);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Text<'a> {
    value: &'a str,
    ink: Ink,
    scale: i32,
    outline: Option<Ink>,
    shadow: Option<Ink>,
    align: Align,
    tabular: bool,
}

impl<'a> Text<'a> {
    pub fn new(value: &'a str) -> Self {
        Self {
            value,
            ink: TEXT,
            scale: 1,
            outline: None,
            shadow: None,
            align: Align::Left,
            tabular: false,
        }
    }

    pub fn ink(self, ink: Ink) -> Self {
        Self { ink, ..self }
    }

    pub fn scale(self, scale: i32) -> Self {
        Self { scale, ..self }
    }

    /// A border around the letters, always 1 px thick whatever the scale.
    pub fn outline(self, ink: Ink) -> Self {
        Self {
            outline: Some(ink),
            ..self
        }
    }

    /// The letters again 1 px to the right and below, under everything else.
    pub fn shadow(self, ink: Ink) -> Self {
        Self {
            shadow: Some(ink),
            ..self
        }
    }

    pub fn align(self, align: Align) -> Self {
        Self { align, ..self }
    }

    pub fn center(self) -> Self {
        self.align(Align::Center)
    }

    pub fn right(self) -> Self {
        self.align(Align::Right)
    }

    /// Every digit as wide as the others: for numbers that change.
    pub fn tabular(self) -> Self {
        Self {
            tabular: true,
            ..self
        }
    }

    /// Width without the outline.
    pub fn width(&self) -> i32 {
        font::measure_at(self.value, self.scale, self.tabular)
    }

    /// Draw with the top of the capitals at `y`; `x` is the left, centre or right edge
    /// according to the alignment. Returns the width of the text.
    pub fn draw(&self, target: &mut Surface, x: i32, y: i32) -> i32 {
        let width = self.width();
        let left = match self.align {
            Align::Left => x,
            Align::Center => x - width / 2,
            Align::Right => x - width,
        };
        let top = y - CAP_TOP * self.scale;
        if let Some(ink) = self.shadow {
            self.paint(target, left + 1, top + 1, rgb(ink), 0);
        }
        if let Some(ink) = self.outline {
            self.paint(target, left, top, rgb(ink), 1);
        }
        self.paint(target, left, top, rgb(self.ink), 0);
        width
    }

    /// Every lit cell as a block, `grow` pixels bigger on each side.
    fn paint(&self, target: &mut Surface, left: i32, top: i32, colour: u32, grow: i32) {
        let side = self.scale + 2 * grow;
        for (at, glyph) in font::layout(self.value, self.tabular) {
            for (row, bits) in glyph.rows.iter().enumerate() {
                for column in (0..glyph.width).filter(|column| bits >> column & 1 == 1) {
                    let x = left + (at + column) * self.scale - grow;
                    let y = top + row as i32 * self.scale - grow;
                    target.fill_rect(Rect::new(x, y, side, side), colour);
                }
            }
        }
    }
}

/// Plain text at scale 1, from its left edge. Returns its width.
pub fn text(target: &mut Surface, value: &str, x: i32, y: i32, ink: Ink) -> i32 {
    Text::new(value).ink(ink).draw(target, x, y)
}

/// Pitch of consecutive lines of text at `scale`.
pub fn line_height(scale: i32) -> i32 {
    LINE * scale.max(1)
}

/// Wrapped text at scale 1; returns the y after the last line.
pub fn paragraph(target: &mut Surface, value: &str, x: i32, y: i32, width: i32, ink: Ink) -> i32 {
    let mut y = y;
    for line in wrap(value, width, 1) {
        text(target, &line, x, y, ink);
        y += LINE;
    }
    y
}

// -- shapes --------------------------------------------------------------------------------

pub fn hline(target: &mut Surface, x: i32, y: i32, length: i32, ink: Ink) {
    target.fill_rect(Rect::new(x, y, length, 1), rgb(ink));
}

pub fn vline(target: &mut Surface, x: i32, y: i32, length: i32, ink: Ink) {
    target.fill_rect(Rect::new(x, y, 1, length), rgb(ink));
}

/// A 1 px frame.
pub fn frame(target: &mut Surface, rect: Rect, ink: Ink) {
    hline(target, rect.x, rect.y, rect.w, ink);
    hline(target, rect.x, rect.bottom() - 1, rect.w, ink);
    vline(target, rect.x, rect.y, rect.h, ink);
    vline(target, rect.right() - 1, rect.y, rect.h, ink);
}

/// A flat plate with a 1 px border in [`NIGHT`]. Returns the inside, for placing content.
pub fn plate(target: &mut Surface, rect: Rect, fill: Ink) -> Rect {
    plate_edged(target, rect, fill, NIGHT)
}

pub fn plate_edged(target: &mut Surface, rect: Rect, fill: Ink, edge: Ink) -> Rect {
    target.fill_rect(rect, rgb(edge));
    let inside = rect.inflated(-2, -2);
    target.fill_rect(inside, rgb(fill));
    inside
}

/// A neutral label: text on a small plate (never red). `x`, `y` is its top left.
pub fn tag(target: &mut Surface, label: &str, x: i32, y: i32, ink: Ink, fill: Ink) -> Rect {
    let rect = Rect::new(x, y, measure(label) + 6, CAP_TOP + 9);
    plate(target, rect, fill);
    text(target, label, x + 3, y + 2, ink);
    rect
}

/// A line of text on its own plate, centred on `cx`, capitals at `y`: it reads over any
/// background, a dither veil included.
pub fn caption(target: &mut Surface, label: &str, cx: i32, y: i32, ink: Ink, fill: Ink) -> Rect {
    let width = measure(label) + 8;
    let rect = Rect::new(cx - width / 2, y - 3, width, 12);
    plate(target, rect, fill);
    Text::new(label).ink(ink).center().draw(target, cx, y);
    rect
}

/// A key as printed in a hint: a raised plate with its name. Top left at `x`, `y`.
pub fn keycap(target: &mut Surface, label: &str, x: i32, y: i32, ink: Ink) -> Rect {
    let rect = Rect::new(x, y, measure(label) + 5, 11);
    plate(target, rect, SLATE_LIGHT);
    hline(target, rect.x + 1, rect.bottom() - 2, rect.w - 2, NIGHT);
    text(target, label, x + 3, y + 2, ink);
    rect
}

/// A horizontal meter in a plate, `value` from 0 to 1.
pub fn bar(target: &mut Surface, rect: Rect, value: f64, ink: Ink) {
    let inside = plate(target, rect, SLATE);
    if inside.is_empty() {
        return;
    }
    let reach = (value.clamp(0.0, 1.0) * f64::from(inside.w)).round_ties_even() as i32;
    target.fill_rect(Rect::new(inside.x, inside.y, reach, inside.h), rgb(ink));
}

/// A meter that grows from the middle: right for positive, left for negative, `value` from -1
/// to 1. A tick marks the middle.
pub fn bar_centered(target: &mut Surface, rect: Rect, value: f64, ink: Ink) {
    let inside = plate(target, rect, SLATE);
    if inside.is_empty() {
        return;
    }
    let half = inside.w / 2;
    let reach = (value.abs().min(1.0) * f64::from(half)).round_ties_even() as i32;
    let middle = inside.x + half;
    let x = if value > 0.0 { middle } else { middle - reach };
    target.fill_rect(Rect::new(x, inside.y, reach, inside.h), rgb(ink));
    vline(
        target,
        middle,
        inside.y,
        inside.h,
        if reach == 0 { STONE_LIGHT } else { NIGHT },
    );
}

/// The 5x5 symbols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Check,
    Cross,
    Right,
    Left,
    Up,
    Down,
    Play,
    Pause,
    Dot,
    Ring,
    Warn,
}

impl Icon {
    fn grid(self) -> [&'static str; 5] {
        match self {
            Self::Check => ["....#", "...##", "#.##.", ".##..", "..#.."],
            Self::Cross => ["#...#", ".#.#.", "..#..", ".#.#.", "#...#"],
            Self::Right | Self::Play => ["#....", "##...", "###..", "##...", "#...."],
            Self::Left => ["....#", "...##", "..###", "...##", "....#"],
            Self::Up => ["..#..", ".###.", "#####", ".....", "....."],
            Self::Down => [".....", ".....", "#####", ".###.", "..#.."],
            Self::Pause => ["##.##"; 5],
            Self::Dot => [".###.", "#####", "#####", "#####", ".###."],
            Self::Ring => [".###.", "#...#", "#...#", "#...#", ".###."],
            Self::Warn => ["..#..", "..#..", "..#..", ".....", "..#.."],
        }
    }
}

/// A 5x5 symbol with its top left at `x`, `y`.
pub fn icon(target: &mut Surface, symbol: Icon, x: i32, y: i32, ink: Ink) {
    stamp(target, &symbol.grid(), x, y, rgb(ink), 0);
}

/// An [`icon`] with a 1 px border around it.
pub fn icon_outlined(target: &mut Surface, symbol: Icon, x: i32, y: i32, ink: Ink, outline: Ink) {
    stamp(target, &symbol.grid(), x, y, rgb(outline), 1);
    icon(target, symbol, x, y, ink);
}

/// Paint the `#` cells of a grid, `grow` pixels bigger on each side.
pub fn stamp(target: &mut Surface, grid: &[&str], x: i32, y: i32, colour: u32, grow: i32) {
    let side = 1 + 2 * grow;
    for (row, line) in grid.iter().enumerate() {
        for (column, _) in line.bytes().enumerate().filter(|&(_, cell)| cell == b'#') {
            let at = Rect::new(x + column as i32 - grow, y + row as i32 - grow, side, side);
            target.fill_rect(at, colour);
        }
    }
}

/// Ordered-dither thresholds (4x4 Bayer).
pub const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// Darken an area with a dither pattern: `level` 1 to 3 covers a quarter, a half or three
/// quarters of the pixels, 4 all of them. The 16-bit way of making a veil with a closed palette.
pub fn dither(target: &mut Surface, rect: Rect, level: i32, ink: Ink) {
    let area = rect.clip(&target.rect()).clip(&target.clip());
    let (colour, limit, width) = (rgb(ink), level.clamp(0, 4) * 4, target.width());
    for y in area.y..area.bottom() {
        let thresholds = BAYER[y as usize % 4];
        for x in area.x..area.right() {
            if i32::from(thresholds[x as usize % 4]) < limit {
                target.pixels[(y * width + x) as usize] = colour;
            }
        }
    }
}

/// A counter whose digits turn like an odometer: fixed 6 px cells, and only the digit that
/// changes moves (80 ms, ease out). The number never reads broken.
#[derive(Clone, Debug)]
pub struct Rolling {
    shown: String,
    previous: String,
    since: f64,
}

impl Default for Rolling {
    fn default() -> Self {
        Self {
            shown: String::new(),
            previous: String::new(),
            since: -1.0,
        }
    }
}

impl Rolling {
    const SECONDS: f64 = 0.08;

    /// Draw `value` with its left edge at `x`; returns the x after the last cell.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        target: &mut Surface,
        value: u64,
        x: i32,
        y: i32,
        ink: Ink,
        scale: i32,
        now: f64,
    ) -> i32 {
        let current = value.to_string();
        if self.shown.is_empty() {
            self.shown.clone_from(&current);
            self.previous.clone_from(&current);
        } else if current != self.shown {
            self.previous = std::mem::replace(&mut self.shown, current.clone());
            self.since = now;
        }
        let length = current.len().max(self.previous.len());
        let (new, old) = (
            format!("{current:>length$}"),
            format!("{:>length$}", self.previous),
        );
        let (cell, height) = (6 * scale, 7 * scale);
        let progress = ((now - self.since) / Self::SECONDS).clamp(0.0, 1.0);
        let offset = (ease_out(progress) * f64::from(height + 2)).round_ties_even() as i32;
        let skip = if progress >= 1.0 {
            length - current.len()
        } else {
            0
        };
        let digit = |target: &mut Surface, letter: u8, x: i32, y: i32| {
            if letter != b' ' {
                let letter = char::from(letter).to_string();
                Text::new(&letter)
                    .ink(ink)
                    .scale(scale)
                    .outline(NIGHT)
                    .tabular()
                    .draw(target, x, y);
            }
        };
        let mut cx = x;
        for (&new, &old) in new.as_bytes().iter().zip(old.as_bytes()).skip(skip) {
            if progress < 1.0 && old != new {
                let clip = target.clip();
                target.set_clip(Rect::new(cx - 1, y - 1, cell, height + 2).clip(&clip));
                digit(target, old, cx, y - offset);
                digit(target, new, cx, y + height + 2 - offset);
                target.set_clip(clip);
            } else {
                digit(target, new, cx, y);
            }
            cx += cell;
        }
        cx
    }
}
