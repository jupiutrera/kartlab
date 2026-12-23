//! The title: a pixel wordmark over a dimmed 3D scene, and the list of modes.
//!
//! The wordmark is the interface font at scale 4, with a 1 px outline, an extrusion down and
//! right, and a fill in four bands of ink. A chequered strip scrolls under it and a highlight
//! sweeps across it from time to time.

use kart_render::font::{self, CAP_TOP, GLYPH_H};
use kart_render::palette::ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out, rgb};

const TITLE_TEXT: &str = "KART LAB";
const SUBTITLE: &str = "Un kart que aprende a conducir";
const WORDMARK_SCALE: i32 = 4;
/// Seconds between highlight sweeps, and how long one takes.
const SHINE_PERIOD: f64 = 5.0;
const SHINE_SECONDS: f64 = 0.9;
const BLINK_PERIOD: f64 = 1.2;
/// A menu chip: two rows for the accents and seven for the capitals inside its border.
const CHIP_H: i32 = 11;
/// From the top of the letters down.
const FILL_BANDS: [(f64, u8); 4] = [
    (0.00, ink::WHITE),
    (0.12, ink::YELLOW),
    (0.45, ink::AMBER),
    (0.75, ink::ORANGE),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MenuEntry {
    pub key: &'static str,
    pub name: &'static str,
    pub description: &'static str,
}

/// Darken the 3D scene so that the text reads: a dither, denser at the top and the bottom (where
/// the text is) than in the middle. `extra` (0 to 255) thickens it for screens with much to read.
pub fn veil(canvas: &mut Surface, extra: i32) {
    let (w, h) = canvas.size();
    let edge = if extra >= 100 { 3 } else { 2 };
    let mid = if extra >= 60 { 2 } else { 1 };
    for (from, to, level) in [(0, 40, edge), (40, h - 40, mid), (h - 40, h, edge)] {
        ui::dither(canvas, Rect::new(0, from, w, to - from), level, ui::NIGHT);
    }
}

/// Which pixels of a picture are lit.
#[derive(Clone)]
struct Mask {
    w: i32,
    h: i32,
    lit: Vec<bool>,
}

impl Mask {
    fn new(w: i32, h: i32) -> Self {
        Self {
            w,
            h,
            lit: vec![false; (w * h) as usize],
        }
    }

    fn at(&self, x: i32, y: i32) -> bool {
        (0..self.w).contains(&x) && (0..self.h).contains(&y) && self.lit[(y * self.w + x) as usize]
    }

    fn map(&self, lit: impl Fn(i32, i32) -> bool) -> Self {
        let (w, h) = (self.w, self.h);
        Self {
            w,
            h,
            lit: (0..w * h).map(|k| lit(k % w, k / w)).collect(),
        }
    }

    fn shifted(&self, step: i32) -> Self {
        self.map(|x, y| self.at(x - step, y - step))
    }

    /// With every pixel around a lit one.
    fn grown(&self) -> Self {
        self.map(|x, y| (y - 1..=y + 1).any(|y| (x - 1..=x + 1).any(|x| self.at(x, y))))
    }

    fn paint(&self, target: &mut Surface, x: i32, y: i32, colour: impl Fn(i32) -> u32) {
        for row in 0..self.h {
            for column in (0..self.w).filter(|&column| self.at(column, row)) {
                target.set(x + column, y + row, colour(row));
            }
        }
    }
}

/// The wordmark at one canvas pixel per pixel, on a transparent surface.
pub struct Wordmark {
    pub picture: Surface,
    /// The letters alone, where the highlight shows.
    letters: Mask,
}

impl Wordmark {
    pub fn new(text: &str, scale: i32) -> Self {
        let caps_w = font::measure(text) * scale;
        let caps_h = (GLYPH_H - CAP_TOP) * scale;
        let depth = (scale - 1).max(2);
        let margin = 1;
        let (w, h) = (caps_w + 2 * margin + depth, caps_h + 2 * margin + depth);
        let mut letters = Mask::new(w, h);
        for (at, glyph) in font::layout(text, false) {
            for (row, bits) in glyph.rows.iter().skip(CAP_TOP as usize).enumerate() {
                for column in (0..glyph.width).filter(|column| bits >> column & 1 == 1) {
                    for dy in 0..scale {
                        let y = margin + row as i32 * scale + dy;
                        let x = margin + (at + column) * scale;
                        let start = (y * w + x) as usize;
                        letters.lit[start..start + scale as usize].fill(true);
                    }
                }
            }
        }
        let mut picture = Surface::clear(w, h);
        // The extrusion: its outline first, then its sides, darker towards the back.
        for step in (1..=depth).rev() {
            let layer = letters.shifted(step).grown();
            layer.paint(&mut picture, 0, 0, |_| rgb(ui::NIGHT));
        }
        for step in (1..=depth).rev() {
            let side = rgb(if step == 1 { ink::RED } else { ink::RED_DARK });
            letters.shifted(step).paint(&mut picture, 0, 0, |_| side);
        }
        letters
            .grown()
            .paint(&mut picture, 0, 0, |_| rgb(ui::NIGHT));
        letters.paint(&mut picture, 0, 0, |row| {
            let fraction = (f64::from(row - margin) / f64::from(caps_h.max(1))).max(0.0);
            let band = FILL_BANDS.iter().rfind(|(start, _)| *start <= fraction);
            rgb(band.map_or(ink::WHITE, |&(_, ink)| ink))
        });
        Self { picture, letters }
    }

    /// The highlight: a diagonal white band over the letters, `phase` 0 to 1 across them.
    fn shine(&self, canvas: &mut Surface, x: i32, y: i32, phase: f64) {
        let (w, h) = self.picture.size();
        let from = (f64::from(-h) + phase * f64::from(w + 2 * h)).round_ties_even() as i32;
        let band = from..from + (h / 3).max(8);
        for row in 0..h {
            for column in band.start - row..band.end - row {
                if self.letters.at(column, row) {
                    canvas.set(x + column, y + row, rgb(ui::WHITE));
                }
            }
        }
    }
}

/// The chequered strip under the wordmark, scrolling slowly.
fn strip(canvas: &mut Surface, x: i32, y: i32, width: i32, now: f64) {
    let (cell, rows) = (4, 2);
    let shift = (now * f64::from(cell) * 1.5) as i64;
    let shift = (shift % i64::from(cell * 2)) as i32;
    let clip = canvas.clip();
    canvas.set_clip(Rect::new(x, y, width, cell * rows).clip(&clip));
    for row in 0..rows {
        for column in -2..width / cell + 3 {
            let ink = if (column + row) % 2 == 0 {
                ui::TEXT
            } else {
                ui::NAVY
            };
            let at = Rect::new(x + column * cell + shift, y + row * cell, cell, cell);
            canvas.fill_rect(at, rgb(ink));
        }
    }
    canvas.set_clip(clip);
}

/// State and drawing of the title screen (the 3D scene behind it is the caller's).
pub struct TitleScreen {
    entries: Vec<MenuEntry>,
    selected: usize,
    opened_at: f64,
    wordmark: Wordmark,
}

impl TitleScreen {
    /// `entries` must not be empty.
    pub fn new(entries: Vec<MenuEntry>) -> Self {
        Self {
            entries,
            selected: 0,
            opened_at: 0.0,
            wordmark: Wordmark::new(TITLE_TEXT, WORDMARK_SCALE),
        }
    }

    pub fn open(&mut self, now: f64) {
        self.opened_at = now;
    }

    /// Choose `delta` entries further down, round the ends.
    pub fn move_by(&mut self, delta: i32) {
        let count = self.entries.len() as i32;
        self.selected = (self.selected as i32 + delta).rem_euclid(count) as usize;
    }

    pub fn entry(&self) -> MenuEntry {
        self.entries[self.selected]
    }

    pub fn draw(
        &self,
        canvas: &mut Surface,
        now: f64,
        run_line: &str,
        versions_line: &str,
        hint: &str,
    ) {
        let age = now - self.opened_at;
        let width = canvas.width();
        let centre = width / 2;
        veil(canvas, 0);

        // The wordmark drops in, then bobs one pixel up and down.
        let mark = &self.wordmark.picture;
        let drop = ((1.0 - ease_out(age / 0.9)) * -40.0).round_ties_even() as i32;
        let bob = (now * 1.7).sin().round_ties_even() as i32;
        let (x, y) = ((width - mark.width()) / 2, 10 + drop + bob);
        canvas.blit(mark, x, y);
        let phase = now.rem_euclid(SHINE_PERIOD) / SHINE_SECONDS;
        if phase <= 1.0 {
            self.wordmark.shine(canvas, x, y, phase);
        }

        let strip_y = y + mark.height() + 3;
        strip(canvas, x, strip_y, mark.width(), now);
        if age > 0.5 {
            ui::caption(canvas, SUBTITLE, centre, strip_y + 12, ui::TEXT, ui::SLATE);
        }

        self.draw_menu(canvas, strip_y + 26, age);

        if age > 0.5 {
            let base = 140;
            let mut line = |text: &str, y: i32, ink: u8| {
                let text = font::ellipsize(text, 300);
                ui::caption(canvas, &text, centre, y, ink, ui::SLATE);
            };
            if !run_line.is_empty() {
                line(run_line, base, ui::STONE_LIGHT);
            }
            line(versions_line, base + 12, ui::YELLOW);
            // The invitation blinks in whole steps.
            if (now * 2.0 / BLINK_PERIOD) as i64 % 2 == 0 {
                ui::caption(canvas, "PULSA UNA TECLA", centre, 157, ui::YELLOW, ui::NAVY);
            }
            let hint = font::ellipsize(hint, 300);
            ui::caption(canvas, &hint, centre, 171, ui::STONE_LIGHT, ui::SLATE);
        }
    }

    /// The modes as a column of chips, the description of the chosen one underneath.
    fn draw_menu(&self, canvas: &mut Surface, top: i32, age: f64) {
        if age < 0.7 {
            return;
        }
        let width = canvas.width();
        let slide = ((1.0 - ease_out((age - 0.7) / 0.5)) * 8.0).round_ties_even() as i32;
        let names = self.entries.iter().map(|entry| ui::measure(entry.name));
        let chip_w = names.max().unwrap_or(0) + 16;
        for (i, entry) in self.entries.iter().enumerate() {
            let y = top + i as i32 * (CHIP_H + 1) + slide;
            let chip = Rect::new((width - chip_w) / 2, y, chip_w, CHIP_H);
            let chosen = i == self.selected;
            ui::plate(canvas, chip, if chosen { ui::YELLOW } else { ui::SLATE });
            Text::new(entry.name)
                .ink(if chosen { ui::NIGHT } else { ui::TEXT })
                .center()
                .draw(canvas, chip.center_x(), chip.y + 3);
        }
        let below = top + self.entries.len() as i32 * (CHIP_H + 1) + 2 + slide;
        let lines = ui::wrap(self.entry().description, 300, 1);
        for (line, row) in lines.iter().take(2).zip(0..) {
            Text::new(line).outline(ui::NIGHT).center().draw(
                canvas,
                width / 2,
                below + row * ui::LINE + 1,
            );
        }
    }
}
