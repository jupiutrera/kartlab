//! The wordmark and the list of entries, in blocks, in two columns.

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out};

use super::entries::{ENTRIES, Entry};
use super::hub::{Hub, Nav};
use super::widgets::{HINT_Y, Page, W, hint, round, row_at, vertical, wrapped};
use crate::app::Key;
use crate::panels::title::Wordmark;

const COLUMN_W: i32 = 152;
const COLUMN_GAP: i32 = 8;
/// A row: a plate with room for the accents and the capitals.
const ROW_H: i32 = 11;
/// Over each block.
const BLOCK_GAP: i32 = 3;
const MARK_Y: i32 = 13;
/// Esc leaves if it is pressed again within this time (s).
const ESC_SECONDS: f64 = 2.0;

pub struct List {
    mark: Wordmark,
    pub selected: usize,
    /// One per entry.
    rects: Vec<Rect>,
    description_y: i32,
    opened_at: f64,
    /// A second Esc before this time leaves.
    esc_until: f64,
}

/// The entries of each block: consecutive ones of the same group.
fn blocks() -> Vec<Vec<usize>> {
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for (index, entry) in ENTRIES.iter().enumerate() {
        match blocks.last_mut() {
            Some(block) if ENTRIES[block[0]].group == entry.group => block.push(index),
            _ => blocks.push(vec![index]),
        }
    }
    blocks
}

impl List {
    pub fn new(_hub: &mut Hub) -> Self {
        let mark = Wordmark::new("KART LAB", 4);
        let blocks = blocks();
        let height = |block: &Vec<usize>| BLOCK_GAP + block.len() as i32 * (ROW_H + 1);
        // Two columns, split where their heights are closest.
        let total: i32 = blocks.iter().map(height).sum();
        let split = (1..blocks.len())
            .min_by_key(|&k| (total - 2 * blocks[..k].iter().map(height).sum::<i32>()).abs())
            .unwrap_or(blocks.len());
        let top = MARK_Y + mark.picture.height() + 3;
        let left = (W - 2 * COLUMN_W - COLUMN_GAP) / 2;
        let mut rects = vec![Rect::new(0, 0, 0, 0); ENTRIES.len()];
        let mut bottom = top;
        for (column, x) in [&blocks[..split], &blocks[split..]]
            .into_iter()
            .zip([left, left + COLUMN_W + COLUMN_GAP])
        {
            let mut y = top;
            for block in column {
                y += BLOCK_GAP;
                for &index in block {
                    rects[index] = Rect::new(x, y, COLUMN_W, ROW_H);
                    y += ROW_H + 1;
                }
            }
            bottom = bottom.max(y);
        }
        Self {
            mark,
            selected: 0,
            rects,
            description_y: bottom + 3,
            opened_at: 0.0,
            esc_until: -1.0,
        }
    }

    /// It opens on the first entry that can be opened: the AI ones are off without a run.
    pub fn select_first_open(&mut self, hub: &mut Hub) {
        self.selected = ENTRIES
            .iter()
            .position(|entry| hub.disabled_reason(entry).is_none())
            .unwrap_or(0);
    }

    fn draw_description(&self, canvas: &mut Surface, hub: &mut Hub, entry: &Entry) {
        let reason = hub.disabled_reason(entry);
        let mut lines = ui::wrap(reason.unwrap_or(entry.description), 290, 1);
        lines.truncate(2);
        let width = lines
            .iter()
            .map(|line| ui::measure(line))
            .max()
            .unwrap_or(0)
            + 12;
        let height = lines.len() as i32 * ui::LINE + 3;
        let rect = Rect::new((W - width) / 2, self.description_y, width, height);
        ui::plate(canvas, rect, ui::NAVY);
        for (line, row) in lines.iter().zip(0..) {
            Text::new(line)
                .ink(if reason.is_some() {
                    ui::ORANGE
                } else {
                    ui::TEXT
                })
                .center()
                .draw(canvas, rect.center_x(), rect.y + 3 + row * ui::LINE);
        }
    }
}

impl Page for List {
    fn name(&self) -> &'static str {
        "menu"
    }

    fn mark(&self) -> usize {
        self.selected
    }

    fn enter(&mut self, hub: &Hub) {
        self.opened_at = hub.t;
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        let count = ENTRIES.len();
        match key {
            Key::Escape if hub.t < self.esc_until => hub.nav = Some(Nav::Leave),
            Key::Escape => self.esc_until = hub.t + ESC_SECONDS,
            Key::Home => self.selected = 0,
            Key::End => self.selected = count - 1,
            Key::Enter | Key::Space | Key::Right | Key::Char('d') => {
                hub.nav = Some(Nav::Open(self.selected));
            }
            _ => {
                if let Some(delta) = vertical(key) {
                    self.selected = wrapped(self.selected, delta, count);
                }
            }
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(index) = row_at(&self.rects, pos) {
            self.selected = index;
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        if let Some(index) = row_at(&self.rects, pos) {
            self.selected = index;
            hub.nav = Some(Nav::Open(index));
        }
    }

    fn wheel(&mut self, away: bool, _hub: &mut Hub) {
        self.selected = wrapped(self.selected, if away { -1 } else { 1 }, ENTRIES.len());
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        let age = hub.t - self.opened_at;
        // The wordmark drops in, then bobs a pixel; the list slides up after it.
        let drop = round((1.0 - ease_out(age / 0.7)) * -36.0);
        let bob = round((hub.t * 1.7).sin());
        let picture = &self.mark.picture;
        canvas.blit(picture, (W - picture.width()) / 2, MARK_Y + drop + bob);
        let slide = round((1.0 - ease_out((age - 0.25) / 0.45)) * 6.0);
        for (index, (entry, rect)) in ENTRIES.iter().zip(&self.rects).enumerate() {
            let moved = Rect::new(rect.x, rect.y + slide, rect.w, rect.h);
            let chosen = index == self.selected;
            let disabled = hub.disabled_reason(entry).is_some();
            ui::plate(canvas, moved, if chosen { ui::YELLOW } else { ui::SLATE });
            let ink = match (chosen, disabled) {
                (true, _) => ui::NIGHT,
                (false, true) => ui::STONE,
                (false, false) => ui::TEXT,
            };
            ui::text(canvas, entry.label, moved.x + 5, moved.y + 3, ink);
            // A cross besides the dimmed label: colour is not the only sign.
            if disabled {
                let x = moved.right() - 10;
                ui::icon(canvas, ui::Icon::Cross, x, moved.y + 3, ui::STONE);
            }
        }
        self.draw_description(canvas, hub, &ENTRIES[self.selected]);
        if hub.t < self.esc_until {
            let text = "Esc otra vez para salir";
            let width = ui::measure(text) + 12;
            let rect = Rect::new((W - width) / 2, HINT_Y - 14, width, 11);
            ui::plate(canvas, rect, ui::YELLOW);
            Text::new(text)
                .ink(ui::NIGHT)
                .center()
                .draw(canvas, rect.center_x(), rect.y + 3);
        }
        hint(canvas, "↑↓ elegir, Intro aceptar, Esc salir");
    }
}
