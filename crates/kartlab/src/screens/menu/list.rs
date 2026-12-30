//! The wordmark and the list: a few lines, two of them with a submenu that takes their place.

use kart_render::palette::kart_ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out};

use super::entries::{ENTRIES, Entry, Group};
use super::hub::{Hub, Nav};
use super::widgets::{HINT_Y, Page, W, hint, round, row_at, vertical, wrapped};
use crate::app::Key;
use crate::panels::title::Wordmark;
use crate::play::choices::KART_COLOR_NAMES;

/// The kart of the backdrop drives to the right of the list.
const LEFT: i32 = 12;
const COLUMN_W: i32 = 130;
const ROW_H: i32 = 13;
const PITCH: i32 = ROW_H + 1;
/// Lines of the longest list, with the title of its submenu.
const ROWS: i32 = 6;
const MARK_Y: i32 = 13;
/// Esc leaves if it is pressed again within this time (s).
const ESC_SECONDS: f64 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Line {
    /// The last game again.
    Resume,
    Group(Group),
    /// The entry with this index.
    Entry(usize),
}

pub struct List {
    mark: Wordmark,
    /// The submenu on screen.
    group: Option<Group>,
    lines: Vec<Line>,
    selected: usize,
    /// Where the player was in each submenu.
    left_at: [Option<Line>; Group::ALL.len()],
    opened_at: f64,
    /// When the lines on screen came in.
    turned_at: f64,
    /// A second Esc before this time leaves.
    esc_until: f64,
}

/// The entries of a submenu, or of the main list.
fn entries_of(group: Option<Group>) -> impl Iterator<Item = Line> {
    (0..ENTRIES.len())
        .filter(move |&index| ENTRIES[index].group == group)
        .map(Line::Entry)
}

impl List {
    pub fn new() -> Self {
        Self {
            mark: Wordmark::new("KART LAB", 4),
            group: None,
            lines: Vec::new(),
            selected: 0,
            left_at: [None; Group::ALL.len()],
            opened_at: 0.0,
            turned_at: 0.0,
            esc_until: -1.0,
        }
    }

    /// Put the lines of `group`, or of the main list, on screen.
    pub fn show(&mut self, group: Option<Group>, hub: &mut Hub) {
        // The way back starts on the line that led here.
        let from = self.group.map(Line::Group);
        if let Some(group) = self.group {
            self.left_at[group as usize] = self.lines.get(self.selected).copied();
        }
        let before = match group {
            Some(group) => self.left_at[group as usize],
            None => from,
        };
        if self.group != group {
            self.turned_at = hub.t;
        }
        self.group = group;
        self.fill(hub);
        let open = |line: &Line| match *line {
            Line::Entry(index) => hub.disabled_reason(&ENTRIES[index]).is_none(),
            Line::Resume | Line::Group(_) => true,
        };
        self.selected = before
            .and_then(|line| self.lines.iter().position(|&l| l == line))
            .or_else(|| self.lines.iter().position(open))
            .unwrap_or(0);
    }

    fn fill(&mut self, hub: &Hub) {
        self.lines.clear();
        if self.group.is_none() {
            let resume = hub.last_game.as_ref().map(|_| Line::Resume);
            self.lines.extend(resume);
            self.lines.extend(Group::ALL.map(Line::Group));
        }
        self.lines.extend(entries_of(self.group));
    }

    /// The list again, on the same line: "Seguir" may have come or gone meanwhile.
    pub fn refresh(&mut self, hub: &mut Hub) {
        hub.find_last_game();
        let line = self.lines.get(self.selected).copied();
        self.fill(hub);
        self.selected = line
            .and_then(|line| self.lines.iter().position(|&l| l == line))
            .unwrap_or(0);
    }

    /// Mark the entry with this index, in its submenu.
    pub fn point_at(&mut self, index: usize, hub: &mut Hub) {
        self.show(ENTRIES[index].group, hub);
        let line = self.lines.iter().position(|&l| l == Line::Entry(index));
        self.selected = line.unwrap_or(0);
    }

    pub fn in_submenu(&self) -> bool {
        self.group.is_some()
    }

    /// The key of the line chosen: that of its entry, `seguir`, `jugar` or `ia`.
    pub fn key_name(&self) -> &'static str {
        match self.lines.get(self.selected) {
            Some(Line::Entry(index)) => ENTRIES[*index].key,
            Some(Line::Group(group)) => group.key(),
            Some(Line::Resume) => "seguir",
            None => "",
        }
    }

    /// Top of the first line, or of the title of the submenu.
    fn top(&self) -> i32 {
        MARK_Y + self.mark.picture.height() + 5
    }

    fn rect(&self, row: usize) -> Rect {
        let row = row as i32 + i32::from(self.in_submenu());
        Rect::new(LEFT, self.top() + row * PITCH, COLUMN_W, ROW_H)
    }

    /// The title of the submenu, which leads back.
    fn title_rect(&self) -> Option<Rect> {
        self.group
            .map(|_| Rect::new(LEFT, self.top(), COLUMN_W, ROW_H))
    }

    fn line_at(&self, pos: (i32, i32)) -> Option<usize> {
        let rects: Vec<Rect> = (0..self.lines.len()).map(|row| self.rect(row)).collect();
        row_at(&rects, pos)
    }

    fn open(&self, hub: &mut Hub) {
        hub.nav = self.lines.get(self.selected).map(|line| match *line {
            Line::Resume => Nav::Resume,
            Line::Group(group) => Nav::Into(group),
            Line::Entry(index) => Nav::Open(index),
        });
    }

    fn move_by(&mut self, delta: i32) {
        self.selected = wrapped(self.selected, delta, self.lines.len());
    }

    fn draw_line(&self, canvas: &mut Surface, hub: &mut Hub, row: usize, rect: Rect) {
        let chosen = row == self.selected;
        ui::plate(canvas, rect, if chosen { ui::YELLOW } else { ui::SLATE });
        let (label, off, entry) = match self.lines[row] {
            Line::Resume => ("Seguir", false, None),
            Line::Group(group) => (group.label(), false, None),
            Line::Entry(index) => {
                let entry = &ENTRIES[index];
                (
                    entry.label,
                    hub.disabled_reason(entry).is_some(),
                    Some(entry),
                )
            }
        };
        let ink = match (chosen, off) {
            (true, _) => ui::NIGHT,
            (false, true) => ui::STONE,
            (false, false) => ui::TEXT,
        };
        let y = rect.y + 4;
        ui::text(canvas, label, rect.x + 5, y, ink);
        let mark = match self.lines[row] {
            // A cross besides the dimmed label: colour is not the only sign.
            _ if off => Some(ui::Icon::Cross),
            Line::Group(_) => Some(ui::Icon::Right),
            Line::Resume | Line::Entry(_) => None,
        };
        if let Some(mark) = mark {
            ui::icon(canvas, mark, rect.right() - 10, y, ink);
        }
        if entry.is_some_and(|entry| entry.key == "kart") {
            let ramp = hub.settings.kart_ramp;
            let swatch = Rect::new(rect.right() - 13, rect.y + 3, 8, 7);
            ui::plate(canvas, swatch, kart_ink(ramp));
            Text::new(KART_COLOR_NAMES[ramp])
                .ink(if chosen { ui::NIGHT } else { ui::STONE_LIGHT })
                .right()
                .draw(canvas, swatch.x - 3, y);
        }
    }

    fn draw_description(&self, canvas: &mut Surface, hub: &mut Hub) {
        let Some(line) = self.lines.get(self.selected) else {
            return;
        };
        let (text, ink) = match *line {
            Line::Resume => {
                let game = hub.last_game.as_ref();
                (
                    game.map_or(String::new(), |(_, what)| what.clone()),
                    ui::TEXT,
                )
            }
            Line::Group(group) => (group.description().to_owned(), ui::TEXT),
            Line::Entry(index) => {
                let entry: &Entry = &ENTRIES[index];
                match hub.disabled_reason(entry) {
                    Some(reason) => (reason.to_owned(), ui::ORANGE),
                    None => (entry.description.to_owned(), ui::TEXT),
                }
            }
        };
        let text = ui::ellipsize(&text, W - 2 * LEFT - 12);
        let y = self.top() + ROWS * PITCH + 4;
        let rect = Rect::new(LEFT, y, ui::measure(&text) + 10, ROW_H);
        ui::plate(canvas, rect, ui::NAVY);
        ui::text(canvas, &text, rect.x + 5, rect.y + 4, ink);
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
        (self.opened_at, self.turned_at) = (hub.t, hub.t + 0.25);
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        match key {
            Key::Escape | Key::Left | Key::Char('a') if self.in_submenu() => {
                hub.nav = Some(Nav::Back);
            }
            Key::Escape if hub.t < self.esc_until => hub.nav = Some(Nav::Leave),
            Key::Escape => self.esc_until = hub.t + ESC_SECONDS,
            Key::Home => self.selected = 0,
            Key::End => self.selected = self.lines.len().saturating_sub(1),
            // Going right never starts anything: it only leads into a submenu.
            Key::Right | Key::Char('d') => {
                if let Some(&Line::Group(group)) = self.lines.get(self.selected) {
                    hub.nav = Some(Nav::Into(group));
                }
            }
            _ if key.is_accept() => self.open(hub),
            _ => {
                if let Some(delta) = vertical(key) {
                    self.move_by(delta);
                }
            }
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(row) = self.line_at(pos) {
            self.selected = row;
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        if let Some(row) = self.line_at(pos) {
            self.selected = row;
            self.open(hub);
        } else if self.title_rect().is_some_and(|rect| rect.contains(pos)) {
            hub.nav = Some(Nav::Back);
        }
    }

    fn wheel(&mut self, away: bool, _hub: &mut Hub) {
        self.move_by(if away { -1 } else { 1 });
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        // The wordmark drops in, then bobs a pixel; the list slides in after it.
        let drop = round((1.0 - ease_out((hub.t - self.opened_at) / 0.7)) * -36.0);
        let bob = round((hub.t * 1.7).sin());
        let picture = &self.mark.picture;
        canvas.blit(picture, (W - picture.width()) / 2, MARK_Y + drop + bob);
        let slide = round((1.0 - ease_out((hub.t - self.turned_at) / 0.25)) * -10.0);
        let moved = |rect: Rect| Rect::new(rect.x + slide, rect.y, rect.w, rect.h);
        if let (Some(rect), Some(group)) = (self.title_rect(), self.group) {
            let rect = moved(rect);
            ui::plate(canvas, rect, ui::NAVY);
            ui::icon(canvas, ui::Icon::Left, rect.x + 5, rect.y + 4, ui::YELLOW);
            ui::text(canvas, group.label(), rect.x + 14, rect.y + 4, ui::YELLOW);
        }
        for row in 0..self.lines.len() {
            self.draw_line(canvas, hub, row, moved(self.rect(row)));
        }
        self.draw_description(canvas, hub);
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
        hint(
            canvas,
            if self.in_submenu() {
                "↑↓ elegir, Intro aceptar, Esc volver"
            } else {
                "↑↓ elegir, Intro aceptar, Esc salir"
            },
        );
    }
}
