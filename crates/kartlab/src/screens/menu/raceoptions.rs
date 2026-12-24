//! The options of the race against the AI, between the circuit and the race. What is chosen is
//! remembered in the settings.

use kart_render::rect::Rect;
use kart_render::surface::Surface;

use super::hub::{Hub, Nav};
use super::widgets::{Page, W, button, heading, hint, horizontal, row, row_at, vertical, wrapped};
use crate::app::Key;
use crate::play::settings::{RACE_LAPS, RACE_RIVALS};
use crate::play::standings::{DIFFICULTIES, difficulty_of};

/// The start button, under the four values.
const START: usize = 4;
const ROW_W: i32 = 260;

fn rects() -> [Rect; START + 1] {
    std::array::from_fn(|i| {
        let gap = if i == START { 6 } else { 0 };
        Rect::new((W - ROW_W) / 2, 34 + i as i32 * 16 + gap, ROW_W, 14)
    })
}

fn cycled<T: Copy + PartialEq>(items: &[T], current: T, delta: i32) -> T {
    let at = items.iter().position(|&item| item == current).unwrap_or(0);
    items[wrapped(at, delta, items.len())]
}

pub struct RacePage {
    selected: usize,
    opened_at: f64,
}

impl RacePage {
    pub fn new() -> Self {
        Self {
            // Enter right away races with what was chosen last time.
            selected: START,
            opened_at: 0.0,
        }
    }

    fn change(&self, delta: i32, hub: &mut Hub) {
        let settings = &mut hub.settings;
        match self.selected {
            0 => {
                let keys = DIFFICULTIES.map(|level| level.key);
                let current = settings.race_difficulty.as_str();
                settings.race_difficulty = cycled(&keys, current, delta).to_owned();
            }
            1 => settings.race_rivals = cycled(&RACE_RIVALS, settings.race_rivals, delta),
            2 => settings.race_laps = cycled(&RACE_LAPS, settings.race_laps, delta),
            3 => settings.race_collisions = !settings.race_collisions,
            _ => return,
        }
        hub.save_settings();
    }

    fn start(hub: &mut Hub) {
        hub.save_settings();
        hub.nav = Some(Nav::Advance);
    }
}

impl Page for RacePage {
    fn name(&self) -> &'static str {
        "race"
    }

    fn mark(&self) -> usize {
        self.selected
    }

    fn dim(&self) -> i32 {
        90
    }

    fn enter(&mut self, hub: &Hub) {
        self.opened_at = hub.t;
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        if key == Key::Escape {
            hub.nav = Some(Nav::Back);
        } else if let Some(delta) = vertical(key) {
            self.selected = wrapped(self.selected, delta, START + 1);
        } else if let Some(delta) = horizontal(key) {
            self.change(delta, hub);
        } else if key.is_accept() {
            Self::start(hub);
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(over) = row_at(&rects(), pos) {
            self.selected = over;
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        let Some(over) = row_at(&rects(), pos) else {
            return;
        };
        self.selected = over;
        if over == START {
            Self::start(hub);
        } else {
            // The left third goes back, the rest forward.
            let area = rects()[over];
            self.change(if pos.0 < area.x + area.w / 3 { -1 } else { 1 }, hub);
        }
    }

    fn wheel(&mut self, away: bool, hub: &mut Hub) {
        self.change(if away { 1 } else { -1 }, hub);
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        heading(canvas, "CARRERA CONTRA LA IA", hub.t - self.opened_at);
        let settings = &hub.settings;
        let difficulty = difficulty_of(&settings.race_difficulty).map_or("", |level| level.label);
        let values = [
            ("Dificultad", difficulty.to_owned()),
            ("Rivales", settings.race_rivals.to_string()),
            ("Vueltas", settings.race_laps.to_string()),
            (
                "Colisiones",
                (if settings.race_collisions {
                    "Sí"
                } else {
                    "No"
                })
                .to_owned(),
            ),
        ];
        let rects = rects();
        for (i, (label, value)) in values.iter().enumerate() {
            row(canvas, rects[i], i == self.selected, label, Some(value));
        }
        let chosen = self.selected == START;
        button(canvas, rects[START], "EMPEZAR", false, chosen);
        hint(canvas, "←→ cambiar, Intro empezar, Esc volver");
    }
}
