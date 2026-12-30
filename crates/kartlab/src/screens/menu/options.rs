//! The options, in sections: the game, the screen, the sound, the keys and the AI.

use kart_render::palette::Variant;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text};

use super::hub::{Hub, Nav};
use super::widgets::{Page, W, heading, hint, horizontal, reason, row, row_at, vertical, wrapped};
use crate::app::Key;
use crate::panels::overlays::run_title;
use crate::play::choices::KART_COLOR_NAMES;
use crate::play::keys::{Action, Keys};
use crate::play::settings::{CAMERAS, SCALES, Tempo};
use crate::play::tips::Learned;
use crate::sound::MAX_VOLUME;

const ROW_W: i32 = 260;
const TABS_Y: i32 = 33;
const ROWS_Y: i32 = 51;
/// Where the chosen line is explained.
const ABOUT_Y: i32 = 145;

/// A line of the options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Kart,
    Tempo,
    Camera,
    Light,
    Shake,
    Tips,
    Scale,
    Fullscreen,
    Sound,
    Volume,
    MusicVolume,
    Key(Action),
    UsualKeys,
    Ai,
}

impl Item {
    fn label(self) -> &'static str {
        match self {
            Self::Kart => "Kart",
            Self::Tempo => "Velocidad",
            Self::Camera => "Cámara",
            Self::Light => "Luz",
            Self::Shake => "Vibración de cámara",
            Self::Tips => "Consejos",
            Self::Scale => "Ventana",
            Self::Fullscreen => "Pantalla completa",
            Self::Sound => "Sonido",
            Self::Volume => "Efectos",
            Self::MusicVolume => "Música",
            Self::Key(action) => action.label(),
            Self::UsualKeys => "Volver a las de fábrica",
            Self::Ai => "IA",
        }
    }

    fn about(self) -> &'static str {
        match self {
            Self::Kart => "El color de tu kart",
            Self::Tempo => "El ritmo del juego. No cambia los tiempos",
            Self::Camera => "En automática, cada modo usa la suya",
            Self::Light => "La hora del día en los circuitos",
            Self::Shake => "La sacudida de los golpes",
            Self::Tips => "Te dicen qué pulsar, hasta que lo haces",
            Self::Scale => "Cuántas veces se amplía la imagen",
            Self::Fullscreen => "También con F11",
            Self::Sound => "También con F9",
            Self::Volume => "El motor y los avisos, de 0 a 10",
            Self::MusicVolume => "De 0 a 10",
            Self::Key(Action::Drift) => "Espacio vale siempre",
            Self::Key(_) => "Las flechas valen siempre",
            Self::UsualKeys => "WASD y Mayús",
            Self::Ai => "En automática, corre la mejor y ves la última",
        }
    }

    /// Whether it does nothing to a game that has already started.
    fn is_for_the_next_game(self) -> bool {
        matches!(self, Self::Kart | Self::Ai)
    }
}

const SECTIONS: [(&str, &[Item]); 5] = [
    (
        "Juego",
        &[
            Item::Kart,
            Item::Tempo,
            Item::Camera,
            Item::Light,
            Item::Shake,
            Item::Tips,
        ],
    ),
    ("Pantalla", &[Item::Scale, Item::Fullscreen]),
    ("Sonido", &[Item::Sound, Item::Volume, Item::MusicVolume]),
    (
        "Teclas",
        &[
            Item::Key(Action::Accelerate),
            Item::Key(Action::Brake),
            Item::Key(Action::Left),
            Item::Key(Action::Right),
            Item::Key(Action::Drift),
            Item::UsualKeys,
        ],
    ),
    ("IA", &[Item::Ai]),
];

/// The item `delta` places after `current`, round the ends; the first if `current` is not there.
fn cycled<T: PartialEq + Clone>(items: &[T], current: &T, delta: i32) -> T {
    let at = items.iter().position(|item| item == current).unwrap_or(0);
    items[wrapped(at, delta, items.len())].clone()
}

fn yes_or_no(on: bool) -> &'static str {
    if on { "Sí" } else { "No" }
}

fn light_name(light: Variant) -> &'static str {
    match light {
        Variant::Day => "Día",
        Variant::Sunset => "Atardecer",
        Variant::Night => "Noche",
    }
}

fn camera_name(camera: &str) -> &'static str {
    match camera {
        "chase" => "Persecución",
        "broadcast" => "Retransmisión",
        "top" => "Cenital",
        _ => "Automática",
    }
}

fn tempo_name(tempo: Tempo) -> &'static str {
    match tempo {
        Tempo::Normal => "Normal",
        Tempo::Fast => "Rápida",
        Tempo::Fastest => "Muy rápida",
    }
}

pub struct OptionsPage {
    sections: Vec<(&'static str, Vec<Item>)>,
    section: usize,
    /// The line chosen in the section; `None`: the sections themselves.
    row: Option<usize>,
    /// The next key is for the action of the chosen line.
    waiting: bool,
    /// Why the last key was not taken.
    refused: Option<&'static str>,
    opened_at: f64,
}

impl OptionsPage {
    /// Over a paused game, without what only the next one would notice.
    pub fn new(over_a_game: bool) -> Self {
        let sections = SECTIONS.map(|(name, items)| {
            let kept = items
                .iter()
                .copied()
                .filter(|item| !(over_a_game && item.is_for_the_next_game()));
            (name, kept.collect::<Vec<Item>>())
        });
        Self {
            sections: sections
                .into_iter()
                .filter(|(_, items)| !items.is_empty())
                .collect(),
            section: 0,
            row: None,
            waiting: false,
            refused: None,
            opened_at: 0.0,
        }
    }

    fn items(&self) -> &[Item] {
        &self.sections[self.section].1
    }

    fn item(&self) -> Option<Item> {
        self.row.map(|row| self.items()[row])
    }

    fn rects(&self) -> Vec<Rect> {
        (0..self.items().len())
            .map(|i| Rect::new((W - ROW_W) / 2, ROWS_Y + i as i32 * 14, ROW_W, 13))
            .collect()
    }

    fn tabs(&self) -> Vec<Rect> {
        let widths: Vec<i32> = self
            .sections
            .iter()
            .map(|(name, _)| ui::measure(name) + 12)
            .collect();
        let all = widths.iter().sum::<i32>() + 2 * (widths.len() as i32 - 1);
        let mut x = (W - all) / 2;
        let place = |width: i32| {
            let rect = Rect::new(x, TABS_Y, width, 13);
            x += width + 2;
            rect
        };
        widths.into_iter().map(place).collect()
    }

    fn turn_to(&mut self, section: usize) {
        self.section = section;
        self.row = None;
        (self.waiting, self.refused) = (false, None);
    }

    /// Up or down: the sections are one more line, above the others.
    fn move_by(&mut self, delta: i32) {
        let at = self.row.map_or(0, |row| row + 1);
        let next = wrapped(at, delta, self.items().len() + 1);
        self.row = next.checked_sub(1);
    }

    fn value(item: Item, hub: &mut Hub) -> String {
        let runs = hub.run_names();
        let settings = &hub.settings;
        match item {
            Item::Kart => KART_COLOR_NAMES[settings.kart_ramp].to_owned(),
            Item::Tempo => tempo_name(settings.tempo).to_owned(),
            Item::Camera => camera_name(&settings.camera).to_owned(),
            Item::Light => light_name(settings.light).to_owned(),
            Item::Shake => yes_or_no(settings.shake).to_owned(),
            Item::Tips => yes_or_no(settings.tips_done != Learned::ALL).to_owned(),
            Item::Scale => settings.scale.map_or_else(
                || "Automática".to_owned(),
                |s| format!("{s}×  ({}×{})", 320 * s, 180 * s),
            ),
            Item::Fullscreen => yes_or_no(settings.fullscreen).to_owned(),
            Item::Sound => yes_or_no(settings.sound).to_owned(),
            Item::Volume => settings.sound_volume.to_string(),
            Item::MusicVolume => settings.music_volume.to_string(),
            Item::Key(action) => settings.keys.name(action),
            Item::UsualKeys => String::new(),
            Item::Ai if runs.is_empty() => "Ninguna".to_owned(),
            Item::Ai if runs.contains(&settings.last_run) => {
                run_title(std::path::Path::new(&settings.last_run))
            }
            Item::Ai => "Automática".to_owned(),
        }
    }

    fn change(&mut self, delta: i32, hub: &mut Hub) {
        let Some(item) = self.item() else {
            return;
        };
        let settings = &mut hub.settings;
        match item {
            Item::Kart => {
                settings.kart_ramp = wrapped(settings.kart_ramp, delta, KART_COLOR_NAMES.len());
            }
            Item::Tempo => settings.tempo = cycled(&Tempo::ALL, &settings.tempo, delta),
            Item::Camera => {
                let camera = settings.camera.as_str();
                settings.camera = cycled(&CAMERAS, &camera, delta).to_owned();
            }
            Item::Light => settings.light = cycled(&Variant::ALL, &settings.light, delta),
            Item::Shake => settings.shake = !settings.shake,
            // They go away on their own too, and this brings them back.
            Item::Tips => {
                settings.tips_done = if settings.tips_done == Learned::ALL {
                    Learned::default()
                } else {
                    Learned::ALL
                };
            }
            Item::Scale => {
                let sizes: Vec<Option<u32>> = [None].into_iter().chain(SCALES.map(Some)).collect();
                settings.scale = cycled(&sizes, &settings.scale, delta);
                hub.scale = settings.scale;
            }
            Item::Fullscreen => {
                settings.fullscreen = !settings.fullscreen;
                hub.fullscreen = settings.fullscreen;
            }
            Item::Sound => {
                settings.sound = !settings.sound;
                hub.sound = settings.sound;
            }
            Item::Volume | Item::MusicVolume => {
                let volume = match item {
                    Item::Volume => &mut settings.sound_volume,
                    _ => &mut settings.music_volume,
                };
                *volume = volume.saturating_add_signed(delta as i8).min(MAX_VOLUME);
            }
            // A key is not one of a few: these two only answer to Enter.
            Item::Key(_) | Item::UsualKeys => return,
            Item::Ai => {
                let mut names = vec![String::new()];
                names.extend(hub.run_names());
                hub.settings.last_run = cycled(&names, &hub.settings.last_run, delta);
            }
        }
        hub.save_settings();
    }

    /// Enter, or a click on the line.
    fn accept(&mut self, delta: i32, hub: &mut Hub) {
        match self.item() {
            Some(Item::Key(_)) => (self.waiting, self.refused) = (true, None),
            Some(Item::UsualKeys) => {
                hub.settings.keys = Keys::default();
                hub.save_settings();
            }
            Some(_) => self.change(delta, hub),
            None => self.row = Some(0),
        }
    }

    /// The key pressed after "Pulsa una tecla".
    fn take_key(&mut self, action: Action, key: Key, hub: &mut Hub) {
        if key == Key::Escape {
            (self.waiting, self.refused) = (false, None);
            return;
        }
        match hub.settings.keys.assign(action, key) {
            Ok(()) => {
                (self.waiting, self.refused) = (false, None);
                hub.save_settings();
            }
            Err(why) => self.refused = Some(why),
        }
    }
}

impl Page for OptionsPage {
    fn name(&self) -> &'static str {
        "options"
    }

    fn mark(&self) -> usize {
        100 * self.section + self.row.map_or(0, |row| row + 1) + usize::from(self.waiting) * 50
    }

    fn dim(&self) -> i32 {
        90
    }

    fn enter(&mut self, hub: &Hub) {
        self.opened_at = hub.t;
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        if let (true, Some(Item::Key(action))) = (self.waiting, self.item()) {
            return self.take_key(action, key, hub);
        }
        if key == Key::Escape {
            hub.nav = Some(Nav::Back);
        } else if key == Key::Tab {
            self.turn_to(wrapped(self.section, 1, self.sections.len()));
        } else if let Some(delta) = vertical(key) {
            self.move_by(delta);
        } else if let Some(delta) = horizontal(key) {
            if self.row.is_none() {
                self.turn_to(wrapped(self.section, delta, self.sections.len()));
            } else {
                self.change(delta, hub);
            }
        } else if key.is_accept() {
            self.accept(1, hub);
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(over) = row_at(&self.rects(), pos).filter(|_| !self.waiting) {
            self.row = Some(over);
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        if std::mem::take(&mut self.waiting) {
            self.refused = None;
        } else if let Some(section) = row_at(&self.tabs(), pos) {
            self.turn_to(section);
        } else if let Some(over) = row_at(&self.rects(), pos) {
            self.row = Some(over);
            // The left third goes back, the rest forward.
            let area = self.rects()[over];
            self.accept(if pos.0 < area.x + area.w / 3 { -1 } else { 1 }, hub);
        }
    }

    fn wheel(&mut self, away: bool, hub: &mut Hub) {
        if !self.waiting {
            self.change(if away { 1 } else { -1 }, hub);
        }
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        heading(canvas, "OPCIONES", hub.t - self.opened_at);
        for (i, rect) in self.tabs().into_iter().enumerate() {
            let here = i == self.section;
            let (fill, ink) = match (here, self.row) {
                (true, None) => (ui::YELLOW, ui::NIGHT),
                (true, Some(_)) => (ui::NAVY, ui::YELLOW),
                (false, _) => (ui::SLATE, ui::STONE_LIGHT),
            };
            ui::plate(canvas, rect, fill);
            ui::text(canvas, self.sections[i].0, rect.x + 6, rect.y + 4, ink);
        }
        for (i, rect) in self.rects().into_iter().enumerate() {
            let item = self.items()[i];
            let chosen = self.row == Some(i);
            let value = Self::value(item, hub);
            match item {
                Item::Key(_) | Item::UsualKeys => {
                    row(canvas, rect, chosen, item.label(), None);
                    let asking = chosen && self.waiting;
                    let value = if asking { "Pulsa una tecla…" } else { &value };
                    Text::new(value)
                        .ink(if chosen { ui::NIGHT } else { ui::YELLOW })
                        .right()
                        .draw(canvas, rect.right() - 5, rect.y + 3);
                }
                _ => row(canvas, rect, chosen, item.label(), Some(&value)),
            }
        }
        if let Some(item) = self.item() {
            ui::caption(canvas, item.about(), W / 2, ABOUT_Y, ui::TEXT, ui::NAVY);
        }
        match (self.refused, self.item()) {
            (Some(why), _) => reason(canvas, why),
            _ if self.waiting => hint(canvas, "Esc la deja como estaba"),
            (_, None) => hint(canvas, "←→ sección, ↓ entrar, Esc volver"),
            (_, Some(Item::Key(_) | Item::UsualKeys)) => {
                hint(canvas, "↑↓ elegir, Intro cambiar, Esc volver");
            }
            _ => hint(canvas, "↑↓ elegir, ←→ cambiar, Esc volver"),
        }
    }
}
