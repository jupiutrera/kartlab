//! Window, light, camera, speed, which AI and the sound.

use kart_render::palette::Variant;
use kart_render::rect::Rect;
use kart_render::surface::Surface;

use super::hub::{Hub, Nav};
use super::widgets::{Page, W, heading, hint, horizontal, row, row_at, vertical, wrapped};
use crate::app::Key;
use crate::panels::overlays::run_title;
use crate::play::settings::{CAMERAS, SCALES, Tempo};
use crate::sound::MAX_VOLUME;

const ROWS: usize = 9;
const ROW_W: i32 = 260;

fn rect(row: usize) -> Rect {
    Rect::new((W - ROW_W) / 2, 34 + row as i32 * 14, ROW_W, 13)
}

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
    selected: usize,
    opened_at: f64,
}

impl OptionsPage {
    pub fn new() -> Self {
        Self {
            selected: 0,
            opened_at: 0.0,
        }
    }

    fn rows(hub: &mut Hub) -> [(&'static str, String); ROWS] {
        let runs = hub.run_names();
        let settings = &hub.settings;
        let scale = settings.scale.map_or_else(
            || "Automática".to_owned(),
            |s| format!("{s}×  ({}×{})", 320 * s, 180 * s),
        );
        let ai = if runs.is_empty() {
            "Ninguna".to_owned()
        } else if runs.contains(&settings.last_run) {
            run_title(std::path::Path::new(&settings.last_run))
        } else {
            "La última".to_owned()
        };
        [
            ("Ventana", scale),
            (
                "Pantalla completa",
                yes_or_no(settings.fullscreen).to_owned(),
            ),
            ("Luz", light_name(settings.light).to_owned()),
            ("Cámara", camera_name(&settings.camera).to_owned()),
            ("Velocidad", tempo_name(settings.tempo).to_owned()),
            ("Vibración de cámara", yes_or_no(settings.shake).to_owned()),
            ("IA", ai),
            ("Sonido", yes_or_no(settings.sound).to_owned()),
            ("Volumen", settings.sound_volume.to_string()),
        ]
    }

    fn change(&self, delta: i32, hub: &mut Hub) {
        match self.selected {
            0 => {
                let sizes: Vec<Option<u32>> = [None].into_iter().chain(SCALES.map(Some)).collect();
                hub.settings.scale = cycled(&sizes, &hub.settings.scale, delta);
                hub.scale = hub.settings.scale;
            }
            1 => {
                hub.settings.fullscreen = !hub.settings.fullscreen;
                hub.fullscreen = hub.settings.fullscreen;
            }
            2 => hub.settings.light = cycled(&Variant::ALL, &hub.settings.light, delta),
            3 => {
                let camera = hub.settings.camera.as_str();
                hub.settings.camera = cycled(&CAMERAS, &camera, delta).to_owned();
            }
            4 => hub.settings.tempo = cycled(&Tempo::ALL, &hub.settings.tempo, delta),
            5 => hub.settings.shake = !hub.settings.shake,
            6 => {
                let mut names = vec![String::new()];
                names.extend(hub.run_names());
                hub.settings.last_run = cycled(&names, &hub.settings.last_run, delta);
            }
            7 => {
                hub.settings.sound = !hub.settings.sound;
                hub.sound = hub.settings.sound;
            }
            _ => {
                let volume = hub.settings.sound_volume.saturating_add_signed(delta as i8);
                hub.settings.sound_volume = volume.min(MAX_VOLUME);
            }
        }
        hub.save_settings();
    }
}

impl Page for OptionsPage {
    fn name(&self) -> &'static str {
        "options"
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
            self.selected = wrapped(self.selected, delta, ROWS);
        } else if let Some(delta) = horizontal(key).or(key.is_accept().then_some(1)) {
            self.change(delta, hub);
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(over) = row_at(&std::array::from_fn::<_, ROWS, _>(rect), pos) {
            self.selected = over;
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        if let Some(over) = row_at(&std::array::from_fn::<_, ROWS, _>(rect), pos) {
            self.selected = over;
            // The left third goes back, the rest forward.
            let area = rect(over);
            self.change(if pos.0 < area.x + area.w / 3 { -1 } else { 1 }, hub);
        }
    }

    fn wheel(&mut self, away: bool, hub: &mut Hub) {
        self.change(if away { 1 } else { -1 }, hub);
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        heading(canvas, "OPCIONES", hub.t - self.opened_at);
        for (i, (label, value)) in Self::rows(hub).iter().enumerate() {
            row(canvas, rect(i), i == self.selected, label, Some(value));
        }
        hint(canvas, "↑↓ elegir, ←→ cambiar, Esc volver");
    }
}
