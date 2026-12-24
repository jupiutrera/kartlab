//! "Entrenar a la IA": have it learn one circuit or all of them, watch it and stop it. Nothing
//! starts without a key press. "Avanzado" has every configuration, with its technical details.

use std::path::Path;
use std::time::SystemTime;

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text};
use kart_train::run::RunPaths;

use super::dialog::{Act, Dialog};
use super::hub::{Hub, Nav};
use super::launch::Pending;
use super::widgets::{
    HINT_Y, Page, W, button, heading, hint, reason, row_at, scroll_bar, vertical, wrapped,
};
use crate::app::Key;
use crate::play::training::{ConfigInfo, TrainingJob, list_configs};

const WIDTH: i32 = 280;
const LEFT: i32 = (W - WIDTH) / 2;
const TOP: i32 = 30;
const ROW: i32 = 23;
const PANEL_H: i32 = 43;
const BUTTON_H: i32 = 13;
const BUTTON_W: i32 = (WIDTH - 3 * 4) / 4;
const BUTTONS_Y: i32 = HINT_Y - 6 - BUTTON_H - 2;
const PANEL: Rect = Rect::new(LEFT, BUTTONS_Y - 3 - PANEL_H, WIDTH, PANEL_H);
/// Lines of the log in the panel.
const LOG_LINES: usize = 3;
/// The configuration of the AI of the races, by name: the only one outside "Avanzado".
const GENERAL: &str = "random-tracks";
const BUSY: &str = "Ya hay un entrenamiento en marcha";
const NO_RUNS: &str = "Aún no hay entrenamientos";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Button {
    Launch,
    Live,
    Stop,
    Folder,
}

const BUTTONS: [(Button, &str); 4] = [
    (Button::Launch, "Lanzar"),
    (Button::Live, "Ver"),
    (Button::Stop, "Parar"),
    (Button::Folder, "Carpeta"),
];

fn button_rect(index: usize) -> Rect {
    let x = LEFT + index as i32 * (BUTTON_W + 4);
    Rect::new(x, BUTTONS_Y, BUTTON_W, BUTTON_H)
}

/// The lines of a trainer's log that say something to a player: not those with a path or the
/// `Run:` line.
fn says_something(line: &str) -> bool {
    let lower = line.to_lowercase();
    let run = lower
        .strip_prefix("run")
        .is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'));
    let chars: Vec<char> = lower.chars().collect();
    let slash = |c: char| c == '/' || c == '\\';
    let drive = chars
        .windows(3)
        .any(|w| w[0].is_ascii_alphabetic() && w[1] == ':' && slash(w[2]));
    // A name between two slashes.
    let mut parts = lower.split(slash).skip(1).peekable();
    let mut folder = false;
    while let Some(part) = parts.next() {
        let named = !part.is_empty()
            && part
                .chars()
                .all(|c| c.is_alphanumeric() || "_.-".contains(c));
        folder |= named && parts.peek().is_some();
    }
    let file = [".yaml", ".csv", ".zip", ".pkl", ".json"]
        .iter()
        .any(|ending| {
            lower.match_indices(ending).any(|(at, _)| {
                !lower[at + ending.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
            })
        });
    !(run || drive || folder || file)
}

/// The run the live view and the folder button show.
fn shown_run(hub: &mut Hub) -> Option<RunPaths> {
    hub.job
        .as_mut()
        .and_then(TrainingJob::run)
        .or_else(|| hub.live_training())
        .or_else(|| hub.latest_run())
}

/// Start training with the configuration file `config`.
pub fn start(hub: &mut Hub, config: &Path) {
    match TrainingJob::start(&hub.trainer, config, &hub.folders(), SystemTime::now()) {
        Ok(job) => {
            hub.job = Some(job);
            hub.refresh_status();
        }
        Err(error) => hub.say("No se pudo lanzar", error),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Line {
    /// Learn a circuit.
    Learn,
    /// The configuration with this index.
    Config(usize),
    Advanced,
}

pub struct TrainPage {
    configs: Vec<ConfigInfo>,
    /// With every configuration, instead of what a player needs.
    advanced: bool,
    selected: usize,
    /// First row on screen.
    scroll: usize,
    opened_at: f64,
}

impl TrainPage {
    pub fn new(hub: &Hub) -> Self {
        Self {
            configs: list_configs(&hub.paths.configs()),
            advanced: false,
            selected: 0,
            scroll: 0,
            opened_at: 0.0,
        }
    }

    /// How many rows fit above the panel of the training.
    fn visible(&self) -> usize {
        let room = ((PANEL.y - 4 - TOP) / ROW) as usize;
        self.count().min(room)
    }

    fn lines(&self) -> Vec<Line> {
        let configs = (0..self.configs.len()).map(Line::Config);
        if self.advanced {
            return configs.collect();
        }
        let general = configs.filter(
            |line| matches!(line, Line::Config(index) if self.configs[*index].name == GENERAL),
        );
        let advanced = (!self.configs.is_empty()).then_some(Line::Advanced);
        [Line::Learn]
            .into_iter()
            .chain(general)
            .chain(advanced)
            .collect()
    }

    fn count(&self) -> usize {
        self.lines().len()
    }

    fn line(&self) -> Line {
        self.lines()[self.selected]
    }

    /// The configuration chosen, if it is one.
    fn config(&self) -> Option<&ConfigInfo> {
        match self.line() {
            Line::Config(index) => Some(&self.configs[index]),
            Line::Learn | Line::Advanced => None,
        }
    }

    fn show_advanced(&mut self, advanced: bool) {
        self.advanced = advanced;
        // Back where it was opened from.
        self.selected = if advanced { 0 } else { self.count() - 1 };
        self.scroll = 0;
    }

    fn rows(&self) -> Vec<Rect> {
        (0..self.visible())
            .map(|n| Rect::new(LEFT, TOP + n as i32 * ROW, WIDTH, ROW - 2))
            .collect()
    }

    fn row_under(&self, pos: (i32, i32)) -> Option<usize> {
        row_at(&self.rows(), pos).map(|n| self.scroll + n)
    }

    fn move_by(&mut self, delta: i32) {
        self.selected = wrapped(self.selected, delta, self.count());
        let below = (self.selected + 1).saturating_sub(self.visible());
        self.scroll = self.scroll.clamp(below, self.selected);
    }

    /// Why a button is off, if it is.
    fn off(&self, button: Button, hub: &mut Hub) -> Option<&'static str> {
        match button {
            Button::Launch => {
                if self.line() == Line::Advanced {
                    None
                } else if hub.training_alive() {
                    Some(BUSY)
                } else {
                    let config = self.config();
                    let broken = config.is_some_and(|config| config.error.is_some());
                    broken.then_some("Configuración no válida")
                }
            }
            Button::Stop => {
                let stoppable = hub
                    .job
                    .as_mut()
                    .is_some_and(|job| job.running() && !job.stopping());
                (!stoppable).then_some("Nada que parar")
            }
            Button::Live | Button::Folder => shown_run(hub).is_none().then_some(NO_RUNS),
        }
    }

    fn press(&mut self, button: Button, hub: &mut Hub) {
        match button {
            Button::Launch if self.line() == Line::Advanced => self.show_advanced(true),
            Button::Launch => self.launch(hub),
            Button::Stop => {
                if self.off(Button::Stop, hub).is_some() {
                    hub.say("Nada que parar", "No hay nada que parar.");
                } else if let Some(job) = &mut hub.job {
                    job.request_stop(SystemTime::now());
                    hub.refresh_status();
                }
            }
            Button::Live | Button::Folder => {
                let Some(run) = shown_run(hub) else {
                    return hub.say(NO_RUNS, "Lanza un entrenamiento primero.");
                };
                if button == Button::Live {
                    hub.defer(Pending::Live(run));
                } else if let Err(error) = (hub.opener)(&run.root) {
                    hub.say("No se pudo abrir la carpeta", error.to_string());
                }
            }
        }
    }

    fn launch(&self, hub: &mut Hub) {
        let config = self.config();
        if let Some(why) = self.off(Button::Launch, hub) {
            let detail = config.and_then(|config| config.error.as_deref());
            return hub.say("No se puede lanzar", detail.unwrap_or(why));
        }
        let Some(config) = config else {
            hub.nav = Some(Nav::Advance); // to the circuits
            return;
        };
        if config.is_long() {
            hub.dialog = Some(Dialog::question(
                "Entrenamiento largo",
                &format!("«{}» tarda {}. ¿Lanzar?", config.name, config.estimate()),
                Act::Train(config.path.clone()),
            ));
        } else {
            start(hub, &config.path);
        }
    }

    /// A row for the player: what it does and, below, what to expect.
    fn draw_plain(canvas: &mut Surface, rect: Rect, chosen: bool, (name, detail): (&str, &str)) {
        ui::plate(
            canvas,
            rect,
            if chosen { ui::YELLOW } else { ui::NAVY_LIGHT },
        );
        let ink = |plain| if chosen { ui::NIGHT } else { plain };
        let (x, y) = (rect.x + 5, rect.y + 3);
        ui::text(canvas, name, x, y, ink(ui::WHITE));
        ui::text(canvas, detail, x, y + 9, ink(ui::STONE_LIGHT));
    }

    fn draw_config(canvas: &mut Surface, config: &ConfigInfo, rect: Rect, chosen: bool) {
        ui::plate(canvas, rect, if chosen { ui::YELLOW } else { ui::SLATE });
        let ink = if chosen { ui::NIGHT } else { ui::TEXT };
        let small = if chosen { ui::NIGHT } else { ui::STONE_LIGHT };
        let inner = rect.w - 12;
        let (name, name_ink, detail) = if let Some(error) = &config.error {
            let file = config.path.file_name().unwrap_or_default();
            let name = format!("{}, no válido", file.to_string_lossy());
            if !chosen {
                let x = rect.right() - 9;
                ui::icon(canvas, ui::Icon::Warn, x, rect.y + 3, ui::ORANGE);
            }
            let last = error.lines().last().unwrap_or_default();
            (
                name,
                if chosen { ui::NIGHT } else { ui::ORANGE },
                last.to_owned(),
            )
        } else {
            let steps = ui::fmt_count(config.total_steps);
            let mut detail = format!("{steps} pasos, {}", config.estimate());
            // A comment is shown whole or not at all.
            let commented = format!("{detail}. {}", config.comment);
            if !config.comment.is_empty() && ui::measure(&commented) <= inner {
                detail = commented;
            }
            (config.name.clone(), ink, detail)
        };
        let name = ui::ellipsize(&name, inner - 10);
        ui::text(canvas, &name, rect.x + 5, rect.y + 3, name_ink);
        let detail = ui::ellipsize(&detail, inner);
        ui::text(canvas, &detail, rect.x + 5, rect.y + 12, small);
    }

    fn draw_panel(&self, canvas: &mut Surface, hub: &mut Hub) {
        let inside = ui::plate(canvas, PANEL, ui::SLATE);
        ui::hline(canvas, PANEL.x + 1, PANEL.y + 1, PANEL.w - 2, ui::YELLOW);
        let status = hub.status_line();
        let (x, y) = (inside.x + 4, inside.y + 4);
        if status.is_empty() {
            ui::text(canvas, "Sin entrenamiento en marcha", x, y, ui::STONE_LIGHT);
        } else {
            ui::icon(canvas, ui::Icon::Play, inside.x + 3, y, ui::YELLOW);
            let status = ui::ellipsize(&status, inside.w - 16);
            ui::text(canvas, &status, inside.x + 11, y, ui::YELLOW);
        }
        let Some(job) = &mut hub.job else {
            return;
        };
        if !self.advanced {
            if !status.is_empty() {
                let bar = Rect::new(x, inside.y + 18, inside.w - 8, 7);
                ui::bar(canvas, bar, job.progress(), ui::YELLOW);
            }
            return;
        }
        let log = job.log_tail(12);
        let told: Vec<&String> = log.iter().filter(|line| says_something(line)).collect();
        let last = &told[told.len().saturating_sub(LOG_LINES)..];
        for (line, row) in last.iter().zip(0..) {
            let line = ui::ellipsize(line, inside.w - 8);
            ui::text(canvas, &line, x, inside.y + 15 + 9 * row, ui::STONE_LIGHT);
        }
    }
}

impl Page for TrainPage {
    fn name(&self) -> &'static str {
        "train"
    }

    fn mark(&self) -> usize {
        self.selected + 100 * usize::from(self.advanced)
    }

    fn dim(&self) -> i32 {
        90
    }

    /// It has its own panel.
    fn shows_status(&self) -> bool {
        false
    }

    fn enter(&mut self, hub: &Hub) {
        self.opened_at = hub.t;
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        match key {
            Key::Escape if self.advanced => self.show_advanced(false),
            Key::Escape => hub.nav = Some(Nav::Back),
            // Space does not launch: it is too easy to press.
            Key::Enter => self.press(Button::Launch, hub),
            Key::Char('v') => self.press(Button::Live, hub),
            Key::Char('p') => self.press(Button::Stop, hub),
            Key::Char('o') => self.press(Button::Folder, hub),
            _ => {
                if let Some(delta) = vertical(key) {
                    self.move_by(delta);
                }
            }
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(over) = self.row_under(pos) {
            self.selected = over;
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        if let Some(over) = self.row_under(pos) {
            self.selected = over;
            if self.line() == Line::Advanced {
                self.show_advanced(true);
            }
        } else if let Some(index) = (0..BUTTONS.len()).find(|&i| button_rect(i).contains(pos)) {
            self.press(BUTTONS[index].0, hub);
        }
    }

    fn wheel(&mut self, away: bool, _hub: &mut Hub) {
        self.move_by(if away { -1 } else { 1 });
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        let title = if self.advanced {
            "AVANZADO"
        } else {
            "ENTRENAR A LA IA"
        };
        heading(canvas, title, hub.t - self.opened_at);
        if self.configs.is_empty() {
            let y = TOP + ROW;
            ui::icon_outlined(canvas, ui::Icon::Warn, LEFT, y + 1, ui::ORANGE, ui::NIGHT);
            Text::new("No hay configuraciones")
                .ink(ui::ORANGE)
                .outline(ui::NIGHT)
                .draw(canvas, LEFT + 8, y);
        }
        let rows = self.rows();
        let lines = self.lines();
        for (n, &rect) in rows.iter().enumerate() {
            let index = self.scroll + n;
            let chosen = index == self.selected;
            let plain = match lines[index] {
                Line::Learn => (
                    "Aprender un circuito",
                    "El que elijas, mientras la miras".to_owned(),
                ),
                Line::Config(index) => {
                    let config = &self.configs[index];
                    if self.advanced || config.error.is_some() {
                        Self::draw_config(canvas, config, rect, chosen);
                        continue;
                    }
                    let time = config.estimate();
                    let detail = format!("Tarda {time}. Es la que corre contra ti");
                    ("Aprender todos los circuitos", detail)
                }
                Line::Advanced => ("Avanzado", "Configuraciones, pasos y registro".to_owned()),
            };
            Self::draw_plain(canvas, rect, chosen, (plain.0, &plain.1));
        }
        if self.count() > self.visible() {
            let height = rows.len() as i32 * ROW - 2;
            let shown = (self.scroll, rows.len(), self.count());
            scroll_bar(canvas, (LEFT + WIDTH + 3, TOP, height), shown);
        }
        self.draw_panel(canvas, hub);
        let mut why = None;
        for (i, (which, label)) in BUTTONS.into_iter().enumerate() {
            let rect = button_rect(i);
            let off = self.off(which, hub);
            button(canvas, rect, label, off.is_some(), false);
            if rect.contains(hub.mouse) {
                why = why.or(off);
            }
        }
        match why {
            Some(why) => reason(canvas, why),
            None => hint(
                canvas,
                match self.line() {
                    Line::Learn => "Intro elegir circuito, V ver, P parar, O carpeta",
                    Line::Config(_) => "Intro lanzar, V ver, P parar, O carpeta",
                    Line::Advanced => "Intro abrir, V ver, P parar, O carpeta",
                },
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::says_something;

    #[test]
    fn the_training_panel_leaves_out_the_log_lines_that_carry_a_path() {
        let log = [
            "Run: runs/2026-11-04_2222_demo-live",
            "Entrenando 10k/400k",
            "Config: configs/random-tracks.yaml",
            r"C:\Users\x\runs\a\metrics.csv",
            "en C:/x",
            "runs/a/b",
            "paso 3000",
            "90 pasos/s",
            "Running fine",
        ];
        let kept: Vec<&str> = log
            .into_iter()
            .filter(|line| says_something(line))
            .collect();
        assert_eq!(
            kept,
            [
                "Entrenando 10k/400k",
                "paso 3000",
                "90 pasos/s",
                "Running fine"
            ]
        );
    }
}
