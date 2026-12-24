//! "Elige circuito": cards with the name, the length and a small drawing of each circuit. The
//! same page picks what the editor opens.

use std::path::Path;
use std::sync::Arc;

use kart_core::rng::Rng;
use kart_core::track::{Track, TrackParams};
use kart_core::trackfile::{TrackSpec, load_track_file};
use kart_core::tracksets::{
    EVAL_TRACKS, SHOWCASE, eval_track, sample_train_seed, showcase_track, train_track,
};
use kart_render::draw;
use kart_render::palette::rgb;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text};

use super::entries::{Flow, Step};
use super::hub::{Hub, Nav};
use super::widgets::{Page, W, heading, hint, horizontal, scroll_bar, vertical, wrapped};
use crate::app::Key;
use crate::paths::Paths;
use crate::play::pilots;

/// The choice of the editor that is not a file.
pub const NEW: &str = "new";

const COLUMNS: usize = 4;
const CARD_W: i32 = 70;
const CARD_H: i32 = 50;
const GAP: i32 = 6;
const TOP: i32 = 34;
/// Above the strip with the details of the chosen circuit.
const BOTTOM: i32 = 148;
const ROWS: usize = ((BOTTOM - TOP + GAP) / (CARD_H + GAP)) as usize;
const LEFT: i32 = (W - COLUMNS as i32 * CARD_W - (COLUMNS as i32 - 1) * GAP) / 2;
const THUMB: (i32, i32) = (62, 18);

/// What the circuit is chosen for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    Play,
    /// A file, valid or not, or a new circuit.
    Edit,
    /// For the AI to learn it.
    Learn,
}

struct Card {
    /// `harbor`, `file:tracks/x.json`, `random`, `eval:7` or `new`.
    key: String,
    title: String,
    track: Option<Arc<Track>>,
    /// Why it cannot be chosen, and the same in two words for the card.
    error: Option<String>,
    badge: &'static str,
    thumbnail: Option<Surface>,
}

impl Card {
    fn new(key: impl Into<String>, title: impl Into<String>, track: Option<Arc<Track>>) -> Self {
        Self {
            key: key.into(),
            title: title.into(),
            thumbnail: track.as_deref().map(thumbnail),
            track,
            error: None,
            badge: "NO VÁLIDO",
        }
    }

    /// Mark a circuit that the AI cannot learn.
    fn refuse(&mut self) {
        if let Some(why) = self.track.as_deref().and_then(pilots::refusal) {
            self.error = Some(format!("{why}."));
            self.badge = if why == pilots::CROSSING_REFUSAL {
                "CON CRUCES"
            } else {
                "EVALUACIÓN"
            };
        }
    }
}

/// The centerline in small: dark edges, a light road and a chequered start.
fn thumbnail(track: &Track) -> Surface {
    let mut picture = Surface::clear(THUMB.0, THUMB.1);
    let axis = |i: usize| {
        let values = track.points.iter().map(move |point| point[i]);
        let low = values.clone().fold(f64::INFINITY, f64::min);
        let high = values.fold(f64::NEG_INFINITY, f64::max);
        ((low + high) / 2.0, (high - low).max(1e-6))
    };
    let ((cx, width), (cy, height)) = (axis(0), axis(1));
    let (w, h) = (f64::from(THUMB.0), f64::from(THUMB.1));
    let scale = ((w - 6.0) / width).min((h - 6.0) / height);
    // y points up in the world.
    let line: Vec<(f64, f64)> = track
        .points
        .iter()
        .map(|p| {
            let x = w / 2.0 + (p[0] - cx) * scale;
            let y = h / 2.0 - (p[1] - cy) * scale;
            (x.round_ties_even(), y.round_ties_even())
        })
        .collect();
    let (night, road) = (rgb(ui::NIGHT), rgb(ui::TEXT));
    // Dots round the joints between the segments.
    for (colour, width, radius) in [(night, 4, 2), (road, 2, 1)] {
        draw::lines(&mut picture, colour, true, &line, width);
        for &point in line.iter().step_by(4) {
            draw::circle(&mut picture, colour, point, radius);
        }
    }
    let (x, y) = (line[0].0 as i32 - 2, line[0].1 as i32 - 2);
    for dx in 0..2 {
        for dy in 0..2 {
            let ink = if (dx + dy) % 2 == 0 {
                rgb(ui::WHITE)
            } else {
                night
            };
            picture.fill_rect(Rect::new(x + dx * 2, y + dy * 2, 2, 2), ink);
        }
    }
    picture
}

/// How a file is named in the choices: relative to the folder of the program.
fn file_key(path: &Path, paths: &Paths) -> String {
    format!("file:{}", paths.shown(path))
}

/// The track of a choice, or why there is none.
pub fn resolve(choice: &str, paths: &Paths, random: &mut Rng) -> Result<Arc<Track>, String> {
    let unknown = || format!("No existe el circuito «{choice}».");
    if let Some(track) = showcase_track(choice) {
        return Ok(track);
    }
    if choice.starts_with("file:") || choice.to_lowercase().ends_with(".json") {
        let path = Path::new(choice.strip_prefix("file:").unwrap_or(choice));
        // Relative to the folder of the program, else to the current one.
        let inside = paths.root.join(path);
        let path = if inside.exists() { &inside } else { path };
        return load_track_file(path).map_err(|error| error.to_string());
    }
    if let Some(number) = choice.strip_prefix("eval:") {
        let index = number.parse::<usize>().ok().and_then(|n| n.checked_sub(1));
        return index.and_then(|i| eval_track(i).ok()).ok_or_else(unknown);
    }
    if let Some(rest) = choice.strip_prefix("random") {
        let seed = match rest.strip_prefix(':') {
            Some(seed) => seed.parse().map_err(|_| unknown())?,
            None => sample_train_seed(random),
        };
        return train_track(seed, &TrackParams::default()).map_err(|_| unknown());
    }
    Err(unknown())
}

/// The circuit after the one of a game: the next evaluation one, another random one or, among
/// those with a name of their own, the next that the game admits.
pub fn following(hub: &mut Hub, flow: &Flow) -> String {
    if flow.track.starts_with("random") {
        hub.random_seed = sample_train_seed(&mut hub.random);
        return format!("random:{}", hub.random_seed);
    }
    let number = flow.track.strip_prefix("eval:");
    let track = if let Some(number) = number.and_then(|n| n.parse::<usize>().ok()) {
        format!("eval:{}", number % EVAL_TRACKS + 1)
    } else {
        let purpose = if flow.entry.steps.contains(&Step::LearnTrack) {
            Purpose::Learn
        } else {
            Purpose::Play
        };
        // The page looks at what the game admits.
        hub.flow = Some(flow.clone());
        let mut keys: Vec<String> = TrackPage::new(hub, purpose)
            .cards
            .into_iter()
            .filter(|card| card.error.is_none())
            .map(|card| card.key)
            .filter(|key| key != "random" && !key.starts_with("eval:"))
            .collect();
        let at = keys.iter().position(|key| *key == flow.track);
        let next = at.map_or(0, |at| (at + 1) % keys.len());
        keys.swap_remove(next)
    };
    hub.settings.last_track.clone_from(&track);
    hub.save_settings();
    track
}

fn showcase_cards() -> impl Iterator<Item = Card> {
    SHOWCASE
        .iter()
        .map(|design| Card::new(design.key, design.name, showcase_track(design.key)))
}

/// One card per file of `tracks/`. The editor also opens a file whose circuit is not valid yet.
fn file_cards(paths: &Paths, editing: bool) -> Vec<Card> {
    let mut files: Vec<_> = std::fs::read_dir(paths.tracks())
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    files
        .into_iter()
        .map(|path| {
            let key = file_key(&path, paths);
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let mut card = match load_track_file(&path) {
                Ok(track) => Card::new(key, track.name.clone(), Some(track)),
                Err(error) => {
                    let mut card = Card::new(key, stem, None);
                    card.error = Some(error.to_string());
                    card
                }
            };
            if editing {
                match TrackSpec::load(&path) {
                    Ok(spec) => {
                        card.title = spec.name;
                        card.error = None;
                    }
                    Err(error) => card.error = Some(error.to_string()),
                }
            }
            card
        })
        .collect()
}

fn random_card(seed: u64) -> Card {
    let track = train_track(seed, &TrackParams::default()).ok();
    Card::new("random", "Aleatorio", track)
}

fn eval_card(index: usize) -> Card {
    let number = index + 1;
    Card::new(
        format!("eval:{number}"),
        format!("Evaluación {number}"),
        eval_track(index).ok(),
    )
}

pub struct TrackPage {
    purpose: Purpose,
    cards: Vec<Card>,
    selected: usize,
    /// First row of cards on screen.
    scroll: usize,
    opened_at: f64,
}

impl TrackPage {
    pub fn new(hub: &mut Hub, purpose: Purpose) -> Self {
        let editing = purpose == Purpose::Edit;
        let last = hub.settings.last_track.clone();
        let number = last.strip_prefix("eval:").and_then(|n| n.parse().ok());
        if let Some(number) = number.filter(|n| (1..=EVAL_TRACKS).contains(n)) {
            hub.eval = number - 1;
        }
        let mut cards: Vec<Card> = if editing {
            let mut cards = file_cards(&hub.paths, true);
            cards.push(Card::new(NEW, "Circuito nuevo", None));
            cards
        } else {
            let mut cards: Vec<Card> = showcase_cards().collect();
            cards.extend(file_cards(&hub.paths, false));
            cards.push(random_card(hub.random_seed));
            cards.push(eval_card(hub.eval));
            cards
        };
        if hub
            .flow
            .as_ref()
            .is_some_and(|flow| flow.entry.no_crossings)
        {
            cards.retain(|card| {
                card.track
                    .as_ref()
                    .is_some_and(|track| track.flat_crossings() == 0)
            });
        }
        if purpose == Purpose::Learn {
            cards.iter_mut().for_each(Card::refuse);
        }
        let learning = purpose == Purpose::Learn;
        let selected = cards
            .iter()
            .position(|card| !editing && card.key == last && !(learning && card.error.is_some()))
            .unwrap_or(0);
        Self {
            purpose,
            cards,
            selected,
            scroll: 0,
            opened_at: 0.0,
        }
    }

    fn editing(&self) -> bool {
        self.purpose == Purpose::Edit
    }

    fn rect(&self, index: usize) -> Option<Rect> {
        let (row, column) = (index / COLUMNS, (index % COLUMNS) as i32);
        let row = row.checked_sub(self.scroll).filter(|&row| row < ROWS)? as i32;
        Some(Rect::new(
            LEFT + column * (CARD_W + GAP),
            TOP + row * (CARD_H + GAP),
            CARD_W,
            CARD_H,
        ))
    }

    fn card_at(&self, pos: (i32, i32)) -> Option<usize> {
        (0..self.cards.len()).find(|&i| self.rect(i).is_some_and(|rect| rect.contains(pos)))
    }

    fn rows(&self) -> usize {
        self.cards.len().div_ceil(COLUMNS)
    }

    /// Scroll until the chosen card is on screen.
    fn reveal(&mut self) {
        let row = self.selected / COLUMNS;
        self.scroll = self.scroll.clamp((row + 1).saturating_sub(ROWS), row);
    }

    fn move_by(&mut self, dx: i32, dy: i32) {
        let count = self.cards.len();
        if count == 0 {
            return;
        }
        if dy != 0 {
            let target = self.selected as i32 + dy * COLUMNS as i32;
            if (0..count as i32).contains(&target) {
                self.selected = target as usize;
            } else if dy > 0 && self.selected / COLUMNS < (count - 1) / COLUMNS {
                self.selected = count - 1;
            }
        }
        if dx != 0 {
            self.selected = wrapped(self.selected, dx, count);
        }
        self.reveal();
    }

    /// Another random circuit, or the evaluation circuit `delta` further.
    fn change_card(&mut self, delta: i32, hub: &mut Hub) {
        let Some(card) = self.cards.get_mut(self.selected) else {
            return;
        };
        if card.key == "random" {
            hub.random_seed = sample_train_seed(&mut hub.random);
            *card = random_card(hub.random_seed);
        } else if card.key.starts_with("eval:") {
            hub.eval = wrapped(hub.eval, delta, EVAL_TRACKS);
            *card = eval_card(hub.eval);
            if self.purpose == Purpose::Learn {
                card.refuse();
            }
        }
    }

    fn confirm(&self, hub: &mut Hub) {
        let Some(card) = self.cards.get(self.selected) else {
            return;
        };
        if let Some(error) = card.error.as_ref().filter(|_| !self.editing()) {
            let title = if card.track.is_some() {
                "No disponible"
            } else {
                "Circuito no válido"
            };
            return hub.say(title, error.clone());
        }
        let value = if card.key == "random" {
            format!("random:{}", hub.random_seed)
        } else {
            card.key.clone()
        };
        if !self.editing() {
            hub.settings.last_track.clone_from(&card.key);
            hub.save_settings();
        }
        if let Some(flow) = &mut hub.flow {
            flow.track = value;
        }
        hub.nav = Some(Nav::Advance);
    }

    /// The buttons on the evaluation card that go to the previous and the next circuit.
    fn arrows(&self) -> Option<[Rect; 2]> {
        let card = self.cards.get(self.selected)?;
        let rect = self.rect(self.selected)?;
        card.key.starts_with("eval:").then(|| {
            // On both sides of the drawing.
            let y = rect.y + 8;
            [
                Rect::new(rect.x + 4, y, 9, 9),
                Rect::new(rect.right() - 13, y, 9, 9),
            ]
        })
    }

    fn hint(&self) -> String {
        let mut parts = vec!["↑↓←→ elegir", "Intro aceptar"];
        if !self.editing() {
            match self.cards.get(self.selected).map(|card| card.key.as_str()) {
                Some("random") => parts.push("R otro circuito"),
                Some(key) if key.starts_with("eval:") => parts.push("Re/Av Pág cambian"),
                _ => {}
            }
        }
        parts.push("Esc volver");
        parts.join(", ")
    }

    fn draw_card(&self, canvas: &mut Surface, index: usize, rect: Rect) {
        let card = &self.cards[index];
        let chosen = index == self.selected;
        let edge = if chosen { ui::YELLOW } else { ui::NIGHT };
        ui::plate_edged(canvas, rect, ui::SLATE, edge);
        if chosen {
            ui::frame(canvas, rect.inflated(-2, -2), ui::YELLOW);
        }
        let (x, y) = (rect.x + 4, rect.y + 3);
        let centre = (x + THUMB.0 / 2, y + THUMB.1 / 2);
        if let Some(picture) = &card.thumbnail {
            canvas.blit(picture, x, y);
        } else if card.key == NEW {
            Text::new("+")
                .ink(ui::YELLOW)
                .scale(2)
                .center()
                .draw(canvas, centre.0, centre.1 - 6);
        } else {
            ui::icon(canvas, ui::Icon::Cross, centre.0 - 2, centre.1 - 2, ui::RED);
        }
        // Two lines of the name; the strip below has the whole of it.
        let mut lines = ui::wrap(&card.title, rect.w - 8, 1);
        if lines.len() > 2 {
            let rest = ui::ellipsize(&lines[1..].join(" "), rect.w - 8);
            lines.truncate(1);
            lines.push(rest);
        }
        let ink = if chosen { ui::YELLOW } else { ui::TEXT };
        for (line, row) in lines.iter().zip(0..) {
            ui::text(canvas, line, x, rect.y + 23 + 9 * row, ink);
        }
        let foot = rect.bottom() - 9;
        match &card.track {
            _ if card.error.is_some() && !self.editing() => {
                ui::text(canvas, card.badge, x, foot, ui::RED);
            }
            Some(track) => {
                ui::text(canvas, &metres(track), x, foot, ui::STONE_LIGHT);
            }
            None => {
                ui::text(canvas, "EN BLANCO", x, foot, ui::STONE_LIGHT);
            }
        }
    }

    /// The whole name and the length of the chosen circuit, in a strip under the cards.
    fn draw_details(&self, canvas: &mut Surface) {
        let Some(card) = self.cards.get(self.selected) else {
            return;
        };
        let width = COLUMNS as i32 * (CARD_W + GAP) - GAP;
        let rect = Rect::new(LEFT, 152, width, 13);
        ui::plate(canvas, rect, ui::NAVY);
        let title = ui::ellipsize(&card.title, rect.w - 140);
        ui::text(canvas, &title, rect.x + 5, rect.y + 3, ui::YELLOW);
        let (note, ink) = match &card.track {
            _ if card.error.is_some() && !self.editing() => {
                let note = if card.track.is_some() {
                    "INTRO DICE POR QUÉ"
                } else {
                    "INTRO MUESTRA EL ERROR"
                };
                (note.to_owned(), ui::RED)
            }
            Some(track) => (metres(track), ui::TEXT),
            None => return,
        };
        Text::new(&note)
            .ink(ink)
            .right()
            .draw(canvas, rect.right() - 5, rect.y + 3);
    }
}

fn metres(track: &Track) -> String {
    format!("{} M", ui::fmt_count(track.length.round_ties_even() as u64))
}

impl Page for TrackPage {
    fn name(&self) -> &'static str {
        "track"
    }

    fn mark(&self) -> usize {
        self.selected
    }

    fn chosen(&self) -> Option<&str> {
        self.cards.get(self.selected).map(|card| card.key.as_str())
    }

    fn dim(&self) -> i32 {
        60
    }

    fn enter(&mut self, hub: &Hub) {
        self.opened_at = hub.t;
        self.reveal();
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        if key == Key::Escape {
            hub.nav = Some(Nav::Back);
        } else if let Some(dx) = horizontal(key) {
            self.move_by(dx, 0);
        } else if let Some(dy) = vertical(key) {
            self.move_by(0, dy);
        } else if matches!(key, Key::PageUp | Key::Char('r')) {
            self.change_card(1, hub);
        } else if key == Key::PageDown {
            self.change_card(-1, hub);
        } else if key.is_accept() {
            self.confirm(hub);
        }
    }

    fn motion(&mut self, pos: (i32, i32), _hub: &mut Hub) {
        if let Some(over) = self.card_at(pos) {
            self.selected = over;
        }
    }

    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        if let Some(arrows) = self.arrows() {
            for (rect, delta) in arrows.iter().zip([-1, 1]) {
                if rect.contains(pos) {
                    return self.change_card(delta, hub);
                }
            }
        }
        if let Some(over) = self.card_at(pos) {
            self.selected = over;
            self.confirm(hub);
        }
    }

    fn wheel(&mut self, away: bool, _hub: &mut Hub) {
        self.move_by(0, if away { -1 } else { 1 });
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        let title = match self.purpose {
            Purpose::Play => "ELIGE CIRCUITO",
            Purpose::Edit => "EDITAR CIRCUITO",
            Purpose::Learn => "¿QUÉ CIRCUITO APRENDE?",
        };
        heading(canvas, title, hub.t - self.opened_at);
        for index in 0..self.cards.len() {
            if let Some(rect) = self.rect(index) {
                self.draw_card(canvas, index, rect);
            }
        }
        if let Some(arrows) = self.arrows() {
            for (rect, icon) in arrows.into_iter().zip([ui::Icon::Left, ui::Icon::Right]) {
                ui::plate(canvas, rect, ui::YELLOW);
                ui::icon(canvas, icon, rect.x + 2, rect.y + 2, ui::NIGHT);
            }
        }
        self.draw_details(canvas);
        let rows = self.rows();
        if rows > ROWS {
            let height = ROWS as i32 * (CARD_H + GAP) - GAP;
            let x = LEFT + COLUMNS as i32 * (CARD_W + GAP) - 2;
            scroll_bar(canvas, (x, TOP, height), (self.scroll, ROWS, rows));
        }
        hint(canvas, &self.hint());
    }
}
