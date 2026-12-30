//! "Elige circuito": cards with the name, a small drawing and the record of each circuit, and
//! under them what is known of the chosen one. The same page picks what the editor opens.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kart_core::rng::Rng;
use kart_core::timetrial::RecordStore;
use kart_core::track::{Track, TrackParams};
use kart_core::trackcheck::probe_centerline;
use kart_core::trackfile::{TrackSpec, build_track, load_track_file};
use kart_core::tracksets::{
    EVAL_TRACKS, SHOWCASE, eval_track, sample_train_seed, showcase_track, train_track,
};
use kart_render::draw;
use kart_render::palette::{Ink, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, fmt_clock};
use kart_train::run::RunPaths;

use super::entries::{Flow, Step};
use super::hub::{Hub, Nav};
use super::widgets::{
    Page, W, heading, hint, horizontal, medal_ink, scroll_bar, vertical, wrapped,
};
use crate::app::Key;
use crate::editor::files;
use crate::panels::goals;
use crate::paths::Paths;
use crate::play::aitimes::Answer;
use crate::play::goals::{Done, Goal};
use crate::play::pilots;
use crate::play::rival::Medal;

/// The choice of the editor that is not a file.
pub const NEW: &str = "new";

const COLUMNS: usize = 4;
const CARD_W: i32 = 70;
const CARD_H: i32 = 50;
const GAP: i32 = 6;
const TOP: i32 = 34;
/// The strip with the details of the chosen circuit, under the cards.
const DETAILS_Y: i32 = 143;
const BOTTOM: i32 = DETAILS_Y - 3;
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
    /// Why it cannot be chosen.
    error: Option<String>,
    /// What the card says at the bottom instead of its length or its record.
    badge: Option<(&'static str, Ink)>,
    thumbnail: Option<Surface>,
    /// The best lap of the player (s).
    record: Option<f64>,
    /// What else they have done on it.
    done: Done,
    /// The question about it in [`Hub::ai_times`]; `None` if there is no AI to drive it.
    asked: Option<usize>,
}

impl Card {
    fn new(key: impl Into<String>, title: impl Into<String>, track: Option<Arc<Track>>) -> Self {
        Self {
            key: key.into(),
            title: title.into(),
            thumbnail: track.as_deref().map(|track| thumbnail(&track.points)),
            badge: track.is_none().then_some(("NO VÁLIDO", ui::RED)),
            track,
            error: None,
            record: None,
            done: Done::default(),
            asked: None,
        }
    }

    /// Look for what is known of it: the record of the player and what the AI does on it.
    /// `usual` is the AI that races on any circuit.
    fn study(&mut self, purpose: Purpose, usual: Option<&RunPaths>, hub: &mut Hub) {
        let Some(track) = self.track.clone().filter(|_| purpose != Purpose::Edit) else {
            return;
        };
        let store = RecordStore::new(hub.paths.records());
        let track = store.with_record_line(track);
        if purpose == Purpose::Play {
            let record = store.load(&track).ok().flatten();
            self.record = record.map(|record| record.lap_time);
            self.done = Done::load(&hub.paths, &track);
        }
        self.asked = hub.ai_times.ask(&hub.paths, &track, usual);
    }

    /// Mark a circuit that the AI cannot learn.
    fn refuse(&mut self) {
        if let Some(why) = self.track.as_deref().and_then(pilots::refusal) {
            self.error = Some(format!("{why}."));
            let badge = if why == pilots::CROSSING_REFUSAL {
                "CON CRUCES"
            } else {
                "EVALUACIÓN"
            };
            self.badge = Some((badge, ui::RED));
        }
    }
}

/// A centerline in small: dark edges, a light road and a chequered start.
fn thumbnail(points: &[[f64; 2]]) -> Surface {
    let mut picture = Surface::clear(THUMB.0, THUMB.1);
    let axis = |i: usize| {
        let values = points.iter().map(move |point| point[i]);
        let low = values.clone().fold(f64::INFINITY, f64::min);
        let high = values.fold(f64::NEG_INFINITY, f64::max);
        ((low + high) / 2.0, (high - low).max(1e-6))
    };
    let ((cx, width), (cy, height)) = (axis(0), axis(1));
    let (w, h) = (f64::from(THUMB.0), f64::from(THUMB.1));
    let scale = ((w - 6.0) / width).min((h - 6.0) / height);
    // y points up in the world.
    let line: Vec<(f64, f64)> = points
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
        let no_crossings = flow.entry.no_crossings;
        let mut keys: Vec<String> = cards(hub, purpose, no_crossings)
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

/// The circuit files in a folder, in alphabetical order.
fn files_in(folder: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    files
}

/// The name of a file whose circuit has none to show.
fn stem(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default();
    stem.to_string_lossy().into_owned()
}

/// One card per file of `tracks/`.
fn file_cards(paths: &Paths) -> impl Iterator<Item = Card> {
    files_in(&paths.tracks()).into_iter().map(|path| {
        let key = file_key(&path, paths);
        match load_track_file(&path) {
            Ok(track) => Card::new(key, track.name.clone(), Some(track)),
            Err(error) => Card {
                error: Some(error.to_string()),
                ..Card::new(key, stem(&path), None)
            },
        }
    })
}

/// What the editor can open: the files of `tracks/`, valid or not. A circuit left half way is
/// seen as its draft, and the drafts of no circuit go at the end.
fn design_cards(paths: &Paths) -> impl Iterator<Item = Card> {
    let mut designs = files_in(&paths.tracks());
    for draft in files_in(&paths.tracks().join(files::DRAFTS)) {
        let circuit = files::circuit_of(&draft);
        match designs
            .iter()
            .position(|file| Some(file) == circuit.as_ref())
        {
            Some(at) => designs[at] = draft,
            None => designs.push(draft),
        }
    }
    designs.into_iter().map(|path| {
        let key = file_key(&path, paths);
        let Ok(spec) = TrackSpec::load(&path) else {
            return Card::new(key, stem(&path), None); // the editor says what is wrong with it
        };
        let mut card = Card::new(key, spec.name.clone(), build_track(&spec).ok());
        card.thumbnail.get_or_insert_with(|| {
            // Without a road, its corners give an idea.
            let corners = || spec.corners.iter().map(|&[x, y, _]| [x, y]).collect();
            thumbnail(&probe_centerline(&spec).unwrap_or_else(corners))
        });
        if files::circuit_of(&path).is_some() {
            card.badge = Some(("BORRADOR", ui::ORANGE));
        }
        card
    })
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

/// Everything that can be chosen, in order.
fn cards(hub: &Hub, purpose: Purpose, no_crossings: bool) -> Vec<Card> {
    if purpose == Purpose::Edit {
        let new = Card {
            badge: Some(("EN BLANCO", ui::STONE_LIGHT)),
            ..Card::new(NEW, "Circuito nuevo", None)
        };
        return design_cards(&hub.paths).chain([new]).collect();
    }
    let mut cards: Vec<Card> = showcase_cards().collect();
    cards.extend(file_cards(&hub.paths));
    cards.push(random_card(hub.random_seed));
    cards.push(eval_card(hub.eval));
    if no_crossings {
        cards.retain(|card| {
            card.track
                .as_ref()
                .is_some_and(|track| track.flat_crossings() == 0)
        });
    }
    if purpose == Purpose::Learn {
        cards.iter_mut().for_each(Card::refuse);
    }
    cards
}

pub struct TrackPage {
    purpose: Purpose,
    cards: Vec<Card>,
    /// The AI that races on any circuit.
    usual: Option<RunPaths>,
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
        let flow = hub.flow.as_ref();
        let no_crossings = flow.is_some_and(|flow| flow.entry.no_crossings);
        let mut cards = cards(hub, purpose, no_crossings);
        let usual = if editing { None } else { hub.opponent() };
        for card in &mut cards {
            card.study(purpose, usual.as_ref(), hub);
        }
        let learning = purpose == Purpose::Learn;
        let selected = cards
            .iter()
            .position(|card| !editing && card.key == last && !(learning && card.error.is_some()))
            .unwrap_or(0);
        Self {
            purpose,
            cards,
            usual,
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
        } else {
            return;
        }
        card.study(self.purpose, self.usual.as_ref(), hub);
    }

    fn confirm(&self, hub: &mut Hub) {
        let Some(card) = self.cards.get(self.selected) else {
            return;
        };
        if let Some(error) = &card.error {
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

    fn draw_card(&self, canvas: &mut Surface, index: usize, rect: Rect, ai: Option<Answer>) {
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
        let foot = rect.bottom() - 10;
        if let Some((badge, ink)) = card.badge {
            ui::text(canvas, badge, x, foot, ink);
        } else if let Some(track) = &card.track {
            match card.record {
                Some(lap) => ui::text(canvas, &fmt_clock(Some(lap)), x, foot, ui::TEXT),
                None => ui::text(canvas, &metres(track), x, foot, ui::STONE_LIGHT),
            };
            let right = rect.right() - 4;
            if matches!(ai, Some(Answer::Lap { .. })) {
                let x = right - ui::measure("IA");
                ui::text(canvas, "IA", x, foot, ui::CYAN);
            }
            if let Some(medal) = card.medal(ai) {
                let x = right - ui::measure("IA") - 10;
                let ink = medal_ink(medal);
                ui::icon_outlined(canvas, ui::Icon::Dot, x, foot + 1, ink, ui::NIGHT);
            }
            if self.purpose == Purpose::Play {
                goals::pips(canvas, &card.goals(ai), right, rect.y + 4);
            }
        }
    }

    /// The chosen circuit, in a strip under the cards: its whole name and its length and, below,
    /// the record of the player and that of the AI.
    fn draw_details(&self, canvas: &mut Surface, ai: Option<Answer>) {
        let Some(card) = self.cards.get(self.selected) else {
            return;
        };
        let width = COLUMNS as i32 * (CARD_W + GAP) - GAP;
        let height = if self.editing() { 13 } else { 22 };
        let rect = Rect::new(LEFT, DETAILS_Y, width, height);
        ui::plate(canvas, rect, ui::NAVY);
        let title = ui::ellipsize(&card.title, rect.w - 140);
        let x = rect.x + 5;
        let mut end = x + ui::text(canvas, &title, x, rect.y + 3, ui::YELLOW);
        if card.key.starts_with("eval:") && card.error.is_none() {
            let unseen = "La IA nunca lo ha practicado";
            end += 6 + ui::text(canvas, unseen, end + 6, rect.y + 3, ui::STONE_LIGHT);
        }
        let below = rect.y + 12;
        if self.purpose == Purpose::Play && card.error.is_none() {
            let (record, ink) = match (card.record, card.medal(ai)) {
                (None, _) => ("Sin récord".to_owned(), ui::STONE_LIGHT),
                (lap, None) => (format!("Tu récord: {}", fmt_clock(lap)), ui::TEXT),
                (lap, Some(medal)) => {
                    let name = medal.name().to_lowercase();
                    let record = format!("Tu récord: {}, {name}", fmt_clock(lap));
                    (record, medal_ink(medal))
                }
            };
            ui::text(canvas, &record, x, below, ink);
        }
        let known = match ai.filter(|_| card.error.is_none()) {
            Some(Answer::Lap { time, .. }) => {
                (format!("La IA: {}", fmt_clock(Some(time))), ui::CYAN)
            }
            Some(Answer::Lost(_)) => ("La IA no lo sabe".to_owned(), ui::STONE_LIGHT),
            Some(Answer::Pending) => ("La IA: …".to_owned(), ui::STONE_LIGHT),
            None => (String::new(), ui::TEXT),
        };
        Text::new(&known.0)
            .ink(known.1)
            .right()
            .draw(canvas, rect.right() - 5, below);
        let (note, ink) = match &card.track {
            _ if card.error.is_some() => {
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
        let right = rect.right() - 5;
        Text::new(&note)
            .ink(ink)
            .right()
            .draw(canvas, right, rect.y + 3);
        if self.purpose == Purpose::Play && card.error.is_none() {
            let list = card.goals(ai);
            let left = right - ui::measure(&note) - 12 - goals::width(&list);
            // The marks of the card are enough when there is no room for the names.
            if left >= end + 8 {
                goals::row(canvas, &list, left, rect.y + 3);
            }
        }
    }
}

impl Card {
    /// The medal of the record, against the lap of the AI.
    fn medal(&self, ai: Option<Answer>) -> Option<Medal> {
        match ai? {
            Answer::Lap { time, .. } => Medal::of(self.record?, time),
            Answer::Pending | Answer::Lost(_) => None,
        }
    }

    /// The goals of the circuit, for the player that drives it. While the AI drives, those that
    /// there usually are.
    fn goals(&self, ai: Option<Answer>) -> Vec<Goal> {
        let gold = self.medal(ai) == Some(Medal::Gold);
        match ai {
            Some(Answer::Lap { turbos, .. }) => self.done.list(Some(gold), turbos),
            Some(Answer::Pending) => self.done.list(Some(false), true),
            Some(Answer::Lost(_)) | None => self.done.list(None, false),
        }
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
        if hub.waits {
            hub.ai_times.wait();
        }
        let mut ai = |card: &Card| card.asked.map(|index| hub.ai_times.answer(index));
        for (index, card) in self.cards.iter().enumerate() {
            if let Some(rect) = self.rect(index) {
                self.draw_card(canvas, index, rect, ai(card));
            }
        }
        let chosen = self.cards.get(self.selected).and_then(&mut ai);
        if let Some(arrows) = self.arrows() {
            for (rect, icon) in arrows.into_iter().zip([ui::Icon::Left, ui::Icon::Right]) {
                ui::plate(canvas, rect, ui::YELLOW);
                ui::icon(canvas, icon, rect.x + 2, rect.y + 2, ui::NIGHT);
            }
        }
        self.draw_details(canvas, chosen);
        let rows = self.rows();
        if rows > ROWS {
            let height = ROWS as i32 * (CARD_H + GAP) - GAP;
            let x = LEFT + COLUMNS as i32 * (CARD_W + GAP) - 2;
            scroll_bar(canvas, (x, TOP, height), (self.scroll, ROWS, rows));
        }
        hint(canvas, &self.hint());
    }
}
