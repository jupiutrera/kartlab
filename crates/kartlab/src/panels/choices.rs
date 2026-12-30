//! What the player can do when a game stops: the menu over a paused game, in a column, and the
//! buttons under the results, in a row.

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

use super::overlays::dim;
use super::widgets::{button, hint, horizontal, row_at, vertical, wrapped};
use crate::app::{Event, Key, MouseButton};
use crate::sound::{Cue, Sound};

const BUTTON_H: i32 = 14;
const GAP: i32 = 4;
/// Width of the menu over a paused game.
const PAUSE_W: i32 = 124;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// While the game is paused.
    Resume,
    Restart,
    Settings,
    OtherTrack,
    Quit,
    /// Once it is over.
    Repeat,
    Compare,
    NextTrack,
    /// The options of the race: rivals, laps...
    Rules,
    Menu,
}

impl Choice {
    pub fn label(self) -> &'static str {
        match self {
            Self::Resume => "Seguir",
            Self::Restart => "Reiniciar",
            Self::Settings | Self::Rules => "Opciones",
            Self::OtherTrack => "Otro circuito",
            Self::Quit => "Salir",
            Self::Repeat => "Repetir",
            Self::Compare => "Comparar",
            Self::NextTrack => "Siguiente",
            Self::Menu => "Menú",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Choices {
    items: Vec<Choice>,
    selected: usize,
    /// Space accepts too. Not under the results, where the player may still be drifting with it.
    space: bool,
    /// Where each one was drawn.
    rects: Vec<Rect>,
}

impl Choices {
    /// The menu over a paused game: with `settings` if they can be changed from it, and with
    /// `tracks` if whoever opened the game can open it on another circuit.
    pub fn paused(settings: bool, tracks: bool) -> Self {
        let items = [
            Some(Choice::Resume),
            Some(Choice::Restart),
            settings.then_some(Choice::Settings),
            tracks.then_some(Choice::OtherTrack),
            Some(Choice::Quit),
        ];
        Self::new(items.into_iter().flatten().collect(), true)
    }

    /// The buttons under the results.
    pub fn over(items: Vec<Choice>) -> Self {
        Self::new(items, false)
    }

    fn new(items: Vec<Choice>, space: bool) -> Self {
        Self {
            items,
            selected: 0,
            space,
            rects: Vec::new(),
        }
    }

    pub fn items(&self) -> &[Choice] {
        &self.items
    }

    pub fn selected(&self) -> Choice {
        self.items[self.selected]
    }

    /// Follow the keys and the mouse. What the player has chosen, if this was it.
    pub fn event(&mut self, event: &Event, sound: &mut Sound) -> Option<Choice> {
        let before = self.selected;
        let mut done = false;
        match *event {
            Event::KeyDown(Key::Enter) => done = true,
            Event::KeyDown(Key::Space) => done = self.space,
            Event::KeyDown(key) => {
                if let Some(delta) = vertical(key).or(horizontal(key)) {
                    self.selected = wrapped(self.selected, delta, self.items.len());
                }
            }
            Event::MouseMove(pos) => {
                self.selected = row_at(&self.rects, pos).unwrap_or(self.selected);
            }
            Event::MouseDown(pos, MouseButton::Left) => {
                if let Some(over) = row_at(&self.rects, pos) {
                    self.selected = over;
                    done = true;
                }
            }
            _ => {}
        }
        if done {
            sound.play(match self.selected() {
                Choice::Quit | Choice::Menu => Cue::Back,
                _ => Cue::Accept,
            });
            return Some(self.selected());
        }
        if self.selected != before {
            sound.play(Cue::Move);
        }
        None
    }

    /// The width of the buttons in a row, and their height.
    pub fn row_size(&self) -> (i32, i32) {
        let buttons = self.items.iter().map(|item| ui::measure(item.label()) + 12);
        let gaps = GAP * (self.items.len() as i32 - 1);
        (buttons.sum::<i32>() + gaps, BUTTON_H)
    }

    /// The buttons in a row, with the top left corner of the first one at `(x, y)`.
    pub fn draw_row(&mut self, canvas: &mut Surface, mut x: i32, y: i32) {
        self.rects.clear();
        for item in &self.items {
            let w = ui::measure(item.label()) + 12;
            self.rects.push(Rect::new(x, y, w, BUTTON_H));
            x += w + GAP;
        }
        self.draw_buttons(canvas);
    }

    /// The menu in the middle of a paused game, which goes dark behind it. `track` is the circuit.
    pub fn draw_paused(&mut self, canvas: &mut Surface, track: &str) {
        dim(canvas, 0.5);
        let count = self.items.len() as i32;
        let head = 38;
        let h = head + count * (BUTTON_H + GAP) - GAP + 8;
        let (x, y) = ((CANVAS_W - PAUSE_W) / 2, (CANVAS_H - h) / 2);
        ui::plate(canvas, Rect::new(x, y, PAUSE_W, h), ui::NAVY);
        canvas.fill_rect(Rect::new(x + 1, y + 1, PAUSE_W - 2, 2), rgb(ui::YELLOW));
        Text::new("PAUSA")
            .ink(ui::WHITE)
            .scale(2)
            .center()
            .draw(canvas, CANVAS_W / 2, y + 8);
        Text::new(&ui::ellipsize(track, PAUSE_W - 16))
            .ink(ui::STONE_LIGHT)
            .center()
            .draw(canvas, CANVAS_W / 2, y + 26);
        self.rects = (0..count)
            .map(|k| {
                let top = y + head + k * (BUTTON_H + GAP);
                Rect::new(x + 8, top, PAUSE_W - 16, BUTTON_H)
            })
            .collect();
        self.draw_buttons(canvas);
        hint(canvas, "↑↓ elegir, Intro aceptar, H ayuda");
    }

    fn draw_buttons(&self, canvas: &mut Surface) {
        for (k, (item, &rect)) in self.items.iter().zip(&self.rects).enumerate() {
            button(canvas, rect, item.label(), false, k == self.selected);
        }
    }
}
