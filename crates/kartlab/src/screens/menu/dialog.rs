//! A box over everything: a message, a question or a choice between buttons.

use std::path::PathBuf;

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text};

use super::widgets::{W, button, horizontal, row_at, vertical, wrapped};
use crate::app::{Event, Key, MouseButton};

const MAX_W: i32 = 280;
const BUTTON_H: i32 = 13;
const MAX_LINES: usize = 9;

/// What an answer does.
#[derive(Clone, Debug)]
pub enum Act {
    StopAndExit,
    LeaveRunning,
    /// Train with this configuration file.
    Train(PathBuf),
}

enum Kind {
    /// Any key closes it.
    Message,
    /// Enter is yes, Esc is no.
    Question(Act),
    /// Buttons: what each one does, if anything.
    Choice(Vec<(&'static str, Option<Act>)>),
}

pub struct Dialog {
    title: String,
    text: String,
    kind: Kind,
    footer: &'static str,
    selected: usize,
    frame: Rect,
    lines: Vec<String>,
    buttons: Vec<Rect>,
}

impl Dialog {
    pub fn message(title: &str, text: &str) -> Self {
        Self::new(title, text, Kind::Message, "Pulsa una tecla")
    }

    pub fn question(title: &str, text: &str, yes: Act) -> Self {
        Self::new(title, text, Kind::Question(yes), "Intro sí, Esc no")
    }

    pub fn choice(title: &str, text: &str, choices: &[(&'static str, Option<Act>)]) -> Self {
        let footer = "←→ elegir, Intro aceptar, Esc cancelar";
        Self::new(title, text, Kind::Choice(choices.to_vec()), footer)
    }

    fn new(title: &str, text: &str, kind: Kind, footer: &'static str) -> Self {
        let labels: Vec<&str> = match &kind {
            Kind::Choice(choices) => choices.iter().map(|choice| choice.0).collect(),
            _ => Vec::new(),
        };
        let gaps = 4 * labels.len().saturating_sub(1) as i32;
        let buttons_w: i32 = labels.iter().map(|l| ui::measure(l) + 16).sum::<i32>() + gaps;
        let longest = text
            .split('\n')
            .chain([title, footer])
            .map(ui::measure)
            .max()
            .unwrap_or(0);
        let width = (longest + 16).max(150).max(buttons_w + 16).min(MAX_W);
        let mut lines = ui::wrap(text, width - 16, 1);
        lines.truncate(MAX_LINES);
        let body = lines.len() as i32 * ui::LINE;
        let row = if labels.is_empty() { 0 } else { BUTTON_H + 6 };
        let height = 15 + 4 + body + row + 4 + 9 + 4;
        let frame = Rect::new(W / 2 - width / 2, 90 - height / 2, width, height);
        let mut x = frame.x + 8;
        let y = frame.y + 15 + 4 + body + 3;
        let buttons = labels
            .iter()
            .map(|label| {
                let rect = Rect::new(x, y, ui::measure(label) + 16, BUTTON_H);
                x = rect.right() + 4;
                rect
            })
            .collect();
        Self {
            title: title.to_owned(),
            text: text.to_owned(),
            kind,
            footer,
            selected: 0,
            frame,
            lines,
            buttons,
        }
    }

    /// The title and the text.
    pub fn said(&self) -> (&str, &str) {
        (&self.title, &self.text)
    }

    /// Which of its buttons is marked.
    pub fn mark(&self) -> usize {
        self.selected
    }

    /// `Some` when the box closes, with what there is to do.
    pub fn event(&mut self, event: &Event) -> Option<Option<Act>> {
        match *event {
            Event::KeyDown(key) => self.key(key),
            Event::MouseDown(pos, MouseButton::Left) => match &self.kind {
                Kind::Message => Some(None),
                Kind::Question(_) => None,
                Kind::Choice(choices) => Some(choices[row_at(&self.buttons, pos)?].1.clone()),
            },
            Event::MouseMove(pos) => {
                if let Some(over) = row_at(&self.buttons, pos) {
                    self.selected = over;
                }
                None
            }
            _ => None,
        }
    }

    fn key(&mut self, key: Key) -> Option<Option<Act>> {
        // Holding a modifier or a lock key is not an answer.
        if key.is_modifier() || key == Key::Other {
            return None;
        }
        match &self.kind {
            Kind::Message => Some(None),
            Kind::Question(yes) if key.is_accept() => Some(Some(yes.clone())),
            Kind::Question(_) => (key == Key::Escape).then_some(None),
            Kind::Choice(choices) => {
                let tab = (key == Key::Tab).then_some(1);
                if let Some(delta) = horizontal(key).or_else(|| vertical(key)).or(tab) {
                    self.selected = wrapped(self.selected, delta, choices.len());
                    None
                } else if key.is_accept() {
                    Some(choices[self.selected].1.clone())
                } else {
                    (key == Key::Escape).then_some(None)
                }
            }
        }
    }

    pub fn draw(&self, canvas: &mut Surface) {
        ui::dither(canvas, canvas.rect(), 3, ui::NIGHT);
        let frame = self.frame;
        ui::plate(canvas, frame, ui::SLATE);
        ui::plate(canvas, Rect::new(frame.x, frame.y, frame.w, 15), ui::NAVY);
        let title = ui::ellipsize(&self.title, frame.w - 16);
        ui::text(canvas, &title, frame.x + 8, frame.y + 4, ui::YELLOW);
        for (line, row) in self.lines.iter().zip(0..) {
            let y = frame.y + 15 + 4 + row * ui::LINE + 2;
            ui::text(canvas, line, frame.x + 8, y, ui::TEXT);
        }
        if let Kind::Choice(choices) = &self.kind {
            for (i, (rect, choice)) in self.buttons.iter().zip(choices).enumerate() {
                button(canvas, *rect, choice.0, false, i == self.selected);
            }
        }
        Text::new(self.footer)
            .ink(ui::STONE_LIGHT)
            .draw(canvas, frame.x + 8, frame.bottom() - 11);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_box_and_its_buttons_fit_the_canvas_whatever_the_text() {
        let canvas = Rect::new(0, 0, W, kart_render::CANVAS_H);
        let title = "Un entrenamiento en marcha con un título muy largo para probar el recorte";
        let text = "Una frase larga que se parte en varias líneas. ".repeat(12);
        let choices = [
            ("Parar y salir", None),
            ("Dejar corriendo", None),
            ("Cancelar", None),
        ];
        for dialog in [
            Dialog::message(title, &text),
            Dialog::choice(title, &text, &choices),
        ] {
            let frame = dialog.frame;
            assert_eq!(canvas.clip(&frame), frame);
            assert!(dialog.buttons.iter().all(|b| frame.clip(b) == *b));
        }
    }
}
