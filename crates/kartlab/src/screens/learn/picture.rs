//! The picture: the whole circuit from above with the attempts drawn on it, a header with how
//! far it gets, and a strip with where the training is.

use kart_render::draw;
use kart_render::palette::{Ink, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, Text};
use kart_render::{CANVAS_H, CANVAS_W};

use super::{ATTEMPT_SECONDS, HOLD_SECONDS, LearnScreen, Stage, fastest};
use crate::panels::map::hints;
use crate::play::drivers::format_steps;
use crate::play::pilots::{Attempt, Outcome};

/// While it waits for the next attempt, the dot drives the last one in this long (s).
const REPLAY_SECONDS: f64 = 4.0;
const HEADER: i32 = 31;
/// Top of the second row of the header.
const SECOND: i32 = 21;
/// The strip with the attempts, above the keys.
const STRIP: i32 = 155;
/// Where the circuit fits.
pub(super) const FIELD: Rect = Rect::new(6, 35, CANVAS_W - 12, 116);

/// Ink of an attempt, fresh and once it is old: red, orange, yellow, green and white in the
/// order they were driven.
const TONES: [(Ink, Ink); 5] = [(15, 10), (16, 20), (18, 25), (32, 30), (9, 7)];

/// Where the best lap is driven drifting: the colour of the sparks.
const DRIFT: Ink = ui::ORANGE;

fn tone(index: usize, total: usize) -> (Ink, Ink) {
    TONES[(index * TONES.len() / total.max(1)).min(TONES.len() - 1)]
}

/// Where the buttons of a box go, one under the other.
pub(super) fn buttons(count: usize) -> impl Iterator<Item = Rect> {
    let top = 90 - (count as i32 * 14) / 2 + 10;
    (0..count as i32).map(move |i| Rect::new(CANVAS_W / 2 - 62, top + 14 * i, 124, 13))
}

/// A box over the map with a question and its buttons.
fn dialog(canvas: &mut Surface, title: &str, about: Option<&str>, labels: &[&str], chosen: usize) {
    let first = buttons(labels.len()).next().unwrap_or_default();
    let top = first.y - if about.is_some() { 35 } else { 25 };
    let width = (Text::new(title).scale(2).width() + 24).max(148);
    let height = first.y + 14 * labels.len() as i32 + 5 - top;
    let rect = Rect::new((CANVAS_W - width) / 2, top, width, height);
    let veil = canvas.rect();
    ui::dither(canvas, veil, 2, ui::NIGHT);
    ui::plate(canvas, rect, ui::NAVY);
    canvas.fill_rect(
        Rect::new(rect.x + 1, rect.y + 1, rect.w - 2, 2),
        rgb(ui::YELLOW),
    );
    Text::new(title)
        .ink(ui::WHITE)
        .scale(2)
        .center()
        .draw(canvas, CANVAS_W / 2, rect.y + 8);
    if let Some(about) = about {
        Text::new(&ui::ellipsize(about, width - 16))
            .ink(ui::STONE_LIGHT)
            .center()
            .draw(canvas, CANVAS_W / 2, rect.y + 25);
    }
    for (i, (label, at)) in labels.iter().zip(buttons(labels.len())).enumerate() {
        let on = i == chosen;
        ui::plate(canvas, at, if on { ui::NAVY_LIGHT } else { ui::SLATE });
        if on {
            ui::frame(canvas, at, ui::YELLOW);
            ui::icon(canvas, Icon::Right, at.x + 4, at.y + 4, ui::YELLOW);
        }
        Text::new(label)
            .ink(if on { ui::YELLOW } else { ui::TEXT })
            .center()
            .draw(canvas, CANVAS_W / 2, at.y + 3);
    }
}

/// `Llega al 63 %`: whole percents, and never 100 % without the lap.
fn reach_text(reached: f64) -> String {
    let percent = (reached * 100.0).floor().clamp(0.0, 99.0) as u32;
    format!("Llega al {percent} %")
}

/// What the reference model did here.
fn before_text(before: &Attempt) -> String {
    let percent = (before.reached * 100.0).floor().clamp(0.0, 99.0) as u32;
    match before.outcome {
        Outcome::Lap(lap) => format!("Antes: vuelta {}", ui::fmt_clock(Some(lap))),
        Outcome::OffTrack => format!("Antes: se sale al {percent} %"),
        Outcome::Stuck => format!("Antes: se para al {percent} %"),
    }
}

impl LearnScreen {
    pub(super) fn paint(&self, canvas: &mut Surface, now: f64) {
        if self.stage == Stage::Failed {
            self.paint_failure(canvas);
            return;
        }
        canvas.blit(&self.map.background, 0, 0);
        match self.stage {
            Stage::Known => {
                let name = Some(self.options.circuit.track.name.as_str());
                dialog(
                    canvas,
                    "Ya sabe este circuito",
                    name,
                    self.buttons(),
                    self.choice,
                );
                return;
            }
            Stage::Learning => self.paint_learning(canvas, now),
            Stage::Over { learned } => self.paint_over(canvas, learned),
            Stage::Failed => {}
        }
        if let Some(chosen) = self.stopping {
            dialog(canvas, "¿Dejar de aprender?", None, self.buttons(), chosen);
        }
    }

    /// The bar on top, with the title and the circuit under it.
    fn paint_header(&self, canvas: &mut Surface, title: &str, colour: Ink) {
        canvas.fill_rect(Rect::new(0, 0, CANVAS_W, HEADER), rgb(ui::NAVY));
        ui::hline(canvas, 0, HEADER, CANVAS_W, ui::NIGHT);
        Text::new(title)
            .ink(colour)
            .scale(2)
            .shadow(ui::NIGHT)
            .draw(canvas, 5, 3);
    }

    fn paint_name(&self, canvas: &mut Surface, room: i32) {
        let name = ui::ellipsize(&self.options.circuit.track.name, room);
        ui::text(canvas, &name, 5, SECOND, ui::STONE_LIGHT);
    }

    /// The reference on the second row, next to a first lap or to the `best` of several;
    /// returns the width it took.
    fn paint_before(&self, canvas: &mut Surface, best: bool) -> i32 {
        let Some((first, fastest)) = &self.before else {
            return 0;
        };
        let text = match fastest.filter(|_| best) {
            Some(lap) => format!("Antes: vuelta {}", ui::fmt_clock(Some(lap))),
            None => before_text(first),
        };
        Text::new(&text)
            .ink(ui::STONE_LIGHT)
            .right()
            .draw(canvas, CANVAS_W - 5, SECOND)
    }

    fn paint_hero(&self, canvas: &mut Surface, text: &str, colour: Ink) {
        Text::new(text)
            .ink(colour)
            .scale(2)
            .shadow(ui::NIGHT)
            .right()
            .tabular()
            .draw(canvas, CANVAS_W - 5, 3);
    }

    /// The first `count` points of an attempt, on screen.
    fn line(&self, attempt: &Attempt, count: usize) -> Vec<(f64, f64)> {
        let track = &self.options.circuit.track;
        let path = attempt.path.iter().take(count);
        path.map(|p| self.map.on_road(track, p.s, p.lateral))
            .collect()
    }

    /// An attempt in its old tone, with its cross if it left the road.
    fn paint_old(&self, canvas: &mut Surface, index: usize) {
        let attempt = &self.attempts[index];
        let (_, muted) = tone(index, self.planned.len());
        let line = self.line(attempt, attempt.path.len());
        draw::lines(canvas, rgb(muted), false, &line, 1);
    }

    fn paint_cross(&self, canvas: &mut Surface, attempt: &Attempt, colour: Ink) {
        let (Outcome::OffTrack, Some(end)) = (attempt.outcome, attempt.path.last()) else {
            return;
        };
        let (x, y) = self
            .map
            .on_road(&self.options.circuit.track, end.s, end.lateral);
        let (x, y) = (x.round_ties_even() as i32, y.round_ties_even() as i32);
        ui::icon_outlined(canvas, Icon::Cross, x - 2, y - 2, colour, ui::NIGHT);
    }

    /// The path of an attempt up to `count` points, thick, with a dot at its head. While the
    /// next attempt is not ready, the dot drives this one again and again.
    fn paint_fresh(&self, canvas: &mut Surface, attempt: &Attempt, count: usize, colour: Ink) {
        let line = self.line(attempt, count);
        draw::lines(canvas, rgb(colour), false, &line, 2);
        let waited = (self.age - ATTEMPT_SECONDS - HOLD_SECONDS).max(0.0);
        let head = match (waited / REPLAY_SECONDS * line.len() as f64) as usize {
            0 => line.len().saturating_sub(1),
            driven => driven % line.len().max(1),
        };
        if let Some(&(x, y)) = line.get(head) {
            let (x, y) = (x.round_ties_even() as i32, y.round_ties_even() as i32);
            ui::icon_outlined(canvas, Icon::Dot, x - 2, y - 2, ui::WHITE, ui::NIGHT);
        }
    }

    fn paint_learning(&self, canvas: &mut Surface, now: f64) {
        self.paint_header(canvas, "APRENDIENDO", ui::YELLOW);
        let taken = self.paint_before(canvas, false);
        self.paint_name(canvas, CANVAS_W - 20 - taken);
        let total = self.planned.len();
        if let Some(attempt) = self.attempts.get(self.shown) {
            for index in 0..self.shown {
                self.paint_old(canvas, index);
            }
            for index in 0..self.shown {
                let (_, muted) = tone(index, total);
                self.paint_cross(canvas, &self.attempts[index], muted);
            }
            let done = (self.age / ATTEMPT_SECONDS).min(1.0);
            let count = ((attempt.path.len() as f64 * done).ceil() as usize).max(1);
            let (colour, _) = tone(self.shown, total);
            self.paint_fresh(canvas, attempt, count, colour);
            let hero = if done >= 1.0 {
                self.paint_cross(canvas, attempt, colour);
                match attempt.outcome {
                    Outcome::Lap(lap) => format!("Vuelta {}", ui::fmt_clock(Some(lap))),
                    _ => reach_text(attempt.reached),
                }
            } else {
                let at = attempt.path[count - 1].distance;
                reach_text(at / self.options.circuit.track.length)
            };
            self.paint_hero(canvas, &hero, colour);
        } else {
            // Blinking dots: the trainer is starting.
            let dots = "...".get(..(now * 3.0) as usize % 4).unwrap_or("...");
            ui::text(canvas, &format!("Preparando{dots}"), 230, 8, ui::TEXT);
        }
        self.paint_strip(canvas);
        canvas.fill_rect(
            Rect::new(0, STRIP + 13, CANVAS_W, CANVAS_H - STRIP - 13),
            rgb(ui::NIGHT),
        );
        hints(canvas, STRIP + 13, &[("Intro", "saltar"), ("Esc", "salir")]);
    }

    /// Which attempt this is, the colours of all of them and the steps trained.
    fn paint_strip(&self, canvas: &mut Surface) {
        canvas.fill_rect(Rect::new(0, STRIP, CANVAS_W, 13), rgb(ui::SLATE));
        ui::hline(canvas, 0, STRIP, CANVAS_W, ui::NIGHT);
        let total = self.planned.len();
        if total == 0 {
            return;
        }
        let y = STRIP + 3;
        let number = format!("Intento {} de {total}", self.shown + 1);
        ui::text(canvas, &number, 5, y, ui::TEXT);
        // One cell per attempt: the legend of the colours on the map.
        let pitch = (90 / total as i32).clamp(3, 6);
        let left = 101;
        for i in 0..total {
            let cell = Rect::new(left + pitch * i as i32, y, pitch - 1, 7);
            let (colour, muted) = tone(i, total);
            let fill = match i.cmp(&self.shown) {
                _ if i >= self.attempts.len() => ui::NIGHT,
                std::cmp::Ordering::Less => muted,
                std::cmp::Ordering::Equal => colour,
                std::cmp::Ordering::Greater => ui::NIGHT,
            };
            canvas.fill_rect(cell, rgb(fill));
            if i == self.shown {
                canvas.fill_rect(Rect::new(cell.x, y - 2, cell.w, 1), rgb(ui::WHITE));
                canvas.fill_rect(Rect::new(cell.x, y + 8, cell.w, 1), rgb(ui::WHITE));
            }
        }
        let steps = format!(
            "Pasos {} de {}",
            format_steps(self.planned[self.shown.min(total - 1)]),
            format_steps(self.planned[total - 1])
        );
        Text::new(&steps).right().draw(canvas, CANVAS_W - 5, y);
    }

    fn paint_over(&self, canvas: &mut Surface, learned: bool) {
        let Some(verdict) = &self.verdict else { return };
        // What is highlighted: the lap of the specialist, or the attempt that got furthest.
        let furthest = self
            .attempts
            .iter()
            .chain(&verdict.best)
            .max_by(|a, b| a.reached.total_cmp(&b.reached));
        let highlight = if learned {
            verdict.best.as_ref()
        } else {
            furthest
        };
        for index in 0..self.attempts.len() {
            self.paint_old(canvas, index);
        }
        for (index, attempt) in self.attempts.iter().enumerate() {
            let (_, muted) = tone(index, self.attempts.len());
            self.paint_cross(canvas, attempt, muted);
        }
        if let Some(attempt) = highlight {
            let colour = if learned { ui::WHITE } else { ui::ORANGE };
            let line = self.line(attempt, attempt.path.len());
            draw::lines(canvas, rgb(colour), false, &line, 2);
            if learned {
                let drifts = attempt.drifts();
                for drift in &drifts {
                    // Up to where the next stretch begins.
                    let end = (drift.end + 1).min(line.len());
                    draw::lines(canvas, rgb(DRIFT), false, &line[drift.start..end], 2);
                }
                if !drifts.is_empty() {
                    let (x, y) = (5, STRIP - 11);
                    canvas.fill_rect(Rect::new(x, y + 3, 8, 2), rgb(DRIFT));
                    ui::text(canvas, "Derrape", x + 11, y, ui::TEXT);
                }
            }
            self.paint_cross(canvas, attempt, colour);
        }

        if learned {
            self.paint_header(canvas, "¡APRENDIDO!", TONES[3].0);
            let best = verdict.laps.as_deref().and_then(fastest);
            if let Some(lap) = best {
                let text = format!("Vuelta {}", ui::fmt_clock(Some(lap)));
                self.paint_hero(canvas, &text, ui::WHITE);
            }
            let taken = self.paint_before(canvas, true);
            self.paint_name(canvas, CANVAS_W - 20 - taken);
        } else {
            self.paint_header(canvas, "Aún no completa la vuelta", ui::ORANGE);
            let taken = self.paint_before(canvas, false);
            let reach = reach_text(furthest.map_or(0.0, |a| a.reached));
            let room = CANVAS_W - 30 - taken - ui::measure(&reach);
            let name = ui::ellipsize(&self.options.circuit.track.name, room);
            let width = ui::text(canvas, &name, 5, SECOND, ui::STONE_LIGHT);
            ui::text(canvas, &reach, 15 + width, SECOND, ui::WHITE);
        }

        let top = STRIP;
        canvas.fill_rect(Rect::new(0, top, CANVAS_W, CANVAS_H - top), rgb(ui::NIGHT));
        let first: &[(&str, &str)] = if learned {
            &[("Intro", "verlo conducir"), ("C", "correr contra él")]
        } else {
            &[("Intro", "probar otra vez")]
        };
        hints(canvas, top + 1, first);
        hints(canvas, top + 13, &[("R", "repetir"), ("Esc", "volver")]);
    }

    fn paint_failure(&self, canvas: &mut Surface) {
        canvas.fill(rgb(ui::NAVY));
        canvas.fill_rect(Rect::new(0, 0, CANVAS_W, 3), rgb(ui::RED));
        Text::new("No se pudo aprender")
            .ink(ui::WHITE)
            .scale(2)
            .center()
            .draw(canvas, CANVAS_W / 2, 22);
        let mut y = 50;
        for line in &self.error {
            for part in ui::wrap(line, CANVAS_W - 20, 1) {
                if y < 150 {
                    ui::text(canvas, &part, 10, y, ui::STONE_LIGHT);
                    y += 10;
                }
            }
        }
        hints(canvas, 164, &[("Esc", "volver")]);
    }
}
