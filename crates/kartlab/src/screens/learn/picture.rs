//! The picture: the whole circuit from above with the attempts drawn on it, a header with how
//! far it gets, and a strip with where the training is.
//!
//! The road is drawn wider than it is when the circuit is big, and the paths are spread by the
//! same factor: what is on the grass on screen was on the grass.

use kart_core::track::Track;
use kart_render::draw;
use kart_render::palette::{Ink, ink, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, Text};
use kart_render::{CANVAS_H, CANVAS_W};

use super::{ATTEMPT_SECONDS, LearnScreen, Stage};
use crate::play::drivers::format_steps;
use crate::play::pilots::{Attempt, Outcome, Point};

const HEADER: i32 = 31;
/// Top of the second row of the header.
const SECOND: i32 = 21;
/// The strip with the attempts, above the keys.
const STRIP: i32 = 155;
/// Where the circuit fits.
const FIELD: Rect = Rect::new(6, 35, CANVAS_W - 12, 116);
/// Half the narrowest road drawn (px).
const NARROWEST: f64 = 3.0;
/// A road drawn this wide at most is not widened (px).
const WIDEST: f64 = 6.0;

/// Ink of an attempt, fresh and once it is old: red, orange, yellow, green and white in the
/// order they were driven.
const TONES: [(Ink, Ink); 5] = [(15, 10), (16, 20), (18, 25), (32, 30), (9, 7)];

fn tone(index: usize, total: usize) -> (Ink, Ink) {
    TONES[(index * TONES.len() / total.max(1)).min(TONES.len() - 1)]
}

/// The circuit fitted to the screen, painted once.
pub(super) struct Map {
    background: Surface,
    /// Pixels per metre and the pixel of the world origin.
    ppm: f64,
    origin: (f64, f64),
    /// How much wider than life the road is drawn.
    spread: f64,
}

impl Map {
    pub(super) fn new(track: &Track) -> Self {
        let [xmin, ymin, xmax, ymax] = track.bounds;
        let ppm = (f64::from(FIELD.w - 4) / (xmax - xmin))
            .min(f64::from(FIELD.h - 4) / (ymax - ymin))
            .min(WIDEST / track.half_width);
        let centre = (
            f64::from(FIELD.x) + f64::from(FIELD.w) / 2.0,
            f64::from(FIELD.y) + f64::from(FIELD.h) / 2.0,
        );
        let origin = (
            centre.0 - (xmin + xmax) / 2.0 * ppm,
            centre.1 + (ymin + ymax) / 2.0 * ppm,
        );
        let radius = (track.half_width * ppm).max(NARROWEST).round_ties_even();
        let mut map = Self {
            background: Surface::new(CANVAS_W, CANVAS_H),
            ppm,
            origin,
            spread: radius / (track.half_width * ppm),
        };
        map.paint(track, radius as i32);
        map
    }

    fn at(&self, x: f64, y: f64) -> (f64, f64) {
        (self.origin.0 + x * self.ppm, self.origin.1 - y * self.ppm)
    }

    /// The pixel of a place given along the road.
    fn on_road(&self, track: &Track, s: f64, lateral: f64) -> (f64, f64) {
        let (x, y, _) = track.pose_at(s, lateral * self.spread);
        self.at(x, y)
    }

    fn paint(&mut self, track: &Track, radius: i32) {
        self.background.fill(rgb(ink::GRASS_DARK));
        // A grain on the grass, so that it does not look like an empty panel.
        for y in (3..CANVAS_H).step_by(7) {
            for x in (((y / 7) % 2) * 5 + 2..CANVAS_W).step_by(10) {
                self.background.fill_rect(Rect::new(x, y, 1, 1), rgb(35));
            }
        }
        let centre: Vec<(f64, f64)> = track.points.iter().map(|p| self.at(p[0], p[1])).collect();
        for (colour, grow) in [(ui::STONE, 1), (ui::SLATE, 0)] {
            for &point in &centre {
                draw::circle(&mut self.background, rgb(colour), point, radius + grow);
            }
        }
        // Which way it goes: chevrons now and then.
        for k in 1..6 {
            let s = track.length * f64::from(k) / 6.0;
            let (x, y, heading) = track.pose_at(s, 0.0);
            let (sin, cos) = heading.sin_cos();
            let (px, py) = self.at(x, y);
            let corner = |ahead: f64, side: f64| {
                (px + cos * ahead - sin * side, py - sin * ahead - cos * side)
            };
            let chevron = [corner(-1.5, 2.5), corner(1.5, 0.0), corner(-1.5, -2.5)];
            draw::lines(
                &mut self.background,
                rgb(ui::STONE_LIGHT),
                false,
                &chevron,
                1,
            );
        }
        // The line, as a chequered bar across the road.
        let (x, y, heading) = track.pose_at(0.0, 0.0);
        let (sin, cos) = heading.sin_cos();
        let (px, py) = self.at(x, y);
        for across in -radius - 3..=radius + 3 {
            for along in -1..=1 {
                let (a, l) = (f64::from(across), f64::from(along));
                let at = Rect::new(
                    (px - sin * a + cos * l).round_ties_even() as i32,
                    (py - cos * a - sin * l).round_ties_even() as i32,
                    1,
                    1,
                );
                let colour = if (across + along).rem_euclid(2) == 0 {
                    ui::WHITE
                } else {
                    ui::NIGHT
                };
                self.background.fill_rect(at, rgb(colour));
            }
        }
    }

    /// The first `count` points of a path, on screen.
    fn line(&self, track: &Track, path: &[Point], count: usize) -> Vec<(f64, f64)> {
        path.iter()
            .take(count)
            .map(|p| self.on_road(track, p.s, p.lateral))
            .collect()
    }
}

/// Where the buttons of a box go, one under the other.
pub(super) fn buttons(count: usize) -> impl Iterator<Item = Rect> {
    let top = 90 - (count as i32 * 14) / 2 + 10;
    (0..count as i32).map(move |i| Rect::new(CANVAS_W / 2 - 62, top + 14 * i, 124, 13))
}

/// Keys and what they do, centred on a row.
fn hints(canvas: &mut Surface, y: i32, hints: &[(&str, &str)]) {
    let width = |(key, what): &(&str, &str)| ui::measure(key) + 9 + ui::measure(what);
    let gap = 12;
    let total: i32 = hints.iter().map(width).sum::<i32>() + gap * (hints.len() as i32 - 1);
    let mut x = (CANVAS_W - total) / 2;
    for hint in hints {
        let cap = ui::keycap(canvas, hint.0, x, y, ui::YELLOW);
        ui::text(canvas, hint.1, cap.right() + 4, y + 2, ui::TEXT);
        x += width(hint) + gap;
    }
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

    /// The reference on the second row; returns the width it took.
    fn paint_before(&self, canvas: &mut Surface) -> i32 {
        let Some(before) = &self.before else { return 0 };
        Text::new(&before_text(before))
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

    /// An attempt in its old tone, with its cross if it left the road.
    fn paint_old(&self, canvas: &mut Surface, index: usize) {
        let attempt = &self.attempts[index];
        let track = &self.options.circuit.track;
        let (_, muted) = tone(index, self.planned.len());
        let line = self.map.line(track, &attempt.path, attempt.path.len());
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

    /// The path of an attempt up to `count` points, thick, with a dot at its head.
    fn paint_fresh(&self, canvas: &mut Surface, attempt: &Attempt, count: usize, colour: Ink) {
        let track = &self.options.circuit.track;
        let line = self.map.line(track, &attempt.path, count);
        draw::lines(canvas, rgb(colour), false, &line, 2);
        if let Some(&(x, y)) = line.last() {
            let (x, y) = (x.round_ties_even() as i32, y.round_ties_even() as i32);
            ui::icon_outlined(canvas, Icon::Dot, x - 2, y - 2, ui::WHITE, ui::NIGHT);
        }
    }

    fn paint_learning(&self, canvas: &mut Surface, now: f64) {
        self.paint_header(canvas, "APRENDIENDO", ui::YELLOW);
        let taken = self.paint_before(canvas);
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
            let track = &self.options.circuit.track;
            let line = self.map.line(track, &attempt.path, attempt.path.len());
            draw::lines(canvas, rgb(colour), false, &line, 2);
            self.paint_cross(canvas, attempt, colour);
        }

        if learned {
            self.paint_header(canvas, "¡APRENDIDO!", TONES[3].0);
            let best = verdict.laps.iter().flatten().copied().reduce(f64::min);
            if let Some(lap) = best {
                let text = format!("Vuelta {}", ui::fmt_clock(Some(lap)));
                self.paint_hero(canvas, &text, ui::WHITE);
            }
            let taken = self.paint_before(canvas);
            self.paint_name(canvas, CANVAS_W - 20 - taken);
        } else {
            self.paint_header(canvas, "Aún no completa la vuelta", ui::ORANGE);
            let taken = self.paint_before(canvas);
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
