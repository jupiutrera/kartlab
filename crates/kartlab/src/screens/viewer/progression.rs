//! The same track driven by versions on a log scale of steps, one after another, and round again
//! at the end. Left and right skip to the previous or the next one.

use kart_render::font::LINE;
use kart_render::hud::HudInfo;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui;

use super::scene::{Scene, Shared, Shot, short_label};
use crate::app::Key;
use crate::panels::overlays::{
    CARD_SECONDS, card, chart_panel, counter, dim, ease_in_out, timeline, version_name,
};
use crate::play::drivers::{Event, PolicyDriver};
use crate::play::versions::{PROGRESSION_TARGETS, Pick, pick_checkpoints};
use crate::sound::Cue;

const FPS: f64 = 60.0;
/// Longest a version drives (s); twice that for the last one, to finish a lap.
const SEGMENT_SECONDS: f64 = 30.0;
const FINAL_FACTOR: f64 = 2.0;
/// Seconds from black at the start of a version, and to black at its end.
const FADE_IN: f64 = 0.8;
const FADE_OUT: f64 = 0.5;
/// A version that gets stuck this many times has shown enough.
const MAX_RESTARTS: i32 = 2;
/// How long the step counter takes to reach the new figure (s).
const COUNT_SECONDS: f64 = 1.4;

pub struct Progression {
    /// Steps of the versions shown, in order.
    pub picks: Vec<u64>,
    pub index: usize,
    /// The figure the step counter starts from.
    previous: u64,
    pub driver: Option<PolicyDriver>,
    /// Steps this version has been driving.
    pub frame: u32,
    end: Option<u32>,
    /// How long it has been on screen without driving, with the game paused (s).
    waited: f64,
    /// The time of the last frame (s).
    seen: f64,
}

impl Progression {
    pub(super) fn new(shared: &Shared) -> Self {
        Self {
            picks: pick_checkpoints(shared.library.steps(), &PROGRESSION_TARGETS),
            index: 0,
            previous: 0,
            driver: None,
            frame: 0,
            end: None,
            waited: 0.0,
            seen: shared.now,
        }
    }

    fn steps(&self) -> u64 {
        self.picks[self.index]
    }

    /// Change to the version `delta` places further on, round the ends.
    fn go(&mut self, delta: isize) {
        let count = self.picks.len() as isize;
        self.previous = self.steps();
        self.index = (self.index as isize + delta).rem_euclid(count) as usize;
        self.clear();
    }

    fn clear(&mut self) {
        self.driver = None;
        self.frame = 0;
        self.end = None;
        self.waited = 0.0;
    }
}

impl Scene for Progression {
    fn update(&mut self, shared: &mut Shared) -> bool {
        if shared.interrupted {
            self.waited += shared.now - self.seen;
        }
        self.seen = shared.now;
        if self.driver.is_some() {
            return false;
        }
        let pick = Pick::Steps(self.steps());
        match shared.library.load(pick) {
            Ok(version) => {
                self.driver = shared.driver(version, 0);
                shared.game.reset_cameras();
            }
            Err(_) => {
                shared.library.clear_failure(pick);
                self.go(1); // skip a version that does not load
            }
        }
        false
    }

    fn step(&mut self, shared: &mut Shared) -> bool {
        let last = self.index + 1 == self.picks.len();
        let Some(driver) = &mut self.driver else {
            return false;
        };
        let event = driver.step();
        if event == Some(Event::Lap) {
            shared.cues.push(Cue::Lap);
        }
        let factor = if last { FINAL_FACTOR } else { 1.0 };
        let limit = (SEGMENT_SECONDS * factor * FPS) as u32;
        let done =
            event == Some(Event::Lap) || self.frame + 1 >= limit || driver.restarts >= MAX_RESTARTS;
        if self.end.is_none() && done {
            self.end = Some(self.frame + (FADE_OUT * FPS) as u32);
        }
        if self.end.is_some_and(|end| self.frame >= end) {
            if last {
                shared.notify("Otra vez desde sin entrenar");
                self.previous = 0;
                self.index = 0;
                self.clear();
            } else {
                self.go(1);
            }
        } else {
            self.frame += 1;
        }
        false
    }

    fn restart(&mut self, _shared: &mut Shared) {
        self.previous = 0;
        self.clear();
    }

    fn shot(&self, shared: &Shared) -> Option<Shot> {
        let driver = self.driver.as_ref()?;
        let racer = driver.racer();
        let label = if self.steps() == 0 {
            "Versión sin entrenar".to_owned()
        } else {
            format!("Versión {}", version_name(self.steps()))
        };
        let info = HudInfo {
            laps: i64::from(racer.laps()),
            lap_time: racer.lap_time(),
            best_lap: driver.best_lap,
            speed: racer.speed(),
            label,
            extra: vec![
                shared.track.name.clone(),
                format!("{} de {}", self.index + 1, self.picks.len()),
            ],
            // The counter, the card and the timeline say all of it.
            label_panel: false,
            ..HudInfo::default()
        };
        Some(Shot {
            karts: vec![driver.visual()],
            focus: 0,
            info,
        })
    }

    fn overlays(&mut self, canvas: &mut Surface, shared: &mut Shared) {
        if self.driver.is_none() {
            return;
        }
        let steps = self.steps();
        // A version chosen with the game paused comes in like any other.
        let frame = f64::from(self.frame) + self.waited * FPS;
        let previous = self.previous as f64;
        let climbed = ease_in_out(frame / (COUNT_SECONDS * FPS));
        let shown = previous + (steps as f64 - previous) * climbed;
        let hud = &mut shared.game.hud;
        counter(
            canvas,
            hud,
            shown.round_ties_even() as u64,
            "pasos de entrenamiento",
        );
        chart_panel(
            canvas,
            hud,
            shared.chart,
            shared.metrics.rows(),
            Some(steps),
        );
        let names: Vec<String> = self.picks.iter().map(|&s| short_label(s)).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        timeline(canvas, hud, &names, self.index);
        if !shared.brain {
            // Under the lap panel. The label that says it in the other modes is not here.
            let paused = shared.paused.then_some(("P", "seguir"));
            let mut top = 47;
            for (key, what) in [Some(("J", "enjambre")), paused].into_iter().flatten() {
                let width = ui::measure(key) + 4 + ui::measure(what);
                let plate = hud.reserve(Rect::new(3, top, width + 8, LINE + 4));
                ui::plate(canvas, plate, ui::SLATE);
                let width = ui::text(canvas, key, plate.x + 4, plate.y + 3, ui::YELLOW);
                let x = plate.x + 8 + width;
                ui::text(canvas, what, x, plate.y + 3, ui::STONE_LIGHT);
                top = plate.bottom() + 1;
            }
        }
        let title = if steps == 0 {
            "Sin entrenar".to_owned()
        } else {
            format!("Versión {}", version_name(steps))
        };
        card(
            canvas,
            hud,
            &title,
            &[&shared.track.name],
            frame / FPS,
            CARD_SECONDS,
        );
        let mut black = 1.0 - ease_in_out(frame / (FADE_IN * FPS));
        if let Some(end) = self.end {
            let left = f64::from(end.saturating_sub(self.frame)) / (FADE_OUT * FPS);
            black = black.max(ease_in_out(1.0 - left));
        }
        dim(canvas, black);
    }

    fn key(&mut self, key: Key, shared: &mut Shared) -> bool {
        let here = self.index as isize;
        match key {
            Key::Right => self.go(1),
            Key::Left => self.go(-1),
            Key::Home => self.go(-here),
            Key::End => self.go(self.picks.len() as isize - 1 - here),
            _ => return false,
        }
        self.update(shared); // the new version is on the road in this very frame
        true
    }

    fn wheel(&mut self, notches: i32, shared: &mut Shared) {
        self.go(notches as isize);
        self.update(shared);
    }

    fn drivers(&mut self) -> (&mut [PolicyDriver], usize) {
        (self.driver.as_mut_slice(), 0)
    }
}
