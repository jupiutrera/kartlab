//! One version driving. Left and right (or the wheel, or a click on the bar) change it.

use std::sync::Arc;

use kart_render::CANVAS_H;
use kart_render::camera::CameraKind;
use kart_render::font::LINE;
use kart_render::hud::HudInfo;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, rgb};

use super::scene::{Scene, Shared, Shot, short_label};
use crate::app::Key;
use crate::panels::overlays::{chart_panel, version_name};
use crate::play::drivers::{Event, PolicyDriver};
use crate::play::sabotage::Trick;
use crate::play::versions::Pick;
use crate::sound::Cue;

/// Versions past this share of the training get the chase camera.
const CHASE_FROM: f64 = 0.15;
/// Versions skipped by Page Up and Page Down.
const JUMP: isize = 10;
const PLATE_HEIGHT: i32 = 34;
/// Middle of the plate with the sabotage.
const SABOTAGE_X: i32 = 141;

/// Where the bar of versions takes clicks. The brain panel leaves it less room.
pub fn bar(brain: bool) -> Rect {
    let (x, width) = if brain { (111, 126) } else { (85, 150) };
    Rect::new(x, CANVAS_H - 3 - PLATE_HEIGHT + 12, width, 12)
}

pub struct Watch {
    /// The version chosen, by its place in the list.
    pub index: usize,
    pub driver: Option<PolicyDriver>,
    /// A fade is on its way to put the chosen version at the wheel.
    swapping: bool,
    /// The version that could not be loaded when there was none to go back to.
    broken: Option<u64>,
}

impl Watch {
    /// On the version closest to `start`. Without one, on the best, or on the last if the best
    /// is not among them.
    pub(super) fn new(shared: &Shared, start: Option<u64>) -> Self {
        let steps = shared.library.steps();
        let index = match start.or_else(|| shared.library.best_steps()) {
            Some(wanted) => (0..steps.len())
                .min_by_key(|&i| steps[i].abs_diff(wanted))
                .unwrap_or(0),
            None => steps.len().saturating_sub(1),
        };
        Self {
            index,
            driver: None,
            swapping: false,
            broken: None,
        }
    }

    /// Steps of the version at the wheel.
    pub fn shown(&self) -> Option<u64> {
        self.driver.as_ref().map(|driver| driver.version.steps)
    }

    fn select(&mut self, index: isize, shared: &Shared) {
        let last = shared.library.steps().len().saturating_sub(1);
        self.index = index.clamp(0, last as isize) as usize;
    }

    /// Another kart on the road. The sabotage goes on, unless the track is another one.
    fn replace(&mut self, mut next: Option<PolicyDriver>) {
        if let (Some(last), Some(next)) = (&self.driver, &mut next)
            && Arc::ptr_eq(&last.racer().track, &next.racer().track)
        {
            next.set_tracking(last.tracking());
            next.sabotage = last.sabotage.clone();
        }
        self.driver = next;
    }

    /// 4 to 7 spoil a sense of the AI and 0 gives them all back, with the brain panel open.
    fn sabotage(&mut self, key: char, shared: &mut Shared) -> bool {
        let trick = Trick::ALL.into_iter().find(|trick| trick.key() == key);
        if trick.is_none() && key != '0' {
            return false;
        }
        match &mut self.driver {
            _ if !shared.brain => shared.notify("Pulsa B para sabotear a la IA"),
            Some(driver) => match trick {
                Some(trick) => driver.sabotage.toggle(trick),
                None => driver.sabotage.clear(),
            },
            None => {}
        }
        true
    }

    /// What is being done to the AI, at the top.
    fn draw_sabotage(&self, canvas: &mut Surface, shared: &mut Shared) {
        let Some(driver) = &self.driver else {
            return;
        };
        let mut lines: Vec<(&str, u8)> = driver
            .sabotage
            .active()
            .map(|trick| (trick.label(), ui::ORANGE))
            .collect();
        if lines.is_empty() {
            return;
        }
        lines.push(("0 quitar", ui::STONE_LIGHT));
        let width = lines.iter().map(|(text, _)| ui::measure(text)).max();
        let width = width.unwrap_or(0) + 12;
        let height = lines.len() as i32 * LINE + 6;
        // Between the clock and the mode panel.
        let plate = Rect::new(SABOTAGE_X - width / 2, 3, width, height);
        ui::plate(canvas, shared.game.hud.reserve(plate), ui::NAVY);
        for (row, (text, ink)) in (0..).zip(lines) {
            Text::new(text)
                .ink(ink)
                .center()
                .draw(canvas, SABOTAGE_X, plate.y + 4 + row * LINE);
        }
    }

    fn install(&mut self, steps: u64, shared: &mut Shared) {
        let Ok(version) = shared.library.load(Pick::Steps(steps)) else {
            return;
        };
        self.replace(shared.driver(version, 0));
        shared.game.reset_cameras();
        // The neighbours too, so that stepping through the versions is instant.
        let all = shared.library.steps().to_vec();
        if let Some(i) = all.iter().position(|&s| s == steps) {
            for near in [i.checked_add(1), i.checked_sub(1)].into_iter().flatten() {
                if let Some(&steps) = all.get(near) {
                    let _ = shared.library.load(Pick::Steps(steps));
                }
            }
        }
    }

    fn draw_bar(&self, canvas: &mut Surface, shared: &mut Shared) {
        let steps = shared.library.steps();
        let count = steps.len();
        let bar = bar(shared.brain);
        let (x, y) = (bar.x, CANVAS_H - 3 - PLATE_HEIGHT);
        let plate = Rect::new(x - 5, y, bar.w + 10, PLATE_HEIGHT);
        ui::plate(canvas, shared.game.hud.reserve(plate), ui::SLATE);
        let text = format!(
            "{} / {count}  {}",
            self.index + 1,
            version_name(steps[self.index])
        );
        Text::new(&text)
            .ink(ui::WHITE)
            .center()
            .draw(canvas, bar.center_x(), y + 4);
        let (bar_y, bar_h) = (y + 14, 8);
        let span = count.saturating_sub(1).max(1) as f64;
        let tick = |i: usize| x + (i as f64 / span * f64::from(bar.w - 2)).round_ties_even() as i32;
        for (i, &version) in steps.iter().enumerate() {
            let lit = shared.library.is_loaded(version);
            let ink = if lit { ui::STONE_LIGHT } else { ui::STONE };
            ui::vline(canvas, tick(i), bar_y, bar_h, ink);
        }
        if let Some(i) = self
            .shown()
            .and_then(|s| steps.iter().position(|&v| v == s))
        {
            ui::frame(
                canvas,
                Rect::new(tick(i) - 2, bar_y - 2, 5, bar_h + 4),
                ui::WHITE,
            );
        }
        let chosen = Rect::new(tick(self.index) - 1, bar_y - 2, 3, bar_h + 4);
        canvas.fill_rect(chosen, rgb(ui::YELLOW));
        ui::text(canvas, &short_label(steps[0]), x, y + 26, ui::STONE_LIGHT);
        Text::new(&short_label(steps[count - 1]))
            .ink(ui::STONE_LIGHT)
            .right()
            .draw(canvas, bar.right(), y + 26);
    }
}

impl Scene for Watch {
    fn default_camera(&self, shared: &Shared) -> CameraKind {
        let steps = shared.library.steps();
        let (wanted, last) = (steps[self.index], steps[steps.len() - 1]);
        if wanted > 0 && wanted as f64 >= CHASE_FROM * last as f64 {
            CameraKind::Chase
        } else {
            CameraKind::Broadcast
        }
    }

    fn update(&mut self, shared: &mut Shared) -> bool {
        let steps = shared.library.steps();
        self.index = self.index.min(steps.len() - 1);
        let want = steps[self.index];
        if self.shown() == Some(want) || self.swapping || self.broken == Some(want) {
            return false;
        }
        if shared.library.load(Pick::Steps(want)).is_err() {
            shared.notify(format!("No se pudo cargar {}", version_name(want)));
            let steps = shared.library.steps();
            match self
                .shown()
                .and_then(|s| steps.iter().position(|&v| v == s))
            {
                Some(back) => {
                    self.index = back;
                    shared.library.clear_failure(Pick::Steps(want));
                }
                None => self.broken = Some(want),
            }
            return false;
        }
        if self.driver.is_none() {
            self.install(want, shared);
            return false;
        }
        self.swapping = true;
        true
    }

    fn faded(&mut self, shared: &mut Shared) {
        self.swapping = false;
        let want = shared.library.steps()[self.index];
        self.install(want, shared);
    }

    fn step(&mut self, shared: &mut Shared) -> bool {
        if let Some(driver) = &mut self.driver
            && driver.step() == Some(Event::Lap)
        {
            shared.cues.push(Cue::Lap);
        }
        false
    }

    fn restart(&mut self, shared: &mut Shared) {
        self.swapping = false;
        self.broken = None;
        if let Some(driver) = &self.driver {
            let next = shared.driver(driver.version.clone(), 0);
            self.replace(next);
        }
    }

    fn shot(&self, shared: &Shared) -> Option<Shot> {
        let driver = self.driver.as_ref()?;
        let racer = driver.racer();
        let steps = driver.version.steps;
        let label = if steps == 0 {
            "Sin entrenar".to_owned()
        } else {
            format!("Versión {}", version_name(steps))
        };
        let count = shared.library.steps().len();
        let info = HudInfo {
            laps: i64::from(racer.laps()),
            lap_time: racer.lap_time(),
            best_lap: driver.best_lap,
            speed: racer.speed(),
            label,
            extra: vec![
                shared.track.name.clone(),
                format!("Versión {} de {count}", self.index + 1),
            ],
            ..HudInfo::default()
        };
        Some(Shot {
            karts: vec![driver.visual()],
            focus: 0,
            info,
        })
    }

    fn overlays(&mut self, canvas: &mut Surface, shared: &mut Shared) {
        if let Some(steps) = self.shown() {
            chart_panel(
                canvas,
                &mut shared.game.hud,
                shared.chart,
                shared.metrics.rows(),
                Some(steps),
            );
        }
        self.draw_bar(canvas, shared);
        self.draw_sabotage(canvas, shared);
    }

    fn key(&mut self, key: Key, shared: &mut Shared) -> bool {
        let here = self.index as isize;
        let to = match key {
            Key::Left => here - 1,
            Key::Right => here + 1,
            Key::PageDown => here + JUMP,
            Key::PageUp => here - JUMP,
            Key::Home => 0,
            Key::End => isize::MAX,
            Key::Char(key) => return self.sabotage(key, shared),
            _ => return false,
        };
        self.select(to, shared);
        true
    }

    fn wheel(&mut self, notches: i32, shared: &mut Shared) {
        self.select(self.index as isize + notches as isize, shared);
    }

    fn click(&mut self, (x, y): (i32, i32), shared: &mut Shared) {
        let bar = bar(shared.brain);
        if (bar.x..bar.right()).contains(&x) && (bar.y..bar.bottom()).contains(&y) {
            let fraction = f64::from(x - bar.x) / f64::from(bar.w - 1);
            let last = shared.library.steps().len() - 1;
            self.select((fraction * last as f64).round_ties_even() as isize, shared);
        }
    }

    fn drivers(&mut self) -> (&mut [PolicyDriver], usize) {
        (self.driver.as_mut_slice(), 0)
    }
}
