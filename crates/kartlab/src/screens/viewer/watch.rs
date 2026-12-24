//! One version driving. Left and right (or the wheel, or a click on the bar) change it.

use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

use super::scene::{Scene, Shared, Shot, short_label};
use crate::app::Key;
use crate::panels::overlays::{chart_panel, version_name};
use crate::play::drivers::PolicyDriver;
use crate::play::versions::Pick;

/// Versions past this share of the training get the chase camera.
const CHASE_FROM: f64 = 0.15;
/// Versions skipped by Page Up and Page Down.
const JUMP: isize = 10;
const BAR_WIDTH: i32 = 150;
const PLATE_HEIGHT: i32 = 34;
/// Where the bar of versions takes clicks.
pub const BAR: Rect = Rect::new(
    (CANVAS_W - BAR_WIDTH) / 2,
    CANVAS_H - 3 - PLATE_HEIGHT + 12,
    BAR_WIDTH,
    12,
);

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
    /// On the version closest to `start`, or on the last one.
    pub(super) fn new(shared: &Shared, start: Option<u64>) -> Self {
        let steps = shared.library.steps();
        let index = match start {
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

    fn install(&mut self, steps: u64, shared: &mut Shared) {
        let Ok(version) = shared.library.load(Pick::Steps(steps)) else {
            return;
        };
        self.driver = shared.driver(version, 0);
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
        let (x, y) = (BAR.x, CANVAS_H - 3 - PLATE_HEIGHT);
        let plate = Rect::new(x - 5, y, BAR_WIDTH + 10, PLATE_HEIGHT);
        ui::plate(canvas, shared.game.hud.reserve(plate), ui::SLATE);
        let text = format!(
            "{} / {count}  {}",
            self.index + 1,
            version_name(steps[self.index])
        );
        Text::new(&text)
            .ink(ui::WHITE)
            .center()
            .draw(canvas, CANVAS_W / 2, y + 4);
        let (bar_y, bar_h) = (y + 14, 8);
        let span = count.saturating_sub(1).max(1) as f64;
        let tick =
            |i: usize| x + (i as f64 / span * f64::from(BAR_WIDTH - 2)).round_ties_even() as i32;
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
            .draw(canvas, x + BAR_WIDTH, y + 26);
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

    fn step(&mut self, _shared: &mut Shared) -> bool {
        if let Some(driver) = &mut self.driver {
            driver.step();
        }
        false
    }

    fn restart(&mut self, shared: &mut Shared) {
        self.swapping = false;
        self.broken = None;
        if let Some(driver) = self.driver.take() {
            self.driver = shared.driver(driver.version, 0);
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
            _ => return false,
        };
        self.select(to, shared);
        true
    }

    fn wheel(&mut self, notches: i32, shared: &mut Shared) {
        self.select(self.index as isize + notches as isize, shared);
    }

    fn click(&mut self, (x, y): (i32, i32), shared: &mut Shared) {
        if (BAR.x..BAR.right()).contains(&x) && (BAR.y..BAR.bottom()).contains(&y) {
            let fraction = f64::from(x - BAR.x) / f64::from(BAR.w - 1);
            let last = shared.library.steps().len() - 1;
            self.select((fraction * last as f64).round_ties_even() as isize, shared);
        }
    }

    fn drivers(&mut self) -> (&mut [PolicyDriver], usize) {
        (self.driver.as_mut_slice(), 0)
    }
}
