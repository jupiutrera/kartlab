//! A kart driven by the autopilot behind the menu.

use kart_core::autopilot::Autopilot;
use kart_core::kart::KartParams;
use kart_core::race::{Racer, Start};
use kart_core::tracksets::showcase_track;
use kart_render::camera::CameraKind;
use kart_render::surface::Surface;
use kart_render::ui;
use kart_render::view::GameView;
use kart_render::visual::KartVisual;

use super::widgets::round;
use crate::app::Stepper;
use crate::play::settings::Settings;

const FADE_SECONDS: f64 = 0.8;

/// Building it takes a few hundredths of a second (the floor and its mipmaps): it is done
/// between two frames, without a thread.
pub struct Backdrop {
    view: GameView,
    racer: Racer,
    pilot: Autopilot,
    stepper: Stepper,
    throttle: f64,
    /// 0: still dark, 1: fully shown.
    fade: f64,
}

impl Backdrop {
    pub fn new(settings: &Settings, fade: f64) -> Self {
        let track = showcase_track("harbor").expect("a showcase track");
        Self {
            view: GameView::new(track.clone(), CameraKind::Chase, settings.light),
            pilot: Autopilot::new(&track, &KartParams::default()),
            racer: Racer::new(track, Start::default()),
            stepper: Stepper::default(),
            throttle: 0.0,
            fade,
        }
    }

    /// Drive on and paint the whole canvas. A hidden kart is still followed by the camera.
    pub fn draw(
        &mut self,
        canvas: &mut Surface,
        settings: &Settings,
        hidden: bool,
        dt: f64,
        now: f64,
    ) {
        self.fade = (self.fade + dt / FADE_SECONDS).min(1.0);
        for _ in 0..self.stepper.steps(dt) {
            let (steer, throttle) = self.pilot.act(&self.racer);
            self.throttle = throttle;
            self.racer.step(steer, throttle);
        }
        if self.view.variant() != settings.light {
            self.view.world.set_variant(settings.light);
        }
        let karts = [KartVisual {
            kart: self.racer.kart,
            ramp: settings.kart_ramp,
            on_grass: self.racer.on_grass(),
            throttle: self.throttle,
            ground: self.racer.level_z(),
            ..KartVisual::default()
        }];
        let pose = self.view.update(&karts, 0, dt);
        let shown = if hidden { &[][..] } else { &karts };
        self.view.draw(canvas, &pose, shown, None, dt, now);
        // Coming out of the dark: a dither that thins out.
        if self.fade < 1.0 {
            let level = round((1.0 - self.fade) * 4.0);
            ui::dither(canvas, canvas.rect(), level, ui::NIGHT);
        }
    }
}

#[cfg(test)]
mod tests {
    use kart_render::{CANVAS_H, CANVAS_W};

    use super::*;

    #[test]
    fn the_kart_of_the_backdrop_can_be_hidden_and_it_comes_out_of_the_dark() {
        let settings = Settings::default();
        // The camera starts on the kart and eases back: give it a second.
        let paint = |fade: f64, hidden: bool, frames: usize| {
            let mut canvas = Surface::new(CANVAS_W, CANVAS_H);
            let mut backdrop = Backdrop::new(&settings, fade);
            for frame in 0..frames {
                let now = frame as f64 / 60.0;
                backdrop.draw(&mut canvas, &settings, hidden, 1.0 / 60.0, now);
            }
            canvas
        };
        assert!(paint(1.0, false, 60).pixels != paint(1.0, true, 60).pixels);
        let dark = |canvas: &Surface| {
            let night = kart_render::palette::rgb(ui::NIGHT);
            canvas
                .pixels
                .iter()
                .filter(|&&pixel| pixel == night)
                .count()
        };
        assert!(dark(&paint(0.0, false, 1)) > dark(&paint(1.0, false, 1)) + 10_000);
    }
}
