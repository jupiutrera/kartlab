//! The 3D view of a game driven by hand.

use kart_render::hud::HudInfo;
use kart_render::sparks::push_ink;
use kart_render::surface::Surface;
use kart_render::visual::KartVisual;

use super::DriveScreen;
use super::mode::Mode;
use super::practice;
use crate::app::Context;
use crate::panels::overlays::toggle_text;
use crate::panels::racehud;
use crate::play::session::State;

impl DriveScreen {
    pub(super) fn draw_world(&mut self, canvas: &mut Surface, ctx: &Context) {
        let racer = &self.racer;
        let player = KartVisual {
            kart: racer.kart,
            ramp: self.options.kart_ramp,
            on_grass: racer.on_grass(),
            throttle: self.controls.1,
            drift: self.sparks(),
            ground: racer.level_z(),
            ..KartVisual::default()
        };
        let mut karts = vec![player.ahead(self.ahead)];
        karts.extend(self.ghosts().filter_map(|ghost| ghost.visual.clone()));
        let Some(mut game) = self.game.take() else {
            return;
        };
        let dt = if self.stopped() {
            0.0
        } else {
            self.game_time(ctx)
        };
        if std::mem::take(&mut self.settle) {
            game.settle(&karts[0]);
        }
        let pose = game.update(&karts, 0, dt);
        game.show_rays(self.show_rays.then(|| &karts[0]));
        let info = self.hud_info(ctx);
        game.draw(canvas, &pose, &karts, Some(info), ctx.dt, ctx.now);
        if let Mode::Practice(attempt) = &self.mode {
            practice::panel(canvas, &mut game.hud, attempt);
        }
        self.draw_round(canvas, &mut game.hud, None);
        if let Some(age) = self.wrong_way.age() {
            racehud::wrong_way(canvas, &mut game.hud, age, None);
        } else {
            racehud::tip(canvas, &mut game.hud, &self.tips, racehud::TIP_BOTTOM);
        }
        self.draw_over(canvas);
        game.finish(canvas, ctx.fps, ctx.now);
        self.game = Some(game);
    }

    /// What the panels of the lap and of the mode say.
    fn hud_info(&mut self, ctx: &Context) -> HudInfo {
        let track = &self.options.track;
        let clock = self.mode.clock();
        let mut extra = vec![track.name.clone()];
        if clock.is_some() {
            extra.push(toggle_text("Fantasma", self.show_ghost));
        }
        if !self.show_help {
            extra.push("H: ayuda".to_owned());
        }
        let racer = &self.racer;
        let mut info = HudInfo {
            laps: i64::from(racer.laps()),
            lap_time: racer.lap_time(),
            best_lap: racer.best_lap(),
            speed: racer.speed(),
            push: push_ink(&self.drift),
            label: self.who_drives().to_owned(),
            extra,
            trial: clock.map(|clock| clock.hud(self.rival.as_ref())),
            ..HudInfo::default()
        };
        if let Some(round) = self.mode.round() {
            // The results say it all, and the panel of the duel says it before the start.
            let state = round.session.state();
            info.lap_panel = match state {
                State::Countdown => self.mode.duel().is_none(),
                State::Racing => true,
                State::Finished => false,
            };
            info.label_panel = state == State::Countdown || self.stopped();
        } else {
            info.lap_panel = self.mode.practice().is_none(); // it has its own
            let camera = self.options.camera.short_name();
            let variant = self.options.variant.name();
            let what = format!("{} {:?} {camera} {variant}", info.label, info.extra);
            info.label_in = self.data_in(what, ctx.now);
            info.label_panel = info.label_in > 0.0;
        }
        info.label_panel &= self.pause.is_none(); // the menu goes there
        info
    }
}
