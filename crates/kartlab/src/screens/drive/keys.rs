//! The keys of a game driven by hand, the menu of the pause and the buttons under the results.

use kart_core::track::TrackParams;
use kart_core::tracksets::{
    EVAL_TRACKS, eval_track, sample_train_seed, showcase_track, train_track,
};
use kart_render::surface::Surface;

use super::mode::Mode;
use super::{DriveOptions, DriveScreen};
use crate::app::{Context, Key, Wish};
use crate::panels::choices::{Choice, Choices};
use crate::panels::overlays::toggle_text;
use crate::play::settings::Settings;
use crate::play::tips::Tips;
use crate::screens::losses::LossesScreen;
use crate::screens::menu::MenuScreen;
use crate::sound::Cue;

/// The keys to try things out, which do nothing with something at stake: most of them are next to
/// the ones that drive.
const NOT_AT_STAKE: [&str; 4] = ["Tab", "1 2 3", "E", "N"];
/// Nor has a duel any use for these: the record, the other ghosts, starting again at once.
const NOT_IN_A_DUEL: [&str; 4] = ["R", "K", "F", "I"];
const HELP: [(&str, &str); 21] = [
    ("Flechas/WASD", "conducir"),
    ("Mayús/Espacio", "derrapar"),
    ("Esc o P", "pausa"),
    ("R", "reiniciar"),
    ("K", "contrarreloj"),
    ("F", "fantasma"),
    ("I", "fantasma IA"),
    ("C", "cámara"),
    ("V", "luz"),
    ("T", "vista cenital"),
    ("G", "rayos"),
    ("Tab", "piloto automático"),
    ("1 2 3", "circuitos fijos"),
    ("E", "otra evaluación"),
    ("N", "circuito aleatorio"),
    ("L", "modo ligero"),
    ("F3", "diagnóstico"),
    ("F9", "sonido"),
    ("F11", "pantalla completa"),
    ("F12", "captura"),
    ("H", "ayuda"),
];
/// Rows of the left column of the help.
const HELP_LEFT: usize = 11;

impl DriveScreen {
    /// The keys that do something now, and how many go in the left column. The first two are the
    /// ones that the player has chosen.
    pub(super) fn help_rows<'a>(
        &self,
        steering: &'a str,
        drifting: &'a str,
    ) -> (Vec<(&'a str, &'a str)>, usize) {
        let mut rows: Vec<(&str, &str)> = HELP.to_vec();
        (rows[0].0, rows[1].0) = (steering, drifting);
        rows.retain(|(key, _)| {
            !(self.mode.at_stake() && NOT_AT_STAKE.contains(key)
                || self.mode.duel().is_some() && NOT_IN_A_DUEL.contains(key)
                || *key == "K" && !self.may_change_mode())
        });
        let left = if rows.len() == HELP.len() {
            HELP_LEFT
        } else {
            rows.len().div_ceil(2)
        };
        (rows, left)
    }

    /// Whether K changes between driving freely and against the clock.
    fn may_change_mode(&self) -> bool {
        !self.options.time_trial && matches!(self.mode, Mode::Free | Mode::Clock(_))
    }

    pub(super) fn key_down(&mut self, key: Key, ctx: &mut Context) {
        let finished = self.mode.finished();
        match key {
            Key::Escape if finished => {
                ctx.sound.play(Cue::Back);
                self.leave(None, ctx);
            }
            Key::Escape | Key::Char('p') if !finished => {
                ctx.sound.play(Cue::Accept);
                self.pause_game();
            }
            // Too close to the keys that drive to do anything with something at stake.
            Key::Tab | Key::Char('1'..='3' | 'e' | 'n') if self.mode.at_stake() => {}
            Key::Char('r' | 'f' | 'i') if self.mode.duel().is_some() => {}
            Key::Char('k') if !self.may_change_mode() => {}
            Key::Char('r') => self.restart(),
            Key::Enter if finished => {
                ctx.sound.play(Cue::Accept);
                self.restart();
            }
            Key::Char('m') if finished && self.can_compare() => {
                ctx.sound.play(Cue::Accept);
                self.compare(ctx);
            }
            Key::Char('1') => self.showcase("harbor"),
            Key::Char('2') => self.showcase("canyon"),
            Key::Char('3') => self.showcase("plateau"),
            Key::Char('e') => {
                let track = eval_track(self.eval_index);
                self.eval_index = (self.eval_index + 1) % EVAL_TRACKS;
                self.change_track(track);
            }
            Key::Char('n') => {
                let seed = sample_train_seed(&mut self.rng);
                self.change_track(train_track(seed, &TrackParams::default()));
            }
            Key::Char('c') if self.options.from_above => self.follow = !self.follow,
            Key::Char('c') => {
                self.options.camera = self.options.camera.next();
                self.look_as_chosen();
            }
            Key::Char('t') => self.options.from_above = !self.options.from_above,
            Key::Char('v') if !self.options.from_above || self.game.is_some() => {
                self.options.variant = self.options.variant.next();
                self.look_as_chosen();
            }
            Key::Char('k') if self.mode.at_stake() => self.stop_the_clock(),
            Key::Char('k') => self.start_the_clock(),
            Key::Char('f') => {
                self.show_ghost = !self.show_ghost;
                if self.mode.clock().is_some() {
                    self.notify(toggle_text("Fantasma", self.show_ghost));
                }
            }
            Key::Char('i') => {
                self.show_rival = !self.show_rival;
                if self.mode.clock().is_some() {
                    let text = if self.rival.is_some() {
                        toggle_text("Fantasma de la IA", self.show_rival)
                    } else {
                        "La IA aún no sabe este circuito".to_owned()
                    };
                    self.notify(text);
                }
            }
            Key::Char('g') => self.show_rays = !self.show_rays,
            Key::F(3) => self.set_diagnostics(!self.diagnostics),
            Key::Char('l') => {
                if let Some(game) = &mut self.game {
                    game.auto_light = false;
                    let light = !game.world.light_mode();
                    game.world.set_light_mode(light);
                }
            }
            Key::Tab => self.set_autopilot(!self.options.autopilot),
            Key::Char('h') => self.show_help = true,
            _ => {}
        }
    }

    fn showcase(&mut self, key: &str) {
        let track = showcase_track(key).ok_or_else(|| format!("No existe el circuito «{key}»"));
        self.change_track(track);
    }

    /// Stop the game and ask what to do. Once it is over there is nothing to stop.
    pub(super) fn pause_game(&mut self) {
        if self.pause.is_none() && !self.mode.finished() {
            let settings = self.home.is_some();
            self.pause = Some(Choices::paused(settings, self.options.from_menu));
        }
    }

    pub(super) fn choose(&mut self, choice: Choice, ctx: &mut Context) {
        match choice {
            Choice::Resume => self.pause = None,
            Choice::Restart | Choice::Repeat => {
                self.pause = None;
                self.restart();
            }
            Choice::Settings => self.opening_settings = true,
            Choice::Compare => self.compare(ctx),
            Choice::OtherTrack => self.leave(Some(Wish::OtherTrack), ctx),
            Choice::NextTrack => self.leave(Some(Wish::NextTrack), ctx),
            Choice::Rules => self.leave(Some(Wish::Rules), ctx),
            Choice::Quit | Choice::Menu => self.leave(None, ctx),
        }
    }

    fn leave(&mut self, wish: Option<Wish>, ctx: &mut Context) {
        if let Some(title) = self.previous_title.take() {
            ctx.window.title = title;
        }
        match wish {
            Some(wish) => ctx.close_for(wish),
            None => ctx.close(),
        }
    }

    /// The map of where the best lap wins and loses against the AI.
    fn compare(&mut self, ctx: &mut Context) {
        let ai = self.rival.as_ref();
        let laps = self.mode.clock().and_then(|clock| clock.matching_laps(ai));
        let Some((best, ai)) = laps else {
            return;
        };
        let mut map = LossesScreen::new(&self.options.track, &best.lap, ai);
        if let Some(home) = &self.home {
            let options = self.options.clone();
            map = map.with_practice(home, options, best.clone(), ai.clone());
            // The options can be changed from there too.
            self.settings_before = Some(Settings::load(&home.settings()));
        }
        ctx.open(Box::new(map));
    }

    /// The options, over the picture of the paused game.
    pub(super) fn open_settings(&mut self, picture: &Surface, ctx: &mut Context) {
        if let Some(home) = &self.home {
            self.settings_before = Some(Settings::load(&home.settings()));
            let options = MenuScreen::options_over(home.clone(), picture.clone());
            ctx.open(Box::new(options));
        }
    }

    /// Take what the player has just changed in the options, and only that.
    pub(super) fn take_settings(&mut self) {
        let (Some(before), Some(home)) = (self.settings_before.take(), &self.home) else {
            return;
        };
        let now = Settings::load(&home.settings());
        self.options.take_changes(&before, &now);
        if now.keys != before.keys {
            self.tips.keys = now.keys;
            self.help = None;
        }
        if now.tips_done != before.tips_done {
            self.tips = Tips::new(now.tips_done, now.keys);
        }
        self.look_as_chosen();
    }

    /// Give the 3D view what the options say.
    fn look_as_chosen(&mut self) {
        let DriveOptions {
            camera,
            variant,
            shakes,
            ..
        } = self.options;
        if let Some(game) = &mut self.game {
            game.world.set_variant(variant);
            game.shakes = shakes;
            if game.camera() != camera {
                game.set_camera(camera);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::keys::{Action, Keys};
    use crate::screens::viewer::help::RACE_ROWS;

    /// A key with a use on a screen where the player drives cannot be one to drive with too.
    #[test]
    fn the_keys_in_the_help_cannot_be_chosen_to_drive_with() {
        let rows = HELP.iter().skip(2).chain(RACE_ROWS.iter().skip(2));
        for (names, _) in rows {
            for name in names.split(' ') {
                // "Esc o P": the keys are in capitals.
                let mut letters = name.chars();
                let (Some(letter), None) = (letters.next(), letters.next()) else {
                    continue;
                };
                if !letter.is_lowercase() {
                    let key = Key::Char(letter.to_ascii_lowercase());
                    let taken = Keys::default().assign(Action::Brake, key);
                    assert!(taken.is_err(), "{names}");
                }
            }
        }
    }
}
