//! What goes over both views: the countdown, the banners, the results, the menu of the pause and
//! the help.

use kart_render::bigtext::{AMBER, BRONZE, GOLD, SILVER};
use kart_render::hud::Hud;
use kart_render::surface::Surface;

use super::DriveScreen;
use super::duel;
use super::mode::Mode;
use crate::panels::choices::{Choice, Choices};
use crate::panels::overlays::{draw_help, help_plate};
use crate::panels::racehud::{self, Results};
use crate::play::rival::Medal;
use crate::play::session::{BANNER_SECONDS, COUNTDOWN_FRAMES};

/// The countdown goes this high in the view from above, so that the kart is seen.
const COUNT_Y: i32 = 50;

impl DriveScreen {
    /// The countdown, the banners, the panel of the duel and, at the end, the results. True once
    /// these are up. `sign_y` is the height of the big lettering, if it is not the usual one.
    pub(super) fn draw_round(
        &mut self,
        canvas: &mut Surface,
        hud: &mut Hud,
        sign_y: Option<i32>,
    ) -> bool {
        let Some(round) = self.mode.round() else {
            return false;
        };
        let (session, finished) = (&round.session, round.finished());
        if let Mode::Duel(race) = &self.mode
            && !finished
        {
            duel::panel(canvas, hud, &race.duel, race.gap(&self.racer));
        }
        racehud::countdown(
            canvas,
            hud,
            i64::from(session.frame),
            i64::from(COUNTDOWN_FRAMES),
            60,
            sign_y.map(|_| COUNT_Y),
        );
        let medal = self.mode.clock().and_then(|clock| clock.medal(self.steps));
        if let Some((medal, age)) = medal
            && age < BANNER_SECONDS
        {
            // Of all that happens on the line, the medal is what does not happen every day.
            let look = match medal {
                Medal::Gold => GOLD,
                Medal::Silver => SILVER,
                Medal::Bronze => BRONZE,
            };
            racehud::banner(canvas, hud, medal.shout(), age, look, sign_y);
        } else if let (Some((banner, _)), Some(age)) = (session.banner, session.banner_age())
            && age < BANNER_SECONDS
        {
            let look = if banner.is_good() { GOLD } else { AMBER };
            racehud::banner(canvas, hud, banner.text(), age, look, sign_y);
        }
        finished && self.draw_results(canvas, hud)
    }

    /// The table and the buttons under it. False while the last banner is still up.
    fn draw_results(&mut self, canvas: &mut Surface, hud: &mut Hud) -> bool {
        let ai = self.rival.as_ref();
        let (rows, goals) = match &self.mode {
            Mode::Clock(clock) => (clock.result_rows(ai, self.paths.is_some()), clock.goals(ai)),
            Mode::Duel(race) => (race.result_rows(), Vec::new()),
            Mode::Free | Mode::Practice(_) => return false,
        };
        let lines: Vec<(&str, u8)> = rows
            .iter()
            .map(|(text, ink)| (text.as_str(), *ink))
            .collect();
        let what = Results {
            title: "Resultados",
            place: None,
            lines: &lines,
            goals: &goals,
        };
        let ending = self.mode.round_mut().and_then(|round| round.ending.take());
        let mut next = ending.unwrap_or_else(|| Choices::over(self.after_the_end()));
        let Some(round) = self.mode.round_mut() else {
            return false;
        };
        let age = round.session.results_age();
        let card = racehud::results(canvas, hud, &what, &mut next, age);
        round.ending = card.map(|_| next);
        card.is_some()
    }

    /// What can be done once it is over.
    fn after_the_end(&self) -> Vec<Choice> {
        let mut next = vec![Choice::Repeat];
        if self.can_compare() {
            next.push(Choice::Compare);
        }
        if self.options.from_menu {
            next.extend([Choice::NextTrack, Choice::Menu]);
        } else {
            next.push(Choice::Quit);
        }
        next
    }

    /// Whether there are two laps to compare.
    pub(super) fn can_compare(&self) -> bool {
        let clock = self.mode.clock();
        clock.is_some_and(|clock| clock.matching_laps(self.rival.as_ref()).is_some())
    }

    /// The help or the menu over the game, if one is open.
    pub(super) fn draw_over(&mut self, canvas: &mut Surface) {
        if self.show_help {
            let plate = self.help.take().unwrap_or_else(|| {
                let keys = &self.options.keys;
                let (steering, drifting) = (keys.steering(), keys.drifting());
                let (rows, left) = self.help_rows(&steering, &drifting);
                help_plate(&rows, left)
            });
            draw_help(canvas, &plate);
            self.help = Some(plate);
        } else if let Some(pause) = &mut self.pause
            && !self.opening_settings
        {
            pause.draw_paused(canvas, &self.options.track.name);
        }
    }
}
