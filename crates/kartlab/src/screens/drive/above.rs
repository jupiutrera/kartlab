//! The view from above of a game driven by hand: the track, the karts, and the data in two
//! panels.

use std::sync::Arc;

use kart_core::track::Track;
use kart_render::hud::{Hud, format_delta};
use kart_render::palette::rgb;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::topdown::{TopDownView, TopKart};
use kart_render::ui::{self, Text, fmt_clock};
use kart_render::{CANVAS_H, CANVAS_W, font};

use super::mode::Mode;
use super::{DriveScreen, practice};
use crate::app::Context;
use crate::panels::racehud;
use crate::play::choices::kart_color;

/// Smoothing of the camera that follows the kart (1/s)...
const CAMERA_RESPONSE: f64 = 4.0;
/// ...which aims this many seconds ahead of it.
const CAMERA_LEAD: f64 = 0.6;
/// The ghosts: the first one, and all the others.
const GHOST_INKS: [u8; 2] = [47, 41];
/// How long a message stays (s).
const MESSAGE_SECONDS: f64 = 4.0;
/// Usual height of the big lettering, below the panels.
const SIGN_Y: i32 = 105;
/// The bottom of a tip: above the messages.
const TIP_ABOVE: i32 = 154;

/// The view, with a HUD of its own that only keeps track of the panels.
pub(super) struct Above {
    pub view: TopDownView,
    hud: Hud,
}

impl Above {
    pub fn new(track: &Arc<Track>) -> Self {
        Self {
            view: TopDownView::new(track, (CANVAS_W, CANVAS_H)),
            hud: Hud::new(track),
        }
    }
}

impl DriveScreen {
    /// North-up camera that eases towards a point ahead of the kart.
    fn follow_kart(&mut self, dt: f64) {
        let kart = &self.racer.kart;
        let k = 1.0 - (-CAMERA_RESPONSE * dt).exp();
        let (x, y) = self.focus;
        self.focus = (
            x + (kart.x + kart.vx * CAMERA_LEAD - x) * k,
            y + (kart.y + kart.vy * CAMERA_LEAD - y) * k,
        );
    }

    pub(super) fn draw_above(&mut self, canvas: &mut Surface, ctx: &Context) {
        self.follow_kart(self.game_time(ctx));
        let Some(mut above) = self.above.take() else {
            return;
        };
        let racer = &self.racer;
        let mut kart = racer.kart;
        kart.x += kart.vx * self.ahead;
        kart.y += kart.vy * self.ahead;
        let sparks = self.sparks();
        let mut karts = vec![TopKart {
            drift: sparks.as_ref(),
            road: racer.level_z(),
            ..TopKart::new(kart, kart_color(self.options.kart_ramp))
        }];
        let inks = GHOST_INKS
            .into_iter()
            .chain(std::iter::repeat(GHOST_INKS[1]));
        karts.extend(self.ghosts().zip(inks).filter_map(|(ghost, ink)| {
            let visual = ghost.visual.as_ref()?;
            Some(TopKart {
                road: visual.ground,
                ..TopKart::new(visual.kart, rgb(ink))
            })
        }));
        above.view.draw(
            canvas,
            &karts,
            self.focus,
            self.follow,
            self.trail.make_contiguous(),
        );
        above.hud.begin_frame();
        // Below the bar of the duel, which goes away at the end.
        let dueling = self.mode.duel().is_some_and(|race| !race.duel.is_over());
        let top = if dueling { 27 } else { 3 };
        self.draw_lap(canvas, &mut above.hud, top);
        self.draw_state(canvas, &mut above.hud, top, ctx);
        let results_up = self.draw_round(canvas, &mut above.hud, Some(SIGN_Y));
        if let Some(age) = self.wrong_way.age() {
            racehud::wrong_way(canvas, &mut above.hud, age, Some(SIGN_Y));
        } else {
            racehud::tip(canvas, &mut above.hud, &self.tips, TIP_ABOVE);
        }
        if !results_up {
            self.draw_message(canvas, ctx.now);
        }
        self.draw_over(canvas);
        self.above = Some(above);
    }

    /// On the left, the lap.
    fn draw_lap(&self, canvas: &mut Surface, hud: &mut Hud, top: i32) {
        let rows = self.lap_rows();
        let w = 84;
        // A long name takes two or three lines.
        let name = font::wrap_clip(&self.track().name, w - 8, 3, 1);
        let h = 5 + 9 * (name.len() + rows.len()) as i32;
        ui::plate(canvas, hud.reserve(Rect::new(3, top, w, h)), ui::SLATE);
        let mut y = top + 4;
        for line in &name {
            ui::text(canvas, line, 7, y, ui::WHITE);
            y += 9;
        }
        for (label, value, ink) in &rows {
            ui::text(canvas, label, 7, y, ui::STONE_LIGHT);
            Text::new(value)
                .ink(*ink)
                .right()
                .tabular()
                .draw(canvas, 3 + w - 4, y);
            y += 9;
        }
    }

    fn lap_rows(&self) -> Vec<practice::Row> {
        let racer = &self.racer;
        let mut rows: Vec<practice::Row> = Vec::new();
        // The panel of the duel and the results have the laps.
        if let Mode::Practice(attempt) = &self.mode {
            let (time, ink) = practice::time(attempt);
            rows.push(("INTENTO", attempt.attempt.to_string(), ui::TEXT));
            rows.push(("TIEMPO", time, ink));
            rows.extend(practice::rows(attempt));
        } else if self.mode.duel().is_none() && !self.mode.finished() {
            let lap = match self.mode.round() {
                Some(round) => format!("{}/{}", racer.laps() + 1, round.session.laps),
                None => (racer.laps() + 1).to_string(),
            };
            rows.push(("VUELTA", lap, ui::TEXT));
            rows.push(("TIEMPO", fmt_clock(Some(racer.lap_time())), ui::TEXT));
        }
        let gold = |time: Option<f64>| time.map_or(ui::STONE, |_| ui::YELLOW);
        if !self.mode.at_stake() {
            let (last, best) = (racer.lap_times.last().copied(), racer.best_lap());
            rows.push(("ÚLTIMA", fmt_clock(last), ui::STONE_LIGHT));
            rows.push(("MEJOR", fmt_clock(best), gold(best)));
        }
        let speed = format!("{:.0}", racer.speed().abs() * 3.6);
        rows.push(("KM/H", speed, ui::TEXT));
        rows.push(if racer.on_grass() {
            ("SUELO", "hierba".to_owned(), ui::ORANGE)
        } else {
            ("SUELO", "asfalto".to_owned(), ui::STONE_LIGHT)
        });
        if let Mode::Clock(clock) = &self.mode {
            let trial = clock.hud(self.rival.as_ref());
            let gap = trial
                .delta
                .map_or_else(|| "-:--,--".to_owned(), format_delta);
            rows.push(("DIF.", gap, ui::TEXT));
            rows.push(("RÉCORD", fmt_clock(trial.record), gold(trial.record)));
            if let Some(goal) = trial.goal {
                rows.push(match goal.time {
                    Some(time) => (goal.name, fmt_clock(Some(time)), goal.ink),
                    None => ("Medalla", "Oro".to_owned(), goal.ink),
                });
            }
        }
        rows
    }

    /// On the right, who drives and how it is seen. After a while it leaves.
    fn draw_state(&mut self, canvas: &mut Surface, hud: &mut Hud, top: i32, ctx: &Context) {
        let camera = if self.follow {
            "Cámara: seguimiento"
        } else {
            "Cámara: circuito"
        };
        let label = self.who_drives();
        let shown = self.data_in(format!("{label} {camera}"), ctx.now);
        if shown <= 0.0 {
            return;
        }
        let mut state = vec![
            (label.to_owned(), ui::YELLOW),
            (camera.to_owned(), ui::STONE_LIGHT),
        ];
        if let Some(fps) = ctx.fps.filter(|&fps| fps > 0.0) {
            state.push((format!("{fps:.0} fps"), ui::STONE_LIGHT));
        }
        if !self.show_help {
            state.push(("H: ayuda".to_owned(), ui::STONE_LIGHT));
        }
        let width = state
            .iter()
            .map(|(text, _)| ui::measure(text))
            .max()
            .unwrap_or(0)
            + 10;
        let height = 5 + 9 * state.len() as i32;
        let out = (1.0 - shown) * f64::from(width + 3);
        let x = CANVAS_W - 3 - width + out.round_ties_even() as i32;
        ui::plate(
            canvas,
            hud.reserve(Rect::new(x, top, width, height)),
            ui::SLATE,
        );
        for ((text, ink), row) in state.iter().zip(0..) {
            ui::text(canvas, text, x + 5, top + 4 + 9 * row, *ink);
        }
    }

    /// The last message, as a plate near the bottom.
    fn draw_message(&self, canvas: &mut Surface, now: f64) {
        let Some((text, Some(since))) = &self.message else {
            return;
        };
        if now - since >= MESSAGE_SECONDS {
            return;
        }
        let text = font::ellipsize(text, 230);
        let w = ui::measure(&text) + 10;
        let plate = Rect::new((CANVAS_W - w) / 2, 158, w, 13);
        ui::plate(canvas, plate, ui::NAVY);
        Text::new(&text)
            .ink(ui::YELLOW)
            .center()
            .draw(canvas, CANVAS_W / 2, 161);
    }
}
