//! You against AI karts: the rules are [`HumanRace`]; this draws them and reads the keys.

use kart_render::bigtext::{AMBER, GOLD};
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::surface::Surface;
use kart_render::ui;
use kart_render::visual::KartVisual;

use super::scene::{Scene, Shared, Shot};
use crate::app::Key;
use crate::panels::brain::Side;
use crate::panels::overlays::{Standing, standings};
use crate::panels::racehud::{self, Results};
use crate::play::Banner;
use crate::play::drivers::PolicyDriver;
use crate::play::session::COUNTDOWN_FRAMES;
use crate::play::standings::{HumanRace, classify};

#[derive(Default)]
pub struct Versus {
    /// `None` until the AI has been loaded.
    pub race: Option<HumanRace>,
    failed: bool,
}

impl Scene for Versus {
    fn default_camera(&self, _shared: &Shared) -> CameraKind {
        CameraKind::Chase
    }

    fn update(&mut self, shared: &mut Shared) -> bool {
        if self.race.is_none()
            && let Some(version) = shared.best(&mut self.failed)
        {
            let track = shared.track.clone();
            match HumanRace::new(track, &version, &shared.config, shared.versus) {
                Ok(race) => self.race = Some(race),
                Err(error) => {
                    self.failed = true;
                    shared.notify(error);
                }
            }
            shared.game.reset_cameras();
        }
        false
    }

    fn step(&mut self, shared: &mut Shared) -> bool {
        if let Some(race) = &mut self.race {
            race.step(shared.controls);
        }
        false
    }

    fn restart(&mut self, _shared: &mut Shared) {
        *self = Self::default(); // `update` puts the grid together again
    }

    fn shot(&self, shared: &Shared) -> Option<Shot> {
        let race = self.race.as_ref()?;
        let racer = &race.human;
        let manual = race.manual();
        let ramp = shared.versus.kart_ramp;
        let mut karts = vec![KartVisual {
            kart: racer.kart,
            ramp,
            on_grass: racer.on_grass(),
            throttle: race.controls.1,
            drift: manual.then_some(race.drift),
            ground: racer.level_z(),
            ..KartVisual::default()
        }];
        for (driver, entrant) in race.drivers.iter().zip(&race.entrants[1..]) {
            karts.push(KartVisual {
                label: (!race.counting()).then(|| entrant.name.clone()),
                ..driver.visual()
            });
        }
        let me = race.me();
        let laps = shared.versus.laps;
        let label = if manual {
            "Carrera contra la IA"
        } else {
            "Piloto automático"
        };
        let collisions = if shared.versus.collisions {
            "Sí"
        } else {
            "No"
        };
        let info = HudInfo {
            laps: i64::from(me.laps_done().min(laps - 1)),
            lap_time: me.lap_time_at(race.time()),
            best_lap: me.best_lap(),
            speed: racer.speed(),
            label: label.to_owned(),
            ramp,
            extra: vec![
                shared.track.name.clone(),
                format!(
                    "{}, {}",
                    ui::plural(u64::from(laps), "vuelta", "vueltas"),
                    shared.versus.difficulty.label
                ),
                format!("Colisiones: {collisions}"),
            ],
            // The race HUD shows the laps and times.
            lap_panel: false,
            // The mode panel is only for the countdown, the pause and the help.
            label_panel: race.counting() || shared.interrupted,
            ..HudInfo::default()
        };
        Some(Shot {
            karts,
            focus: 0,
            info,
        })
    }

    fn overlays(&mut self, canvas: &mut Surface, shared: &mut Shared) {
        let Some(race) = &self.race else {
            return;
        };
        let hud = &mut shared.game.hud;
        let laps = shared.versus.laps;
        let t = race.time();
        let order = classify(&race.entrants);
        let notes: Vec<String> = order
            .iter()
            .map(|&i| {
                let e = &race.entrants[i];
                if e.finished() {
                    "META".to_owned()
                } else {
                    format!("{}/{laps}", (e.laps_done() + 1).min(laps))
                }
            })
            .collect();
        let rows: Vec<Standing> = order
            .iter()
            .zip(&notes)
            .map(|(&i, note)| Standing {
                ramp: race.entrants[i].ramp,
                label: &race.entrants[i].name,
                note,
            })
            .collect();
        standings(
            canvas,
            hud,
            &rows,
            (3, 3),
            order.iter().position(|&i| i == 0),
        );
        let me = race.me();
        let total = race.entrants.len();
        racehud::position(canvas, hud, race.place, total, t - race.place_since);
        racehud::lap_counter(
            canvas,
            hud,
            (i64::from((me.laps_done() + 1).min(laps)), i64::from(laps)),
            &ui::fmt_clock(Some(race.ended_at.unwrap_or(t))),
            &ui::fmt_clock(Some(me.lap_time_at(race.ended_at.unwrap_or(t)))),
            me.best_lap()
                .map(|best| ui::fmt_clock(Some(best)))
                .as_deref(),
        );
        racehud::countdown(
            canvas,
            hud,
            i64::from(race.frame),
            i64::from(COUNTDOWN_FRAMES),
            60,
            None,
        );
        if let Some((banner, since)) = race.banner {
            let look = match banner {
                Banner::Finish => GOLD,
                Banner::LastLap => AMBER,
            };
            racehud::banner(canvas, hud, banner.text(), t - since, look, None);
        }
        if race.ended_at.is_some() {
            let lines: Vec<(&str, u8)> = race
                .results
                .iter()
                .map(|(text, human)| {
                    let ink = if *human { ui::YELLOW } else { ui::TEXT };
                    (text.as_str(), ink)
                })
                .collect();
            let results = Results {
                title: "Resultados",
                place: Some(race.final_place),
                lines: &lines,
                footer: "Intro repetir, Esc salir",
            };
            racehud::results(canvas, hud, &results, race.results_age());
        }
    }

    fn key(&mut self, key: Key, shared: &mut Shared) -> bool {
        match key {
            Key::Char('s') => {} // it brakes here; slow motion is for the other modes
            Key::Tab => {
                if let Some(race) = &mut self.race {
                    race.autopilot_on = !race.autopilot_on;
                    race.drift.reset();
                }
            }
            Key::Enter if self.race.as_ref().is_some_and(|r| r.ended_at.is_some()) => {
                self.restart(shared);
                shared.game.reset_cameras();
            }
            _ => return false,
        }
        true
    }

    fn drivers(&mut self) -> (&mut [PolicyDriver], usize) {
        let drivers = self.race.as_mut().map(|race| race.drivers.as_mut_slice());
        (drivers.unwrap_or_default(), 0)
    }

    fn brain_side(&self) -> Side {
        Side::Right // the standings take the left edge
    }
}
