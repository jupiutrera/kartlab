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
use crate::panels::choices::{Choice, Choices};
use crate::panels::overlays::{Standing, standings};
use crate::panels::racehud::{self, Results};
use crate::play::drivers::PolicyDriver;
use crate::play::session::COUNTDOWN_FRAMES;
use crate::play::standings::{HumanRace, classify, gap};
use crate::play::wrongway::WrongWay;
use crate::screens::drive::wall_side;
use crate::sound::{self, Contact, Cue, Music, Ride};

/// A bump at this speed (m/s) is as loud as they get.
const HARD_BUMP: f64 = 8.0;

#[derive(Default)]
pub struct Versus {
    /// `None` until the AI has been loaded.
    pub race: Option<HumanRace>,
    failed: bool,
    /// The buttons under the results.
    ending: Option<Choices>,
    /// The player against a wall, and against another kart.
    wall: Contact,
    kart: Contact,
    pub wrong_way: WrongWay,
}

impl Versus {
    pub fn is_over(&self) -> bool {
        self.race
            .as_ref()
            .is_some_and(|race| race.ended_at.is_some())
    }

    /// One step of the race, and what is heard of it.
    fn advance(&mut self, shared: &mut Shared) {
        let (input, cues, game) = (shared.controls, &mut shared.cues, &mut shared.game);
        let Some(race) = &mut self.race else {
            return;
        };
        cues.extend(sound::countdown(race.frame, COUNTDOWN_FRAMES));
        let (laps, sweep) = (race.me().laps_done(), race.drift);
        if let Some(level) = race.step(input) {
            cues.push(Cue::Charge(level));
        }
        if race.manual() {
            self.wrong_way.follow(&race.human);
        } else {
            self.wrong_way = WrongWay::default();
        }
        let tips = &mut shared.tips;
        if !race.manual() {
            tips.restart();
        } else if race.steps == 0 {
            tips.wait_for_the_start();
        } else {
            tips.follow(&race.human, input.throttle, &sweep, &race.drift);
        }
        let step = u64::from(race.steps);
        cues.extend(sound::sweep_cue(&sweep, &race.drift));
        if race.human.wall_hit && self.wall.is_blow(step) {
            let force = sound::speed_of(&race.human);
            cues.push(Cue::Wall(force));
            game.blow(wall_side(&race.human), f64::from(force));
        }
        if let Some(strike) = race.struck.filter(|_| self.kart.is_blow(step)) {
            let force = (strike.speed / HARD_BUMP).min(1.0);
            cues.push(Cue::Bump(force as f32));
            game.blow((strike.x, strike.y, race.human.level_z()), force);
        }
        let (me, all) = (race.me(), race.options.laps);
        if me.laps_done() > laps && laps < all {
            cues.push(match all - me.laps_done().min(all) {
                0 => Cue::Finish,
                1 => Cue::LastLap,
                _ => Cue::Lap,
            });
        }
    }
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
        self.advance(shared);
        false
    }

    fn restart(&mut self, shared: &mut Shared) {
        shared.tips.restart();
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
            drift: manual.then(|| race.sparks()),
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
        let me = race.me();
        // How far each one is from the player; the lap is in the bar.
        let notes: Vec<String> = order
            .iter()
            .map(|&i| match &race.entrants[i] {
                e if e.finished() => "META".to_owned(),
                e if e.human => String::new(),
                e => gap(e, me).map_or("-,- s".to_owned(), |gap| {
                    format!("{} s", ui::fmt_decimal(gap, 1))
                }),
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
            let look = if banner.is_good() { GOLD } else { AMBER };
            racehud::banner(canvas, hud, banner.text(), t - since, look, None);
        }
        if let Some(age) = self.wrong_way.age() {
            racehud::wrong_way(canvas, hud, age, None);
        } else {
            racehud::tip(canvas, hud, &shared.tips, racehud::TIP_BOTTOM);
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
                goals: &[],
            };
            let mut next = self.ending.take().unwrap_or_else(|| {
                Choices::over(if shared.from_menu {
                    vec![
                        Choice::Repeat,
                        Choice::NextTrack,
                        Choice::Rules,
                        Choice::Menu,
                    ]
                } else {
                    vec![Choice::Repeat, Choice::Quit]
                })
            });
            let card = racehud::results(canvas, hud, &results, &mut next, race.results_age());
            self.ending = card.map(|_| next);
        }
    }

    fn ending(&mut self) -> Option<&mut Choices> {
        self.ending.as_mut()
    }

    fn key(&mut self, key: Key, shared: &mut Shared) -> bool {
        match key {
            Key::Char('s') => {} // it brakes here; slow motion is for the other modes
            Key::Enter if self.is_over() => {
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

    fn ride(&mut self) -> Option<Ride> {
        let race = self.race.as_ref()?;
        let sweep = race.manual().then_some(&race.drift);
        Some(sound::ride_of(&race.human, race.controls.1, sweep))
    }

    fn music(&self) -> Music {
        let Some(race) = &self.race else {
            return Music::Silence;
        };
        let (done, laps) = (race.me().laps_done(), race.options.laps);
        if race.counting() || race.ended_at.is_some() || race.me().finished() {
            Music::Silence
        } else {
            Music::of_lap(done + 1, laps)
        }
    }

    fn brain_side(&self) -> Side {
        Side::Right // the standings take the left edge
    }
}
