//! Every picked version at once on the same grid, without collisions. The camera follows one of
//! them (the best at first; left and right change it) and a new race starts by itself.

use kart_render::hud::HudInfo;
use kart_render::surface::Surface;
use kart_render::ui;
use kart_render::visual::KartVisual;

use super::scene::{Scene, Shared, Shot, short_label};
use crate::app::Key;
use crate::panels::brain::Side;
use crate::panels::overlays::{Standing, card, countdown, standings, version_name};
use crate::play::drivers::PolicyDriver;
use crate::play::ghosts::GhostRace;
use crate::play::session::COUNTDOWN_FRAMES;
use crate::play::versions::{PROGRESSION_TARGETS, Pick, pick_checkpoints};
use crate::sound::{self, Cue};

const FPS: u32 = 60;
const MAX_SECONDS: u32 = 240;
/// After the winner the next race starts by itself (s).
const RESTART_SECONDS: u32 = 8;
/// How long the winner's card stays (s).
const FINISH_SECONDS: f64 = 4.0;

pub struct Race {
    picks: Vec<u64>,
    /// The versions, the best first; the colour of each is its place here.
    pub race: GhostRace,
    pub focus: usize,
    /// Steps since the countdown began.
    pub frame: u32,
    end: Option<u32>,
    restarting: bool,
    failed: bool,
}

impl Race {
    pub(super) fn new(shared: &Shared) -> Self {
        Self {
            picks: pick_checkpoints(shared.library.steps(), &PROGRESSION_TARGETS),
            race: GhostRace::default(),
            focus: 0,
            frame: 0,
            end: None,
            restarting: false,
            failed: false,
        }
    }

    /// Put every version that loads on the grid, the worst on pole and the best last.
    fn start(&mut self, shared: &mut Shared) {
        let mut drivers = Vec::new();
        for &steps in self.picks.iter().rev() {
            if let Ok(version) = shared.library.load(Pick::Steps(steps)) {
                drivers.extend(shared.driver(version, drivers.len()));
            }
        }
        if drivers.is_empty() {
            self.failed = true;
            shared.notify("No se pudo cargar la IA");
        }
        self.focus = self.focus.min(drivers.len().saturating_sub(1));
        self.race = GhostRace::new(drivers, shared.laps);
        self.frame = 0;
        self.end = None;
        self.restarting = false;
        shared.game.reset_cameras();
    }

    /// Follow the kart `delta` places further down the grid list, round the ends.
    fn follow(&mut self, delta: isize) {
        let count = self.race.drivers.len().max(1) as isize;
        self.focus = (self.focus as isize + delta).rem_euclid(count) as usize;
    }
}

impl Scene for Race {
    fn update(&mut self, shared: &mut Shared) -> bool {
        if self.race.drivers.is_empty() && !self.failed {
            self.start(shared);
        }
        false
    }

    fn step(&mut self, shared: &mut Shared) -> bool {
        if self.race.drivers.is_empty() {
            return false;
        }
        shared
            .cues
            .extend(sound::countdown(self.frame, COUNTDOWN_FRAMES));
        if self.frame >= COUNTDOWN_FRAMES {
            let lap = self.race.lap(self.focus);
            self.race.step();
            if self.end.is_none() && self.race.lap(self.focus) > lap {
                shared.cues.push(Cue::Lap);
            }
            let limit = COUNTDOWN_FRAMES + MAX_SECONDS * FPS;
            if self.end.is_none() && (self.race.is_won() || self.frame + 1 >= limit) {
                self.end = Some(self.frame);
                shared.cues.push(Cue::Finish);
            }
        }
        self.frame += 1;
        let over = self
            .end
            .is_some_and(|end| self.frame - end >= RESTART_SECONDS * FPS);
        let restart = over && !self.restarting;
        self.restarting |= restart;
        restart
    }

    fn faded(&mut self, shared: &mut Shared) {
        self.start(shared);
    }

    fn restart(&mut self, shared: &mut Shared) {
        self.failed = false;
        self.start(shared);
    }

    fn shot(&self, shared: &Shared) -> Option<Shot> {
        let followed = self.race.drivers.get(self.focus)?;
        let entrant = self.race.entrant(self.focus);
        // No labels under the countdown digit: the standings say who is who.
        let racing = self.frame >= COUNTDOWN_FRAMES;
        let karts = self
            .race
            .drivers
            .iter()
            .enumerate()
            .map(|(i, driver)| KartVisual {
                label: racing.then(|| short_label(driver.version.steps)),
                ghost: i != self.focus,
                ..driver.visual()
            })
            .collect();
        let info = HudInfo {
            laps: i64::from(self.race.lap(self.focus) - 1),
            lap_time: entrant.lap_time_at(self.race.time()),
            best_lap: entrant.best_lap(),
            speed: followed.racer().speed(),
            label: "Carrera de versiones".to_owned(),
            extra: vec![
                shared.track.name.clone(),
                ui::plural(u64::from(shared.laps), "vuelta", "vueltas"),
                format!("Sigues a {}", version_name(followed.version.steps)),
            ],
            ramp: followed.ramp,
            // The standings, top left, say the laps.
            lap_panel: false,
            ..HudInfo::default()
        };
        Some(Shot {
            karts,
            focus: self.focus,
            info,
        })
    }

    fn overlays(&mut self, canvas: &mut Surface, shared: &mut Shared) {
        let drivers = &self.race.drivers;
        if drivers.is_empty() {
            return;
        }
        let order = self.race.order();
        let texts: Vec<(String, String)> = order
            .iter()
            .map(|&i| {
                let name = version_name(drivers[i].version.steps);
                (name, format!("{}/{}", self.race.lap(i), shared.laps))
            })
            .collect();
        let rows: Vec<Standing> = order
            .iter()
            .zip(&texts)
            .map(|(&i, (label, note))| Standing {
                ramp: drivers[i].ramp,
                label,
                note,
            })
            .collect();
        let focus = order.iter().position(|&i| i == self.focus);
        standings(canvas, &mut shared.game.hud, &rows, (3, 3), focus);
        countdown(
            canvas,
            &mut shared.game.hud,
            i64::from(self.frame),
            i64::from(COUNTDOWN_FRAMES),
            i64::from(FPS),
        );
        if let Some(end) = self.end {
            let winner = version_name(drivers[order[0]].version.steps);
            let laps = ui::plural(u64::from(shared.laps), "vuelta", "vueltas");
            card(
                canvas,
                &mut shared.game.hud,
                &format!("Ganador: {winner}"),
                &[&format!("{}, {laps}", shared.track.name)],
                f64::from(self.frame - end) / f64::from(FPS),
                FINISH_SECONDS,
            );
        }
    }

    // The camera eases towards the new kart instead of jumping.
    fn key(&mut self, key: Key, _shared: &mut Shared) -> bool {
        match key {
            Key::Left => self.follow(1), // towards the slower versions
            Key::Right => self.follow(-1),
            Key::Home => self.focus = self.race.drivers.len().saturating_sub(1),
            Key::End => self.focus = 0,
            _ => return false,
        }
        true
    }

    fn wheel(&mut self, notches: i32, _shared: &mut Shared) {
        self.follow(-notches as isize);
    }

    fn drivers(&mut self) -> (&mut [PolicyDriver], usize) {
        (&mut self.race.drivers, self.focus)
    }

    fn brain_side(&self) -> Side {
        Side::Right // the standings take the left edge
    }
}
