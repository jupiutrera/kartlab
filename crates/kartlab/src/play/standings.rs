//! The race against the AI: difficulty levels, entrants, standings and the race itself (grid,
//! countdown, contacts, finish). Nothing here draws; the race screen reads this state.

use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::contact::{Body, PairState, START_GRACE, resolve};
use kart_core::drift::DriftState;
use kart_core::env::EnvConfig;
use kart_core::kart::{DT, KartParams};
use kart_core::race::{Racer, Start};
use kart_core::track::Track;
use kart_render::palette::KART_RAMPS;
use kart_render::ui::fmt_clock;

use super::Banner;
use super::drivers::{PolicyDriver, Version};
use super::launch::Launch;
use super::session::{COUNTDOWN_FRAMES, RESULTS_DELAY};

pub const DEFAULT_LAPS: u32 = 3;
pub const DEFAULT_RIVALS: usize = 2;
pub const MAX_RIVALS: usize = 3;
/// The race ends this long after the first AI finishes, if you have not (s).
pub const RACE_TIMEOUT: f64 = 25.0;
/// The gaps are measured at marks on the road this far apart (m): they change now and then, not
/// at every frame.
const SPLIT_EVERY: f64 = 10.0;
/// Start grid: metres behind the line of the first row, between rows and off the centre.
pub const GRID_FIRST: f64 = 4.0;
pub const GRID_ROW: f64 = 7.0;
pub const GRID_SIDE: f64 = 2.4;
/// Results delay when the race ended without you finishing (s).
const RESULTS_DELAY_LOST: f64 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Difficulty {
    pub key: &'static str,
    pub label: &'static str,
    /// How fast the AI goes, as a share of the kart's cruise speed (1 = all it can).
    pub speed: f64,
}

/// A pedal cap barely changes the lap, because the top speed is almost flat from 65 % to
/// full throttle, so the level is a speed limiter instead, or slow motion if it drifts.
pub const DIFFICULTIES: [Difficulty; 4] = [
    Difficulty {
        key: "facil",
        label: "Fácil",
        speed: 0.76,
    },
    Difficulty {
        key: "normal",
        label: "Normal",
        speed: 0.84,
    },
    Difficulty {
        key: "dificil",
        label: "Difícil",
        speed: 0.93,
    },
    Difficulty {
        key: "campeon",
        label: "Campeón",
        speed: 1.0,
    },
];
pub const DEFAULT_DIFFICULTY: &str = "normal";
/// An AI that drifts laps this much faster than the cruise speed.
const DRIFTING_GAIN: f64 = 1.045;

pub fn difficulty_of(key: &str) -> Option<Difficulty> {
    DIFFICULTIES.into_iter().find(|level| level.key == key)
}

/// Arc position (behind the line, so negative) and lateral offset of a grid slot: two karts
/// per row, pole first.
pub fn grid_slot(slot: usize) -> (f64, f64) {
    let side = if slot.is_multiple_of(2) { -1.0 } else { 1.0 };
    (-GRID_FIRST - GRID_ROW * (slot / 2) as f64, side * GRID_SIDE)
}

/// One participant: the player or an AI kart.
#[derive(Clone, Debug, PartialEq)]
pub struct Entrant {
    pub name: String,
    pub ramp: usize,
    pub human: bool,
    /// Length of the track (m).
    pub length: f64,
    pub laps: u32,
    /// Race distance from the start line (m); `length * laps` or more is the finish.
    pub distance: f64,
    pub finish_time: Option<f64>,
    /// Race time at each lap line crossed.
    pub marks: Vec<f64>,
    /// Race time at each mark of [`SPLIT_EVERY`] metres, from the start line.
    splits: Vec<f64>,
}

impl Entrant {
    pub fn new(name: impl Into<String>, ramp: usize, human: bool, length: f64, laps: u32) -> Self {
        Self {
            name: name.into(),
            ramp,
            human,
            length,
            laps,
            distance: 0.0,
            finish_time: None,
            marks: Vec::new(),
            splits: Vec::new(),
        }
    }

    pub fn finished(&self) -> bool {
        self.finish_time.is_some()
    }

    pub fn laps_done(&self) -> u32 {
        self.marks.len() as u32
    }

    /// Take the new race distance at race `time`; returns the laps completed now.
    pub fn update(&mut self, distance: f64, time: f64) -> u32 {
        self.distance = distance;
        while distance >= self.splits.len() as f64 * SPLIT_EVERY {
            self.splits.push(time);
        }
        let mut crossed = 0;
        while self.laps_done() < self.laps
            && distance >= self.length * f64::from(self.laps_done() + 1)
        {
            self.marks.push(time);
            crossed += 1;
        }
        if self.finish_time.is_none() && self.laps_done() >= self.laps {
            self.finish_time = self.marks.last().copied();
        }
        crossed
    }

    pub fn lap_times(&self) -> impl Iterator<Item = f64> {
        let starts = std::iter::once(0.0).chain(self.marks.iter().copied());
        self.marks
            .iter()
            .zip(starts)
            .map(|(end, start)| end - start)
    }

    pub fn best_lap(&self) -> Option<f64> {
        self.lap_times().reduce(f64::min)
    }

    /// Time spent on the current lap at race `time`; once finished, the clock stays on the
    /// last lap.
    pub fn lap_time_at(&self, time: f64) -> f64 {
        match self.finish_time {
            Some(_) => self.lap_times().last().unwrap_or_default(),
            None => (time - self.marks.last().copied().unwrap_or_default()).max(0.0),
        }
    }
}

/// Seconds between two of them, measured where the last one passed: `None` until both have
/// crossed the start line.
pub fn gap(one: &Entrant, other: &Entrant) -> Option<f64> {
    let last = one.splits.len().min(other.splits.len()).checked_sub(1)?;
    Some((one.splits[last] - other.splits[last]).abs())
}

/// Standings, as indices of `entrants`: those who finished by finish time, then the rest by
/// distance driven.
pub fn classify(entrants: &[Entrant]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..entrants.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&entrants[a], &entrants[b]);
        match (a.finish_time, b.finish_time) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            (None, None) => b.distance.total_cmp(&a.distance),
            (x, y) => y.is_some().cmp(&x.is_some()),
        }
    });
    order
}

/// Place (from 1) of `entrants[index]` in the standings.
pub fn place_of(entrants: &[Entrant], index: usize) -> usize {
    1 + classify(entrants)
        .iter()
        .position(|&i| i == index)
        .expect("an entrant of the race")
}

/// The results table as `(text, is_human)` rows: place, name, total time (or the distance
/// left for those who had not finished) and best lap.
pub fn result_lines(entrants: &[Entrant]) -> Vec<(String, bool)> {
    classify(entrants)
        .into_iter()
        .enumerate()
        .map(|(place, i)| {
            let e = &entrants[i];
            let total = match e.finish_time {
                Some(time) => fmt_clock(Some(time)),
                None => format!(
                    "faltan {:.0} m",
                    (e.length * f64::from(e.laps) - e.distance).max(0.0)
                ),
            };
            let best = fmt_clock(e.best_lap());
            let text = format!("{}º  {}  {total}  mejor {best}", place + 1, e.name);
            (text, e.human)
        })
        .collect()
}

/// What the player chose for a race.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaceOptions {
    pub laps: u32,
    pub rivals: usize,
    pub difficulty: Difficulty,
    pub collisions: bool,
    /// The player's kart colour.
    pub kart_ramp: usize,
}

impl Default for RaceOptions {
    fn default() -> Self {
        Self {
            laps: DEFAULT_LAPS,
            rivals: DEFAULT_RIVALS,
            difficulty: DIFFICULTIES[1],
            collisions: true,
            kart_ramp: 0,
        }
    }
}

/// What the player's hands say in one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    pub steer: f64,
    pub throttle: f64,
    /// The drift button.
    pub drift: bool,
}

/// The player's kart touches another one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strike {
    /// How fast they came together (m/s).
    pub speed: f64,
    /// The point between the two.
    pub x: f64,
    pub y: f64,
}

/// A race of the player against AI karts on the same grid: a countdown with everybody
/// frozen, a number of laps and soft bumps between karts (the AI does not see them and
/// recovers on its own).
pub struct HumanRace {
    pub options: RaceOptions,
    pub human: Racer,
    pub drivers: Vec<PolicyDriver>,
    /// The player first, then one per driver.
    pub entrants: Vec<Entrant>,
    /// Steps since the countdown began.
    pub frame: u32,
    /// Steps since the start.
    pub steps: u32,
    /// The player's place, and the race time it last changed.
    pub place: usize,
    pub place_since: f64,
    /// The banner and the race time it appeared.
    pub banner: Option<(Banner, f64)>,
    /// Race time at which the results were fixed.
    pub ended_at: Option<f64>,
    pub results: Vec<(String, bool)>,
    pub final_place: usize,
    pub drift: DriftState,
    pub launch: Launch,
    pub autopilot_on: bool,
    /// `(steer, throttle)` applied to the player's kart in the last step.
    pub controls: (f64, f64),
    /// The hardest touch between the player and another kart in the last step.
    pub struck: Option<Strike>,
    pilot: Autopilot,
    /// How far behind the line the player started.
    origin: f64,
    pairs: Vec<PairState>,
}

impl HumanRace {
    /// Put everybody on the grid: the AI karts ahead, the player on the last row.
    pub fn new(
        track: Arc<Track>,
        version: &Version,
        config: &EnvConfig,
        options: RaceOptions,
    ) -> Result<Self, String> {
        if track.flat_crossings() > 0 {
            return Err("La carrera no admite circuitos con cruces a nivel.".into());
        }
        let params = KartParams::default();
        let cap = (options.difficulty.speed < 1.0)
            .then(|| options.difficulty.speed * params.cruise_speed());
        let ramps = (0..KART_RAMPS.len()).filter(|&r| r != options.kart_ramp);
        let mut drivers = Vec::new();
        for (slot, ramp) in ramps.take(options.rivals).enumerate() {
            let mut driver = PolicyDriver::new(version.clone(), track.clone(), config)?;
            driver.ramp = ramp;
            driver.restart_in_place = true;
            if config.drift && cap.is_some() {
                // Limited, it would come to the corners without the speed it learnt to drift
                // at, and leave the road. In slow motion it drives as well as ever.
                driver.env.racer.pace = options.difficulty.speed / DRIFTING_GAIN;
            } else {
                driver.speed_cap = cap;
            }
            let (s, lateral) = grid_slot(slot);
            driver.place(s, lateral);
            drivers.push(driver);
        }
        let (s, lateral) = grid_slot(drivers.len());
        let start = Start {
            s,
            lateral,
            ..Start::default()
        };
        let length = track.length;
        let mut me = Entrant::new("Tú", options.kart_ramp, true, length, options.laps);
        me.distance = s;
        let mut entrants = vec![me];
        for (k, driver) in drivers.iter().enumerate() {
            let name = format!("IA {}", k + 1);
            let mut ai = Entrant::new(name, driver.ramp, false, length, options.laps);
            ai.distance = driver.race_distance();
            entrants.push(ai);
        }
        Ok(Self {
            human: Racer::new(track.clone(), start),
            pilot: Autopilot::new(&track, &params),
            place: place_of(&entrants, 0),
            place_since: -10.0,
            pairs: vec![PairState::default(); drivers.len()],
            options,
            drivers,
            entrants,
            frame: 0,
            steps: 0,
            banner: None,
            ended_at: None,
            results: Vec::new(),
            final_place: 0,
            drift: DriftState::default(),
            launch: Launch::default(),
            autopilot_on: false,
            controls: (0.0, 0.0),
            struck: None,
            origin: -s,
        })
    }

    pub fn me(&self) -> &Entrant {
        &self.entrants[0]
    }

    pub fn counting(&self) -> bool {
        self.frame < COUNTDOWN_FRAMES
    }

    /// Race time (s).
    pub fn time(&self) -> f64 {
        f64::from(self.steps) * DT
    }

    /// The player is at the wheel (not the autopilot, and the race is not over for them).
    pub fn manual(&self) -> bool {
        !self.autopilot_on && !self.me().finished()
    }

    /// Seconds the results table has been due (negative: not yet).
    pub fn results_age(&self) -> f64 {
        self.ended_at.map_or(-1.0, |ended| {
            let delay = if self.me().finished() {
                RESULTS_DELAY
            } else {
                RESULTS_DELAY_LOST
            };
            self.time() - ended - delay
        })
    }

    /// What the wheels of the player show: their drift or, before the start, their turbo.
    pub fn sparks(&self) -> DriftState {
        self.launch.sparks().unwrap_or(self.drift)
    }

    /// Advance one physics step. Returns the level of the turbo that the player has just won for
    /// the start, if any.
    pub fn step(&mut self, input: Controls) -> Option<usize> {
        if self.counting() {
            let left = COUNTDOWN_FRAMES - self.frame;
            self.frame += 1;
            // A drift button held through the countdown starts no drift until released.
            self.drift.hold = input.drift;
            self.drift.reset();
            let throttle = self.manual() && input.throttle > 0.0;
            return self.launch.wait(throttle, left);
        }
        self.frame += 1;
        self.steps += 1;
        if self.manual() {
            self.controls = (input.steer, input.throttle);
            self.drift.hold = input.drift;
            self.launch.go(&mut self.drift);
            self.human
                .step_drifting(input.steer, input.throttle, &mut self.drift);
        } else {
            self.controls = self.pilot.act(&self.human);
            self.human.step(self.controls.0, self.controls.1);
        }
        for driver in &mut self.drivers {
            driver.step();
        }
        self.struck = None;
        if self.options.collisions && !self.me().finished() && self.ended_at.is_none() {
            self.bump(self.time());
        }
        if self.ended_at.is_none() {
            self.follow(self.time());
        }
        None
    }

    /// Soft contact between the player's kart and each AI kart at race time `t`.
    pub fn bump(&mut self, t: f64) {
        for (driver, state) in self.drivers.iter_mut().zip(&mut self.pairs) {
            let grace = driver.no_contact_until.max(START_GRACE);
            let mine = Body {
                kart: self.human.kart,
                level_z: self.human.level_z(),
                grace_until: START_GRACE,
            };
            let pace = driver.env.racer.pace;
            let mut kart = driver.env.racer.kart;
            (kart.vx, kart.vy) = (kart.vx * pace, kart.vy * pace);
            let theirs = Body {
                kart,
                level_z: driver.env.racer.level_z(),
                grace_until: grace,
            };
            let Some(contact) = resolve(&mine, &theirs, state, t, DT) else {
                continue;
            };
            let (dvx, dvy) = (mine.kart.vx - theirs.kart.vx, mine.kart.vy - theirs.kart.vy);
            let strike = Strike {
                speed: dvx.hypot(dvy),
                x: (mine.kart.x + theirs.kart.x) / 2.0,
                y: (mine.kart.y + theirs.kart.y) / 2.0,
            };
            if self.struck.is_none_or(|last| strike.speed > last.speed) {
                self.struck = Some(strike);
            }
            let [dx, dy] = contact.push_human;
            self.human.displace(dx, dy);
            let [dx, dy] = contact.push_ai;
            driver.env.racer.displace(dx, dy);
            self.human.kart.vx += contact.dv_human[0];
            self.human.kart.vy += contact.dv_human[1];
            driver.env.racer.kart.vx += contact.dv_ai[0] / pace;
            driver.env.racer.kart.vy += contact.dv_ai[1] / pace;
            driver.touch();
        }
    }

    /// Laps, finish, place and the end of the race.
    fn follow(&mut self, t: f64) {
        let distance = self.human.progress.distance - self.origin;
        let crossed = self.entrants[0].update(distance, t);
        for (entrant, driver) in self.entrants[1..].iter_mut().zip(&self.drivers) {
            entrant.update(driver.race_distance(), t);
        }
        let me = self.me();
        if crossed > 0 {
            if me.finished() {
                self.banner = Some((Banner::Finish, t));
            } else if me.laps_done() == self.options.laps - 1 {
                self.banner = Some((Banner::LastLap, t));
            }
        }
        let place = place_of(&self.entrants, 0);
        if place != self.place {
            (self.place, self.place_since) = (place, t);
        }
        let first = self
            .entrants
            .iter()
            .filter_map(|e| e.finish_time)
            .reduce(f64::min);
        let timed_out = first.is_some_and(|first| t - first >= RACE_TIMEOUT);
        if self.me().finished() || timed_out {
            self.ended_at = Some(t);
            self.results = result_lines(&self.entrants);
            self.final_place = place;
        }
    }
}
