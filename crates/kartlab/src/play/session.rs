//! The format of a time trial: a 3-2-1 countdown with the controls frozen, a fixed number of
//! laps and a results table with every lap, the total and whether a lap record fell.
//!
//! The lap record and the ghost are [`kart_core::timetrial`]; this only frames a session
//! around them.

use kart_core::kart::DT;
use kart_render::ui::fmt_clock;

use super::Banner;

pub const TRIAL_LAPS: u32 = 3;
/// 3 s at 60 steps per second.
pub const COUNTDOWN_FRAMES: u32 = 180;
pub const BANNER_SECONDS: f64 = 2.5;
/// After the finish line: the "¡META!" banner first, then the table (s).
pub const RESULTS_DELAY: f64 = 2.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Countdown,
    Racing,
    Finished,
}

/// What a row of the results table is, for its colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Lap,
    Best,
    Total,
    Record,
    Dim,
}

/// One run of `laps` laps. `advance` is called once per physics step.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialSession {
    pub laps: u32,
    /// Steps since the countdown began.
    pub frame: u32,
    /// Steps since the start (controls live).
    pub steps: u32,
    pub lap_times: Vec<f64>,
    /// A lap of this session beat the record.
    pub new_record: bool,
    /// False once the autopilot drove (no records then).
    pub valid: bool,
    /// The banner and the step it appeared on.
    pub banner: Option<(Banner, u32)>,
    pub finished_step: Option<u32>,
}

impl Default for TrialSession {
    fn default() -> Self {
        Self::new(TRIAL_LAPS)
    }
}

impl TrialSession {
    pub fn new(laps: u32) -> Self {
        Self {
            laps,
            frame: 0,
            steps: 0,
            lap_times: Vec::new(),
            new_record: false,
            valid: true,
            banner: None,
            finished_step: None,
        }
    }

    pub fn state(&self) -> State {
        if self.frame < COUNTDOWN_FRAMES {
            State::Countdown
        } else if self.finished_step.is_some() {
            State::Finished
        } else {
            State::Racing
        }
    }

    /// Race time (s): zero during the countdown, then the time since the start.
    pub fn time(&self) -> f64 {
        f64::from(self.steps) * DT
    }

    pub fn total(&self) -> f64 {
        self.lap_times.iter().sum()
    }

    pub fn laps_done(&self) -> u32 {
        self.lap_times.len() as u32
    }

    /// The lap being driven, from 1, never beyond the last.
    pub fn lap_number(&self) -> u32 {
        (self.laps_done() + 1).min(self.laps)
    }

    /// Count one physics step; returns the state the step belongs to.
    pub fn advance(&mut self) -> State {
        let counting = self.state() == State::Countdown;
        self.frame += 1;
        if counting {
            return State::Countdown;
        }
        self.steps += 1;
        self.state()
    }

    /// A lap was completed (the event of `TimeTrial::update`).
    pub fn on_lap(&mut self, lap_time: f64, record: bool, valid: bool) {
        if self.finished_step.is_some() {
            return;
        }
        self.lap_times.push(lap_time);
        self.new_record |= record;
        self.valid &= valid;
        if self.laps_done() >= self.laps {
            self.finished_step = Some(self.steps);
            self.banner = Some((Banner::Finish, self.steps));
        } else if self.laps_done() == self.laps - 1 && self.laps > 1 {
            self.banner = Some((Banner::LastLap, self.steps));
        }
    }

    pub fn banner_age(&self) -> Option<f64> {
        self.banner
            .map(|(_, step)| f64::from(self.steps - step) * DT)
    }

    /// Seconds the results table has been due (negative: not yet).
    pub fn results_age(&self) -> f64 {
        self.finished_step.map_or(-1.0, |step| {
            f64::from(self.steps - step) * DT - RESULTS_DELAY
        })
    }

    /// The rows of the table. `record` is the lap record now on disk, after this session.
    pub fn result_lines(&self, record: Option<f64>) -> Vec<(String, Row)> {
        let best = self.lap_times.iter().copied().reduce(f64::min);
        let mut rows: Vec<(String, Row)> = self
            .lap_times
            .iter()
            .enumerate()
            .map(|(i, &lap)| {
                let is_best = Some(lap) == best && self.lap_times.len() > 1;
                let (mark, row) = if is_best {
                    ("  mejor", Row::Best)
                } else {
                    ("", Row::Lap)
                };
                let time = fmt_clock(Some(lap));
                (format!("Vuelta {}  {time}{mark}", i + 1), row)
            })
            .collect();
        rows.push((
            format!("Total  {}", fmt_clock(Some(self.total()))),
            Row::Total,
        ));
        rows.push(if !self.valid {
            ("Sin récord con piloto automático".into(), Row::Dim)
        } else if self.new_record {
            (format!("Nuevo récord {}", fmt_clock(best)), Row::Record)
        } else if record.is_some() {
            (format!("Récord {}", fmt_clock(record)), Row::Dim)
        } else {
            ("Sin récord".into(), Row::Dim)
        });
        rows
    }
}
