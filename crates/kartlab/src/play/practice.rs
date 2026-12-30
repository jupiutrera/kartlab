//! Going over one stretch of a circuit again and again, against the player's own lap: the one
//! where the AI takes most time from them.
//!
//! An attempt starts already moving, a few seconds before the stretch and just where the player
//! was on that lap, so that their ghost starts from the same place. The time goes from one end
//! of the stretch to the other. Nothing here is saved, and it never is a lap for the record.

use kart_core::kart::DT;
use kart_core::math::wrap_angle;
use kart_core::race::{Racer, Start};
use kart_core::timetrial::Record;
use kart_core::track::Track;

use super::rival::{Stretch, hundredths};

/// An attempt starts this long before the stretch (s), or a bit more, up to the second time,
/// if the player was not on the road there.
const RUN_UP: (f64, f64) = (3.0, 6.0);
const RUN_UP_STEP: f64 = 0.25;
/// Slower than this (m/s) is no way to arrive at a stretch.
const MIN_SPEED: f64 = 5.0;
/// From the end of an attempt to the next one (s).
const REST: f64 = 1.6;

/// The best lap of a time trial.
#[derive(Clone, Debug)]
pub struct BestLap {
    pub lap: Record,
    /// The one driven just before it: its end is how the player came to the line. `None` for the
    /// lap that starts from standstill.
    pub before: Option<Record>,
}

/// A lap and a time of it, which is where one of the ghosts is.
pub type Moment<'a> = (&'a Record, f64);

impl BestLap {
    /// Where the player was `time` seconds after the line, or before it if negative.
    fn at(&self, time: f64) -> Moment<'_> {
        match &self.before {
            Some(before) if time < 0.0 => (before, before.lap_time + time),
            _ => (&self.lap, time.max(0.0)),
        }
    }

    /// Metres from the line at that time, negative before it.
    fn distance_at(&self, time: f64, length: f64) -> f64 {
        let (lap, t) = self.at(time);
        let samples = lap.samples();
        let next = samples.partition_point(|sample| sample.t <= t);
        let (a, b) = (
            &samples[next.saturating_sub(1)],
            &samples[next.min(samples.len() - 1)],
        );
        let share = if b.t > a.t {
            (t - a.t) / (b.t - a.t)
        } else {
            0.0
        };
        let d = a.d + (b.d - a.d) * share;
        if std::ptr::eq(lap, &self.lap) {
            d
        } else {
            d - length
        }
    }

    /// How a kart starts there: in the same place and at the same speed. And whether that is on
    /// the road and on its way.
    fn start_at(&self, time: f64, track: &Track) -> (Start, bool) {
        let (lap, t) = self.at(time);
        let (x, y, heading) = lap.pose_at(t);
        let near = track.index_at(self.distance_at(time, track.length));
        let position = track.locate_following(x, y, Some(near));
        let step = 2.0 * DT;
        let (later_x, later_y, _) = lap.pose_at(t + step);
        let speed = ((later_x - x) * heading.cos() + (later_y - y) * heading.sin()) / step;
        let (_, _, road) = track.pose_at(position.s, 0.0);
        let start = Start {
            s: position.s,
            lateral: position.lateral,
            heading_offset: wrap_angle(heading - road),
            speed,
        };
        let good = position.lateral.abs() <= track.half_width && speed >= MIN_SPEED;
        (start, good)
    }
}

/// What has just happened in an attempt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// The kart comes into the stretch.
    Enter,
    /// And out of it, in `time` seconds.
    Done {
        time: f64,
        /// The best attempt so far, and faster than the lap.
        best: bool,
        /// As fast as the AI, for the first time.
        beaten: bool,
    },
}

#[derive(Clone, Debug)]
pub struct Practice {
    pub zone: Stretch,
    /// Its place among those where most time is lost, from 1.
    pub number: usize,
    /// What the player took on their lap, and what the AI takes (s).
    pub mine: f64,
    pub ai: f64,
    /// The number of this attempt, from 1.
    pub attempt: u32,
    /// The fastest attempt.
    pub best: Option<f64>,
    lap: BestLap,
    ai_lap: Record,
    length: f64,
    start: Start,
    /// Where that is, on the lap of the player and on that of the AI (s after the line).
    from: f64,
    ai_from: f64,
    /// And in metres after the line.
    at: f64,
    /// Where the last step left the kart (m after the line), and how long the attempt has gone on.
    distance: f64,
    clock: f64,
    /// When the kart came into the stretch, and when it left it.
    entered: Option<f64>,
    left: Option<f64>,
}

impl Practice {
    pub fn new(track: &Track, zone: Stretch, number: usize, lap: BestLap, ai_lap: Record) -> Self {
        let length = track.length;
        // As they are compared: the ends of a lap are its line.
        let time = |lap: &Record, d: f64| match d {
            d if d <= 0.0 => 0.0,
            d if d >= length => lap.lap_time,
            d => lap.time_at(d),
        };
        let arrival = time(&lap.lap, zone.from);
        let mine = time(&lap.lap, zone.to) - arrival;
        let (from, start) = run_up(&lap, arrival, track);
        let at = lap.distance_at(from, length);
        let ai_from = if at < 0.0 {
            ai_lap.time_at(length + at) - ai_lap.lap_time
        } else {
            time(&ai_lap, at)
        };
        let mut practice = Self {
            zone,
            number,
            mine,
            ai: mine - zone.lost,
            attempt: 1,
            best: None,
            lap,
            ai_lap,
            length,
            start,
            from,
            ai_from,
            at,
            distance: at,
            clock: 0.0,
            entered: None,
            left: None,
        };
        practice.begin();
        practice
    }

    /// Start an attempt. Where the kart goes, and how fast.
    pub fn begin(&mut self) -> Start {
        if self.left.is_some() {
            self.attempt += 1;
        }
        (self.distance, self.clock, self.left) = (self.at, 0.0, None);
        self.entered = (self.at >= self.zone.from).then_some(0.0);
        self.start
    }

    /// Account for one physics step.
    pub fn follow(&mut self, racer: &Racer) -> Option<Event> {
        let before = self.distance;
        self.distance = self.at + racer.progress.distance;
        self.clock += DT;
        // The moment of the step at which it went over a line.
        let over = |line: f64| {
            let past = (self.distance - line) / (self.distance - before);
            (before < line && line <= self.distance).then_some(self.clock - past * DT)
        };
        let Some(entered) = self.entered else {
            self.entered = over(self.zone.from);
            return self.entered.map(|_| Event::Enter);
        };
        if self.left.is_some() {
            return None;
        }
        self.left = over(self.zone.to);
        let time = self.left? - entered;
        let faster = |than: f64| hundredths(time) < hundredths(than);
        let best = self.best.is_none_or(faster) && faster(self.mine);
        let as_the_ai = |time: f64| hundredths(time) <= hundredths(self.ai);
        let beaten = as_the_ai(time) && !self.best.is_some_and(as_the_ai);
        self.best = Some(self.best.map_or(time, |best| best.min(time)));
        Some(Event::Done { time, best, beaten })
    }

    /// The time in the stretch: running, or the one it ended with.
    pub fn time(&self) -> f64 {
        let entered = self.entered.unwrap_or(self.clock);
        self.left.unwrap_or(self.clock) - entered
    }

    /// How long ago the attempt ended (s).
    pub fn age(&self) -> Option<f64> {
        self.left.map(|left| self.clock - left)
    }

    /// Time for the next attempt.
    pub fn is_over(&self) -> bool {
        self.age().is_some_and(|age| age >= REST)
    }

    /// Where the player was on their lap at this moment of the attempt.
    pub fn my_ghost(&self) -> Moment<'_> {
        self.lap.at(self.from + self.clock)
    }

    /// Where the AI is: it goes past the start of the attempt at the same time as the player.
    pub fn ai_ghost(&self) -> Moment<'_> {
        let time = self.ai_from + self.clock;
        let before = if time < 0.0 {
            self.ai_lap.lap_time
        } else {
            0.0
        };
        (&self.ai_lap, before + time)
    }

    /// The lines where the time starts and stops, as arc positions.
    pub fn lines(&self) -> [f64; 2] {
        [self.zone.from, self.zone.to % self.length]
    }
}

/// When the attempts at a stretch that starts at `arrival` seconds of the lap start, and how.
fn run_up(lap: &BestLap, arrival: f64, track: &Track) -> (f64, Start) {
    let mut before = RUN_UP.0;
    while before <= RUN_UP.1 {
        let time = arrival - before;
        if time <= 0.0 && lap.before.is_none() {
            return (0.0, lap.start_at(0.0, track).0); // the lap started from standstill
        }
        let (start, good) = lap.start_at(time, track);
        if good {
            return (time, start);
        }
        before += RUN_UP_STEP;
    }
    // Never on the road: on its edge, and moving.
    let time = arrival - RUN_UP.0;
    let (start, _) = lap.start_at(time, track);
    let edge = track.half_width - 1.0;
    let start = Start {
        lateral: start.lateral.clamp(-edge, edge),
        heading_offset: 0.0,
        speed: start.speed.max(MIN_SPEED),
        ..start
    };
    (time, start)
}
