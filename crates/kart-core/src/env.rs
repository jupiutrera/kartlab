//! The learning environment: one kart learns to drive from ray sensors.
//!
//! Observation (f32, all in [-1, 1]):
//!
//! - `ray_count` ray distances to the track edges, divided by the ray range ([0, 1]);
//! - forward speed divided by the kart's top speed;
//! - sine and cosine of the heading relative to the track direction;
//! - previous action (steer, throttle);
//! - steering wheel position and lateral (slip) speed (`extra_observations`, on by default:
//!   the wheel moves at a limited rate, so the previous action alone does not tell where it is);
//! - with `drift`: whether the button is down, the side the kart drifts to (0 when it does
//!   not), the turbo earned so far and the turbo left.
//!
//! Action (in [-1, 1]): `[steer, throttle]`; steer > 0 turns left, throttle < 0 brakes and
//! then reverses. With `drift` there is a third one, the drift button: it goes down above
//! `BUTTON`, up below `-BUTTON`, and stays as it was in between. The agent acts every
//! `action_repeat` physics steps (4 x 1/60 s, about 15 Hz) and its action is held in between.
//!
//! Reward per agent step: net progress along the centerline (negative when driving backwards),
//! a bonus per completed lap, a small penalty for jerky steering and a penalty for leaving the
//! track. Raw speed is never rewarded.

use std::sync::Arc;

use serde::Deserialize;

use crate::drift::{DriftParams, DriftState};
use crate::kart::DT;
use crate::race::{Racer, Start};
use crate::rng::Rng;
use crate::sensors::RaySensor;
use crate::track::{Track, TrackParams};
use crate::tracksets::{sample_train_seed, train_track};

/// m/s mapped to 1 in the slip observation.
const LATERAL_SPEED_SCALE: f64 = 5.0;
/// The same for a kart that drifts.
const DRIFT_LATERAL_SCALE: f64 = 12.0;
/// How far the third action has to go to press or release the drift button.
const BUTTON: f64 = 0.25;
/// Radius of the corners in which an episode can start drifting (m), and places tried.
const DRIFT_START_RADIUS: (f64, f64) = (18.0, 90.0);
const DRIFT_START_TRIES: usize = 20;

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvConfig {
    /// Without a fixed track, every episode has a new random one from these ranges.
    pub track_length: (f64, f64),
    pub track_width: (f64, f64),
    pub track_curviness: (f64, f64),
    /// With a fixed track, fraction of the episodes that are on a random one all the same. An
    /// agent that only sees one circuit settles for what already works there.
    pub practice: f64,

    /// Start anywhere on the track (position, lateral offset, heading, speed) or on the line.
    pub random_start: bool,
    /// Fraction of the half width.
    pub start_lateral: f64,
    /// Max heading offset (rad).
    pub start_heading: f64,
    /// Max initial speed (m/s).
    pub start_speed: f64,
    /// Fraction of the random starts that are in the middle of a drift, in a corner. A kart
    /// that starts to learn drifts badly and gives it up before finding out what it is worth.
    pub start_drifting: f64,
    /// Half of the random starts are seen in a mirror: most corners of a circuit turn to the
    /// left, and the agent has to be as good at the others.
    pub mirror: bool,

    pub action_repeat: usize,
    pub ray_count: usize,
    pub ray_fov_deg: f64,
    pub ray_range: f64,
    pub extra_observations: bool,
    /// The kart has the drift button.
    pub drift: bool,

    /// Per metre of net progress.
    pub progress_reward: f64,
    /// Speed at which progress earns nothing (m/s): below it, time costs more than what is
    /// driven. Leaving the track means losing all that was still to be earned, so without this
    /// a bit more speed is never worth the risk.
    pub par_speed: f64,
    pub lap_bonus: f64,
    /// Times the squared change of the steer command.
    pub steer_change_penalty: f64,
    pub off_track_penalty: f64,
    /// For ending stuck. With a `par_speed` it has to be as bad as leaving the track: if not,
    /// standing still until the episode ends is cheaper than trying.
    pub stuck_penalty: f64,
    /// Metres of progress that a whole turbo is worth. They are credited while the drift earns
    /// it and charged as it is spent or lost, so it adds nothing in the end: it only tells
    /// sooner that the drift is worth it.
    pub turbo_value: f64,
    /// False in visualisation: the kart rolls on the grass.
    pub terminate_off_track: bool,
    /// How far past the edge the kart centre may go (m).
    pub off_track_tolerance: f64,

    /// End the episode without this much new progress...
    pub stuck_seconds: f64,
    /// ...measured in metres beyond the best so far.
    pub stuck_progress: f64,
    /// Time limit (truncation).
    pub max_seconds: f64,
    /// End (success) after this many laps.
    pub max_laps: Option<u32>,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            track_length: (900.0, 900.0),
            track_width: (12.0, 12.0),
            track_curviness: (0.5, 0.5),
            practice: 0.0,
            random_start: true,
            start_lateral: 0.4,
            start_heading: 0.25,
            start_speed: 5.0,
            start_drifting: 0.0,
            mirror: false,
            action_repeat: 4,
            ray_count: 11,
            ray_fov_deg: 180.0,
            ray_range: 60.0,
            extra_observations: true,
            drift: false,
            progress_reward: 0.1,
            par_speed: 0.0,
            lap_bonus: 10.0,
            steer_change_penalty: 0.025,
            off_track_penalty: 10.0,
            stuck_penalty: 0.0,
            turbo_value: 0.0,
            terminate_off_track: true,
            off_track_tolerance: 0.5,
            stuck_seconds: 4.0,
            stuck_progress: 1.0,
            max_seconds: 150.0,
            max_laps: None,
        }
    }
}

impl EnvConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.action_repeat < 1 {
            return Err("action_repeat must be at least 1".into());
        }
        for (name, (low, high)) in [
            ("track_length", self.track_length),
            ("track_width", self.track_width),
            ("track_curviness", self.track_curviness),
        ] {
            if low > high {
                return Err(format!("{name} must be (low, high)"));
            }
        }
        if self.drift && !self.extra_observations {
            return Err("drift needs extra_observations".into());
        }
        Ok(())
    }

    pub fn observation_len(&self) -> usize {
        let extra = if self.extra_observations { 2 } else { 0 };
        let drift = if self.drift { 4 } else { 0 };
        self.ray_count + 5 + extra + drift
    }

    /// How many numbers an action has.
    pub fn action_len(&self) -> usize {
        if self.drift { 3 } else { 2 }
    }
}

/// What one agent step gives, besides the observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepResult {
    pub reward: f64,
    /// The episode ended by itself: off the track, stuck or all laps done.
    pub terminated: bool,
    /// The time limit cut the episode.
    pub truncated: bool,
    pub off_track: bool,
    pub stuck: bool,
}

pub struct KartEnv {
    pub config: EnvConfig,
    pub racer: Racer,
    /// The drift button and what it is doing (idle unless `config.drift`).
    pub drift: DriftState,
    fixed_track: Option<Arc<Track>>,
    sensor: RaySensor,
    rays: Vec<f64>,
    rng: Rng,
    prev_action: [f64; 2],
    /// Left and right are swapped for the agent in this episode.
    mirrored: bool,
    best_distance: f64,
    best_time: f64,
}

impl KartEnv {
    /// With a `track` every episode is on it; without one, each has a new random track.
    pub fn new(config: EnvConfig, track: Option<Arc<Track>>, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(seed);
        let first = next_track(track.as_ref(), &config, &mut rng)?;
        let mut env = Self {
            sensor: sensor_for(&first, &config),
            rays: vec![0.0; config.ray_count],
            racer: Racer::new(first, Start::default()),
            drift: DriftState::default(),
            fixed_track: track,
            rng,
            prev_action: [0.0; 2],
            mirrored: false,
            best_distance: 0.0,
            best_time: 0.0,
            config,
        };
        env.place_kart();
        Ok(env)
    }

    /// Start a new episode; `seed` restarts the random sequence.
    pub fn reset(&mut self, seed: Option<u64>) -> Result<(), String> {
        if let Some(seed) = seed {
            self.rng = Rng::new(seed);
        }
        let track = next_track(self.fixed_track.as_ref(), &self.config, &mut self.rng)?;
        self.reset_on(track);
        Ok(())
    }

    /// Start a new episode on a given track.
    pub fn reset_on(&mut self, track: Arc<Track>) {
        if !Arc::ptr_eq(&track, &self.racer.track) {
            self.sensor = sensor_for(&track, &self.config);
            self.racer = Racer::new(track, Start::default());
        }
        self.place_kart();
    }

    fn place_kart(&mut self) {
        let (cfg, rng, track) = (&self.config, &mut self.rng, &self.racer.track);
        // The dice are only rolled if it matters: without drifts, the same starts as always.
        let drifting = cfg.drift
            && cfg.random_start
            && cfg.start_drifting > 0.0
            && rng.uniform(0.0, 1.0) < cfg.start_drifting;
        self.mirrored = cfg.mirror && cfg.random_start && rng.uniform(0.0, 1.0) < 0.5;
        let start = if cfg.random_start {
            Start {
                s: rng.uniform(0.0, track.length),
                lateral: rng.uniform(-1.0, 1.0) * cfg.start_lateral * track.half_width,
                heading_offset: rng.uniform(-1.0, 1.0) * cfg.start_heading,
                speed: rng.uniform(0.0, cfg.start_speed),
            }
        } else {
            Start::default()
        };
        self.racer.reset(start);
        self.release();
        if drifting {
            self.start_drift();
        }
        self.best_distance = 0.0;
        self.best_time = 0.0;
    }

    /// Put the kart in the middle of a drift: in a corner, fast and with part of the turbo.
    fn start_drift(&mut self) {
        let (rng, track) = (&mut self.rng, &self.racer.track);
        let (tightest, widest) = DRIFT_START_RADIUS;
        let corner = |s: f64| {
            let curvature = track.curvature[track.index_at(s)];
            ((1.0 / widest)..(1.0 / tightest))
                .contains(&curvature.abs())
                .then_some((s, curvature))
        };
        let tries = (0..DRIFT_START_TRIES).map(|_| rng.uniform(0.0, track.length));
        let Some((s, curvature)) = tries.into_iter().find_map(corner) else {
            return;
        };
        let start = Start {
            s,
            lateral: rng.uniform(-1.0, 1.0) * self.config.start_lateral * track.half_width,
            heading_offset: curvature.signum() * rng.uniform(0.0, 0.3),
            speed: rng.uniform(0.6, 1.0) * self.racer.params.cruise_speed(),
        };
        let time = rng.uniform(0.0, self.drift.params.full_time);
        self.racer.reset(start);
        self.drift.hold = true;
        self.drift.active = true;
        self.drift.direction = curvature.signum();
        self.drift.time = time;
    }

    /// What the turbo earned and not yet spent is worth (m).
    fn turbo_credit(&self) -> f64 {
        let drift = &self.drift;
        let left = drift.push_level() * drift.push_speed / drift.params.boost_speed.max(1e-9);
        self.config.turbo_value * drift.charge().max(left)
    }

    /// Hold an action (`config.action_len()` numbers) for `action_repeat` physics steps.
    pub fn step(&mut self, action: &[f32]) -> StepResult {
        let steer_before = self.prev_action[0];
        let [steer, throttle] = self.hold_action(action);
        let limit = self.racer.track.half_width + self.config.off_track_tolerance;
        let laps_before = self.racer.laps();
        let mut progress = -self.turbo_credit();
        let mut off_track = false;
        for _ in 0..self.config.action_repeat {
            progress += self.advance(steer, throttle) - self.config.par_speed * DT;
            off_track = self.racer.position.lateral.abs() > limit;
            if off_track && self.config.terminate_off_track {
                break;
            }
        }

        let credit = self.turbo_credit();
        progress += credit;
        let (cfg, racer) = (&self.config, &self.racer);
        let steer_change = steer - steer_before;
        let mut reward = cfg.progress_reward * progress;
        reward += cfg.lap_bonus * f64::from(racer.laps() - laps_before);
        reward -= cfg.steer_change_penalty * steer_change * steer_change;

        let mut terminated = off_track && cfg.terminate_off_track;
        if terminated {
            reward -= cfg.off_track_penalty;
        }
        if racer.progress.distance > self.best_distance + cfg.stuck_progress {
            self.best_distance = racer.progress.distance;
            self.best_time = racer.time;
        }
        let stuck = racer.time - self.best_time > cfg.stuck_seconds;
        if stuck && !terminated {
            reward -= cfg.stuck_penalty;
        }
        terminated |= stuck || cfg.max_laps.is_some_and(|laps| racer.laps() >= laps);
        if terminated {
            // What was not spent is not kept.
            reward -= cfg.progress_reward * credit;
        }
        // The tolerance absorbs the rounding of summing 1/60 s steps.
        let truncated = !terminated && racer.time >= cfg.max_seconds - 1e-9;
        StepResult {
            reward,
            terminated,
            truncated,
            off_track,
            stuck,
        }
    }

    /// Record `action` as the one being held, as `step` does, and return its steer and
    /// throttle, clipped.
    ///
    /// The caller then calls `advance` once per physics step, which renders every 1/60 s frame
    /// while keeping the agent's 15 Hz decisions.
    pub fn hold_action(&mut self, action: &[f32]) -> [f64; 2] {
        assert_eq!(action.len(), self.config.action_len());
        self.prev_action = [action[0], action[1]].map(|a| f64::from(a).clamp(-1.0, 1.0));
        if self.mirrored {
            self.prev_action[0] = -self.prev_action[0];
        }
        if let Some(button) = action.get(2).copied().map(f64::from) {
            if button > BUTTON {
                self.drift.hold = true;
            } else if button < -BUTTON {
                self.drift.hold = false;
            }
        }
        self.prev_action
    }

    /// Nobody touches the controls: what a kart put back on the road starts from.
    pub fn release(&mut self) {
        self.prev_action = [0.0; 2];
        self.drift.hold = false;
        self.drift.reset();
    }

    /// One physics step with the drift button as it is. Returns the net progress (m).
    pub fn advance(&mut self, steer: f64, throttle: f64) -> f64 {
        if self.config.drift {
            self.racer.step_drifting(steer, throttle, &mut self.drift)
        } else {
            self.racer.step(steer, throttle)
        }
    }

    /// Write what the agent sees now into `out` (`config.observation_len()` numbers).
    pub fn observe(&mut self, out: &mut [f32]) {
        let (cfg, racer) = (&self.config, &self.racer);
        let kart = &racer.kart;
        let index = racer.position.index;
        self.sensor
            .cast(kart.x, kart.y, kart.heading, index, &mut self.rays);
        let (rays, rest) = out.split_at_mut(cfg.ray_count);
        let side = if self.mirrored {
            self.rays.reverse();
            -1.0
        } else {
            1.0
        };
        for (seen, distance) in rays.iter_mut().zip(&self.rays) {
            *seen = ((distance / cfg.ray_range) as f32).clamp(0.0, 1.0);
        }
        let (sin, cos) = racer.heading_error().sin_cos();
        let (top_speed, lateral_scale) = if cfg.drift {
            // The usual turbo, also for a kart whose drifts have been left without it.
            let boost = DriftParams::default().boost_speed;
            (racer.params.max_speed + boost, DRIFT_LATERAL_SCALE)
        } else {
            (racer.params.max_speed, LATERAL_SPEED_SCALE)
        };
        let state = [
            kart.forward_speed() / top_speed,
            side * sin,
            cos,
            side * self.prev_action[0],
            self.prev_action[1],
            side * kart.steer,
            side * kart.lateral_speed() / lateral_scale,
        ];
        let state = &state[..if cfg.extra_observations { 7 } else { 5 }];
        let drift = [
            f64::from(u8::from(self.drift.hold)),
            side * self.drift.direction,
            self.drift.charge(),
            self.drift.push_level(),
        ];
        let drift = if cfg.drift { &drift[..] } else { &[] };
        assert_eq!(rest.len(), state.len() + drift.len());
        for (seen, value) in rest.iter_mut().zip(state.iter().chain(drift)) {
            *seen = (*value as f32).clamp(-1.0, 1.0);
        }
    }
}

fn sensor_for(track: &Track, config: &EnvConfig) -> RaySensor {
    RaySensor::new(
        track,
        config.ray_count,
        config.ray_fov_deg.to_radians(),
        config.ray_range,
    )
}

/// The track of an episode: the fixed one, except while practising elsewhere. Only a training
/// practises: whoever starts from the line has come to drive on that track.
fn next_track(
    fixed: Option<&Arc<Track>>,
    config: &EnvConfig,
    rng: &mut Rng,
) -> Result<Arc<Track>, String> {
    match fixed {
        Some(track)
            if !config.random_start
                || config.practice <= 0.0
                || rng.uniform(0.0, 1.0) >= config.practice =>
        {
            Ok(Arc::clone(track))
        }
        _ => random_track(config, rng),
    }
}

fn random_track(config: &EnvConfig, rng: &mut Rng) -> Result<Arc<Track>, String> {
    let mut draw = |(low, high): (f64, f64)| rng.uniform(low, high);
    let params = TrackParams {
        length: draw(config.track_length),
        width: draw(config.track_width),
        curviness: draw(config.track_curviness),
        ..TrackParams::default()
    };
    train_track(sample_train_seed(rng), &params)
}
