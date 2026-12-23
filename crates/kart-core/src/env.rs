//! The learning environment: one kart learns to drive from ray sensors.
//!
//! Observation (f32, all in [-1, 1]):
//!
//! - `ray_count` ray distances to the track edges, divided by the ray range ([0, 1]);
//! - forward speed divided by the kart's top speed;
//! - sine and cosine of the heading relative to the track direction;
//! - previous action (steer, throttle);
//! - steering wheel position and lateral (slip) speed (`extra_observations`, on by default:
//!   the wheel moves at a limited rate, so the previous action alone does not tell where it is).
//!
//! Action (in [-1, 1]): `[steer, throttle]`; steer > 0 turns left, throttle < 0 brakes and
//! then reverses. The agent acts every `action_repeat` physics steps (4 x 1/60 s, about 15 Hz)
//! and its action is held in between.
//!
//! Reward per agent step: net progress along the centerline (negative when driving backwards),
//! a bonus per completed lap, a small penalty for jerky steering and a penalty for leaving the
//! track. Raw speed is never rewarded.

use std::sync::Arc;

use serde::Deserialize;

use crate::race::{Racer, Start};
use crate::rng::Rng;
use crate::sensors::RaySensor;
use crate::track::{Track, TrackParams};
use crate::tracksets::{sample_train_seed, train_track};

/// m/s mapped to 1 in the slip observation.
const LATERAL_SPEED_SCALE: f64 = 5.0;

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvConfig {
    /// Without a fixed track, every episode has a new random one from these ranges.
    pub track_length: (f64, f64),
    pub track_width: (f64, f64),
    pub track_curviness: (f64, f64),

    /// Start anywhere on the track (position, lateral offset, heading, speed) or on the line.
    pub random_start: bool,
    /// Fraction of the half width.
    pub start_lateral: f64,
    /// Max heading offset (rad).
    pub start_heading: f64,
    /// Max initial speed (m/s).
    pub start_speed: f64,

    pub action_repeat: usize,
    pub ray_count: usize,
    pub ray_fov_deg: f64,
    pub ray_range: f64,
    pub extra_observations: bool,

    /// Per metre of net progress.
    pub progress_reward: f64,
    pub lap_bonus: f64,
    /// Times the squared change of the steer command.
    pub steer_change_penalty: f64,
    pub off_track_penalty: f64,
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
            random_start: true,
            start_lateral: 0.4,
            start_heading: 0.25,
            start_speed: 5.0,
            action_repeat: 4,
            ray_count: 11,
            ray_fov_deg: 180.0,
            ray_range: 60.0,
            extra_observations: true,
            progress_reward: 0.1,
            lap_bonus: 10.0,
            steer_change_penalty: 0.025,
            off_track_penalty: 10.0,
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
        Ok(())
    }

    pub fn observation_len(&self) -> usize {
        self.ray_count + 5 + if self.extra_observations { 2 } else { 0 }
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
    fixed_track: Option<Arc<Track>>,
    sensor: RaySensor,
    rays: Vec<f64>,
    rng: Rng,
    prev_action: [f64; 2],
    best_distance: f64,
    best_time: f64,
}

impl KartEnv {
    /// With a `track` every episode is on it; without one, each has a new random track.
    pub fn new(config: EnvConfig, track: Option<Arc<Track>>, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(seed);
        let first = match &track {
            Some(track) => Arc::clone(track),
            None => random_track(&config, &mut rng)?,
        };
        let mut env = Self {
            sensor: sensor_for(&first, &config),
            rays: vec![0.0; config.ray_count],
            racer: Racer::new(first, Start::default()),
            fixed_track: track,
            rng,
            prev_action: [0.0; 2],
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
        let track = match &self.fixed_track {
            Some(track) => Arc::clone(track),
            None => random_track(&self.config, &mut self.rng)?,
        };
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
        self.prev_action = [0.0; 2];
        self.best_distance = 0.0;
        self.best_time = 0.0;
    }

    /// Hold an action for `action_repeat` physics steps.
    pub fn step(&mut self, action: [f32; 2]) -> StepResult {
        let [steer, throttle] = action.map(|a| f64::from(a).clamp(-1.0, 1.0));
        let (cfg, racer) = (&self.config, &mut self.racer);
        let limit = racer.track.half_width + cfg.off_track_tolerance;
        let laps_before = racer.laps();
        let mut progress = 0.0;
        let mut off_track = false;
        for _ in 0..cfg.action_repeat {
            progress += racer.step(steer, throttle);
            off_track = racer.position.lateral.abs() > limit;
            if off_track && cfg.terminate_off_track {
                break;
            }
        }

        let steer_change = steer - self.prev_action[0];
        let mut reward = cfg.progress_reward * progress;
        reward += cfg.lap_bonus * f64::from(racer.laps() - laps_before);
        reward -= cfg.steer_change_penalty * steer_change * steer_change;
        self.prev_action = [steer, throttle];

        let mut terminated = off_track && cfg.terminate_off_track;
        if terminated {
            reward -= cfg.off_track_penalty;
        }
        if racer.progress.distance > self.best_distance + cfg.stuck_progress {
            self.best_distance = racer.progress.distance;
            self.best_time = racer.time;
        }
        let stuck = racer.time - self.best_time > cfg.stuck_seconds;
        terminated |= stuck || cfg.max_laps.is_some_and(|laps| racer.laps() >= laps);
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

    /// Record `action` as the one being held, as `step` does, and return it clipped.
    ///
    /// The caller then advances `racer` one physics step at a time, which renders every
    /// 1/60 s frame while keeping the agent's 15 Hz decisions.
    pub fn hold_action(&mut self, action: [f32; 2]) -> [f64; 2] {
        self.prev_action = action.map(|a| f64::from(a).clamp(-1.0, 1.0));
        self.prev_action
    }

    /// Write what the agent sees now into `out` (`config.observation_len()` numbers).
    pub fn observe(&mut self, out: &mut [f32]) {
        let (cfg, racer) = (&self.config, &self.racer);
        let kart = &racer.kart;
        let index = racer.position.index;
        self.sensor
            .cast(kart.x, kart.y, kart.heading, index, &mut self.rays);
        let (rays, rest) = out.split_at_mut(cfg.ray_count);
        for (seen, distance) in rays.iter_mut().zip(&self.rays) {
            *seen = ((distance / cfg.ray_range) as f32).clamp(0.0, 1.0);
        }
        let (sin, cos) = racer.heading_error().sin_cos();
        let state = [
            kart.forward_speed() / racer.params.max_speed,
            sin,
            cos,
            self.prev_action[0],
            self.prev_action[1],
            kart.steer,
            kart.lateral_speed() / LATERAL_SPEED_SCALE,
        ];
        assert_eq!(rest.len(), if cfg.extra_observations { 7 } else { 5 });
        for (seen, value) in rest.iter_mut().zip(state) {
            *seen = (value as f32).clamp(-1.0, 1.0);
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
