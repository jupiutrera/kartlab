//! Karts driven by a trained policy, one physics step at a time: the screens and the videos.

use std::path::Path;
use std::sync::Arc;

use kart_core::contact::RESTART_GRACE;
use kart_core::drift::DriftState;
use kart_core::env::{EnvConfig, KartEnv};
use kart_core::kart::DT;
use kart_core::race::{Racer, Start};
use kart_core::track::Track;
use kart_render::visual::KartVisual;
use kart_train::network::Activations;
use kart_train::policy::SavedPolicy;

use super::sabotage::{Sabotage, looks_at};
use crate::panels::brain::BrainData;

/// Stuck or off the track this long: back to the start line (s).
pub const RESTART_SECONDS: f64 = 3.0;
/// How much history of V(s) the brain view keeps (s).
pub const VALUE_SECONDS: f64 = 10.0;
/// Speed limiter: the throttle fades out over this many m/s below the cap.
const LIMITER_BAND: f64 = 2.0;
/// After a bump the stuck and off-track timers stay frozen this long (s)...
const CONTACT_HOLD: f64 = 1.0;
/// ...but never more than this in one episode of bumps (s).
const CONTACT_FREEZE_MAX: f64 = 3.0;
const TRAIL_LENGTH: usize = 14;

/// `512`, `20k`, `1,2M`.
pub fn format_steps(steps: u64) -> String {
    if steps >= 1_000_000 {
        format!("{:.1}M", steps as f64 / 1e6).replace('.', ",")
    } else if steps >= 1000 {
        format!("{}k", steps / 1000)
    } else {
        steps.to_string()
    }
}

/// A policy at some point of its training.
#[derive(Clone, Debug)]
pub struct Version {
    pub steps: u64,
    pub policy: Arc<SavedPolicy>,
}

impl Version {
    pub fn new(policy: SavedPolicy) -> Self {
        Self {
            steps: policy.steps,
            policy: Arc::new(policy),
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        SavedPolicy::load(path).map(Self::new)
    }

    pub fn label(&self) -> String {
        let unit = if self.steps == 1 { "paso" } else { "pasos" };
        format!("{} {unit}", format_steps(self.steps))
    }

    /// V(s), in the units of the reward: the critic learns rewards divided by the deviation
    /// of the discounted return.
    fn value(&self, observation: &[f32], acts: &mut Activations) -> f64 {
        let scale = self
            .policy
            .reward_scale
            .map_or(1.0, |stats| (stats.var + 1e-8).sqrt());
        f64::from(self.policy.policy.critic.forward(observation, acts)[0]) * scale
    }
}

/// What happened in a step, when something did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Lap,
    Restart,
}

/// One kart driven by a policy. It decides like the evaluator does, every `action_repeat`
/// physics steps, and it never ends: stuck or lost, it goes back.
pub struct PolicyDriver {
    pub version: Version,
    pub env: KartEnv,
    /// Its colour, an index of the kart ramps.
    pub ramp: usize,
    pub best_lap: Option<f64>,
    pub restarts: i32,
    /// Racing against a person: a speed cap (m/s) sets how hard the AI pushes (with one, its
    /// drifts give no turbo), ...
    pub speed_cap: Option<f64>,
    /// ...getting stuck puts the kart back where it is instead of at the line, ...
    pub restart_in_place: bool,
    /// ...and this is how far behind the line it started, negated.
    pub origin: f64,
    /// Race time before which other karts do not touch it (s).
    pub no_contact_until: f64,
    /// Where it has been, newest first.
    pub trail: Vec<(f64, f64)>,
    /// The observation the policy last acted on (empty before the first decision).
    pub last_obs: Vec<f32>,
    /// V(s) at each decision while tracking is on, about `VALUE_SECONDS` long.
    pub values: Vec<f64>,
    /// The ray that matters most to the wheel right now, while tracking is on.
    pub looks_at: Option<usize>,
    /// What is being done to its senses.
    pub sabotage: Sabotage,
    tracking: bool,
    acts: Activations,
    /// The throttle actually applied, after the limiter.
    throttle: f64,
    action: [f64; 2],
    repeat: usize,
    phase: usize,
    steps: u64,
    contact_left: f64,
    /// Time the timers have waited in this episode of bumps (s).
    frozen_for: f64,
    best_distance: f64,
    last_progress_time: f64,
    off_since: Option<f64>,
}

impl PolicyDriver {
    /// On the start line of `track`. `config` is the environment the policy trained in.
    pub fn new(version: Version, track: Arc<Track>, config: &EnvConfig) -> Result<Self, String> {
        version.policy.policy.check(config)?;
        let config = EnvConfig {
            random_start: false,
            terminate_off_track: false,
            stuck_seconds: f64::INFINITY,
            max_seconds: f64::INFINITY,
            max_laps: None,
            ..config.clone()
        };
        Ok(Self {
            version,
            repeat: config.action_repeat,
            env: KartEnv::new(config, Some(track), 0)?,
            ramp: 0,
            best_lap: None,
            restarts: 0,
            speed_cap: None,
            restart_in_place: false,
            origin: 0.0,
            no_contact_until: 0.0,
            trail: Vec::with_capacity(TRAIL_LENGTH),
            last_obs: Vec::new(),
            values: Vec::new(),
            looks_at: None,
            sabotage: Sabotage::default(),
            tracking: false,
            acts: Activations::default(),
            throttle: 0.0,
            action: [0.0; 2],
            phase: 0,
            steps: 0,
            contact_left: 0.0,
            frozen_for: 0.0,
            best_distance: 0.0,
            last_progress_time: 0.0,
            off_since: None,
        })
    }

    pub fn racer(&self) -> &Racer {
        &self.env.racer
    }

    /// Its drift, if it was trained with the drift button.
    pub fn drift(&self) -> Option<&DriftState> {
        self.env.config.drift.then_some(&self.env.drift)
    }

    pub fn throttle(&self) -> f64 {
        self.throttle
    }

    /// The `[steer, throttle]` held right now: the output of the policy.
    pub fn action(&self) -> [f64; 2] {
        self.action
    }

    /// Net metres driven along the centerline, counted from the start line (negative on a
    /// grid slot behind it). `restart_here` keeps it; `restart` starts again.
    pub fn race_distance(&self) -> f64 {
        self.env.racer.progress.distance - self.origin
    }

    /// A kart bumped into this one: the stuck and off-track timers wait for a while (on the
    /// asphalt, and at most `CONTACT_FREEZE_MAX` per episode of bumps).
    pub fn touch(&mut self) {
        self.contact_left = CONTACT_HOLD;
    }

    pub fn tracking(&self) -> bool {
        self.tracking
    }

    /// Start or stop computing V(s) at every decision (it costs nothing while off).
    pub fn set_tracking(&mut self, on: bool) {
        if on != self.tracking {
            self.tracking = on;
            self.values.clear();
            self.looks_at = None;
            if !on {
                // What is done to it is only told in the panel.
                self.sabotage.clear();
            }
        }
    }

    /// Put the kart at an arc position and lateral offset (a grid slot).
    pub fn place(&mut self, start_s: f64, lateral: f64) {
        self.restart(start_s, lateral);
        self.restarts -= 1; // not a restart caused by getting stuck
    }

    pub fn restart(&mut self, start_s: f64, lateral: f64) {
        self.env.racer.reset(Start {
            s: start_s,
            lateral,
            ..Start::default()
        });
        self.origin = -start_s;
        self.no_contact_until = 0.0;
        self.best_distance = 0.0;
        self.last_progress_time = 0.0;
        self.forget();
    }

    /// Put the kart back on the road where it is: centred, along the track, standing still.
    /// The race distance, the laps and the time are kept, and for a short while other karts
    /// do not touch it.
    pub fn restart_here(&mut self) {
        let racer = &mut self.env.racer;
        let (x, y, heading) = racer.track.pose_at(racer.position.s, 0.0);
        racer.displace(x - racer.kart.x, y - racer.kart.y);
        let kart = &mut racer.kart;
        kart.heading = heading;
        (kart.vx, kart.vy, kart.steer) = (0.0, 0.0, 0.0);
        self.best_distance = racer.progress.distance;
        self.last_progress_time = racer.time;
        self.no_contact_until = racer.time + RESTART_GRACE;
        self.forget();
    }

    /// What every restart drops.
    fn forget(&mut self) {
        self.action = [0.0; 2];
        self.env.release();
        self.phase = 0;
        self.off_since = None;
        self.contact_left = 0.0;
        self.frozen_for = 0.0;
        self.restarts += 1;
        self.trail.clear();
        self.values.clear();
    }

    /// Advance one physics step.
    pub fn step(&mut self) -> Option<Event> {
        if self.phase == 0 {
            self.decide();
        }
        self.phase = (self.phase + 1) % self.repeat;
        let laps = self.env.racer.laps();
        let [steer, mut throttle] = self.action;
        if let Some(cap) = self.speed_cap
            && throttle > 0.0
        {
            // A speed limiter, not a cap on the pedal: asphalt drag makes the top speed
            // almost flat from 65 % to 100 % throttle.
            let room = (cap - self.env.racer.speed()) / LIMITER_BAND;
            throttle = throttle.min(room.clamp(0.0, 1.0));
        }
        self.throttle = throttle;
        if self.speed_cap.is_some() {
            self.env.drift.params.boost_time = 0.0;
        }
        self.env.advance(steer, throttle);
        let racer = &mut self.env.racer;
        self.steps += 1;
        if self.steps.is_multiple_of(6) {
            self.trail.truncate(TRAIL_LENGTH - 1);
            self.trail.insert(0, (racer.kart.x, racer.kart.y));
        }

        if racer.progress.distance > self.best_distance + 1.0 {
            self.best_distance = racer.progress.distance;
            self.last_progress_time = racer.time;
        }
        let off = racer.position.lateral.abs() > racer.track.half_width + 0.5;
        self.off_since = off.then(|| self.off_since.unwrap_or(racer.time));
        if racer.laps() > laps {
            let lap = *racer.lap_times.last().expect("a lap was completed");
            self.best_lap = Some(self.best_lap.map_or(lap, |best| best.min(lap)));
            return Some(Event::Lap);
        }
        if self.contact_left > 0.0 {
            // Being pushed around is not being stuck.
            self.contact_left -= DT;
            if !racer.on_grass() && self.frozen_for < CONTACT_FREEZE_MAX {
                self.frozen_for += DT;
                self.last_progress_time = racer.time;
                self.off_since = self.off_since.map(|_| racer.time);
            }
        } else {
            self.frozen_for = 0.0; // the episode is over
        }
        let stuck = racer.time - self.last_progress_time > RESTART_SECONDS;
        let lost = self
            .off_since
            .is_some_and(|since| racer.time - since > RESTART_SECONDS);
        if !(stuck || lost) {
            return None;
        }
        if self.restart_in_place {
            self.restart_here();
        } else {
            self.restart(0.0, 0.0);
        }
        Some(Event::Restart)
    }

    /// Decisions in a full history of V(s).
    fn value_samples(&self) -> usize {
        ((VALUE_SECONDS * 60.0 / self.repeat as f64).round_ties_even() as usize).max(2)
    }

    /// How to draw its kart, in its colour.
    pub fn visual(&self) -> KartVisual {
        let racer = self.racer();
        KartVisual {
            kart: racer.kart,
            ramp: self.ramp,
            on_grass: racer.on_grass(),
            throttle: self.throttle,
            drift: self.drift().copied(),
            trail: self.trail.clone(),
            ground: racer.level_z(),
            ..KartVisual::default()
        }
    }

    /// What the brain panel shows of it.
    pub fn brain(&self) -> BrainData<'_> {
        BrainData {
            observation: (!self.last_obs.is_empty()).then_some(self.last_obs.as_slice()),
            action: (self.action[0], self.action[1]),
            drift: self.drift(),
            values: Some(&self.values),
            samples: self.value_samples(),
            looks_at: self.looks_at,
            sabotage: &self.sabotage,
        }
    }

    fn decide(&mut self) {
        self.last_obs.resize(self.env.config.observation_len(), 0.0);
        self.env.observe(&mut self.last_obs);
        let rays = self.env.config.ray_count;
        self.sabotage.spoil(&mut self.last_obs, rays);
        let action = self
            .version
            .policy
            .policy
            .act(&self.last_obs, &mut self.acts);
        self.action = self.env.hold_action(action);
        if self.tracking {
            let value = self.version.value(&self.last_obs, &mut self.acts);
            if self.values.len() == self.value_samples() {
                self.values.remove(0);
            }
            self.values.push(value);
            let policy = &self.version.policy.policy;
            self.looks_at = Some(looks_at(policy, &self.last_obs, rays, &mut self.acts));
        }
    }
}
