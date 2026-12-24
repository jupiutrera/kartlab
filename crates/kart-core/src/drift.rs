//! Manual sweep ("derrape"): a controlled slide with a push on the way out.
//!
//! Holding the drift button with the wheel turned (and enough speed, on asphalt) starts a
//! sweep: the tyres give much less side grip, so the kart slides and its nose turns faster
//! than its path. The longer the sweep, the bigger the push when the button is released.
//!
//! The player has the button, and so does the AI when its environment has `drift`.

use crate::kart::{KartParams, KartState, step_kart};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriftParams {
    /// Minimum forward speed to start a sweep (m/s).
    pub entry_speed: f64,
    /// Minimum |steer| to start a sweep.
    pub entry_steer: f64,
    /// The sweep ends below this forward speed (m/s).
    pub exit_speed: f64,
    /// Lateral velocity damping (1/s); 12 on asphalt normally.
    pub grip: f64,
    /// How much tighter the nose turns than in normal driving.
    pub turn_gain: f64,
    /// Extra deceleration from the sliding tyres (m/s²).
    pub scrub: f64,
    /// The wheel is remapped to [neutral - span, neutral + span] of full lock, always in the
    /// sweep direction: steering into it tightens, counter-steering widens.
    pub steer_neutral: f64,
    pub steer_span: f64,
    /// A short touch gives nothing (s).
    pub charge_delay: f64,
    /// Time swept that gives the biggest push (s).
    pub full_time: f64,
    /// Extra top speed at the biggest push (m/s).
    pub boost_speed: f64,
    /// Length of the biggest push (s).
    pub boost_time: f64,
    /// Extra forward acceleration at the start of the biggest push (m/s²).
    pub boost_push: f64,
}

impl Default for DriftParams {
    fn default() -> Self {
        Self {
            entry_speed: 10.0,
            entry_steer: 0.35,
            exit_speed: 7.0,
            grip: 2.5,
            turn_gain: 1.3,
            scrub: 0.5,
            steer_neutral: 0.65,
            steer_span: 0.35,
            charge_delay: 0.2,
            full_time: 2.4,
            boost_speed: 6.0,
            boost_time: 1.2,
            boost_push: 24.0,
        }
    }
}

impl DriftParams {
    /// Fraction of the maximum push earned by sweeping for `time_swept` seconds.
    pub fn charge_for(&self, time_swept: f64) -> f64 {
        let span = (self.full_time - self.charge_delay).max(1e-9);
        ((time_swept - self.charge_delay) / span).clamp(0.0, 1.0)
    }

    /// Wheel command while sweeping: always in `direction`, between 0.3 and 1.0 of lock.
    fn remap_steer(&self, steer: f64, direction: f64) -> f64 {
        let into = (direction * steer).clamp(-1.0, 1.0); // < 0 steers against the sweep
        direction * (self.steer_neutral + self.steer_span * into)
    }
}

/// Mutable sweep state for one kart. `hold` is the input: set it before each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriftState {
    /// The drift button is down.
    pub hold: bool,
    pub params: DriftParams,
    pub active: bool,
    /// +1 sweeps to the left, -1 to the right; fixed at entry.
    pub direction: f64,
    /// Time swept so far (s).
    pub time: f64,
    /// May start a sweep (released since the last forced end).
    pub armed: bool,
    /// Time left of the push after a release (s).
    pub push_left: f64,
    /// Length the current push started with (s).
    pub push_total: f64,
    /// Extra top speed the current push started with (m/s).
    pub push_speed: f64,
    /// Counts the pushes awarded (lets the renderer flash once per push).
    pub push_id: u32,
}

impl Default for DriftState {
    fn default() -> Self {
        Self {
            hold: false,
            params: DriftParams::default(),
            active: false,
            direction: 0.0,
            time: 0.0,
            armed: true,
            push_left: 0.0,
            push_total: 0.0,
            push_speed: 0.0,
            push_id: 0,
        }
    }
}

impl DriftState {
    /// Push the sweep would give if released now, in [0, 1] (0 when not sweeping).
    pub fn charge(&self) -> f64 {
        if self.active {
            self.params.charge_for(self.time)
        } else {
            0.0
        }
    }

    /// Remaining push in [0, 1] (1 right after a release, fading to 0).
    pub fn push_level(&self) -> f64 {
        if self.push_left > 0.0 {
            self.push_left / self.push_total
        } else {
            0.0
        }
    }

    pub fn pushing(&self) -> bool {
        self.push_left > 0.0
    }

    /// Back to the initial state (`hold` is an input and is kept; a button already down waits
    /// for its release).
    pub fn reset(&mut self) {
        let (hold, params, push_id) = (self.hold, self.params, self.push_id);
        *self = Self {
            hold,
            params,
            push_id,
            armed: !hold,
            ..Self::default()
        };
    }

    /// Give the push of a sweep that ends with this charge.
    fn award(&mut self, charge: f64) {
        let length = charge * self.params.boost_time;
        if length > 0.0 {
            self.push_speed = charge * self.params.boost_speed;
            self.push_total = length;
            self.push_left = length;
            self.push_id += 1;
        }
    }

    /// The turbo of a good start: the push of a sweep with this charge, without the sweep.
    /// Call it before the first step. The physics of a step does not change.
    pub fn launch(&mut self, charge: f64) {
        self.award(charge.clamp(0.0, 1.0));
    }

    fn stop_sweep(&mut self) {
        self.active = false;
        self.time = 0.0;
        self.direction = 0.0;
    }

    /// The physics parameters in force this step (`params` itself when not sweeping).
    pub fn effective_params(&self, params: &KartParams) -> KartParams {
        let mut effective = *params;
        if self.active {
            effective.grip = self.params.grip;
            effective.max_curvature *= self.params.turn_gain;
            effective.rolling_drag += self.params.scrub;
        }
        if self.pushing() {
            effective.max_speed += self.push_speed * self.push_level();
        }
        effective
    }

    /// Start or end the sweep and award the push, before the physics step.
    fn update_mode(&mut self, state: &KartState, steer: f64, on_grass: bool) {
        let cfg = self.params;
        let speed = state.forward_speed();
        if !self.hold {
            self.armed = true;
            if self.active {
                // Released: the push is proportional to the time swept.
                self.award(cfg.charge_for(self.time));
                self.stop_sweep();
            }
        } else if self.active {
            if on_grass || speed < cfg.exit_speed {
                self.stop_sweep(); // lost the sweep: no push, press again
                self.armed = false;
            }
        } else if self.armed
            && speed > cfg.entry_speed
            && steer.abs() > cfg.entry_steer
            && !on_grass
        {
            self.active = true;
            self.direction = 1.0_f64.copysign(steer);
            self.time = 0.0;
        }
        if on_grass {
            self.push_left = 0.0; // the push only works on asphalt
        }
    }
}

/// One physics step with the sweep logic: `step_kart` with a drift button.
pub fn step_drift(
    state: &mut KartState,
    steer: f64,
    throttle: f64,
    on_grass: bool,
    params: &KartParams,
    dt: f64,
    drift: &mut DriftState,
) {
    let steer = steer.clamp(-1.0, 1.0);
    drift.update_mode(state, steer, on_grass);
    if !drift.active && !drift.pushing() {
        step_kart(state, steer, throttle, on_grass, params, dt); // plain physics
        return;
    }
    let effective = drift.effective_params(params);
    let wheel = if drift.active {
        drift.params.remap_steer(steer, drift.direction)
    } else {
        steer
    };
    step_kart(state, wheel, throttle, on_grass, &effective, dt);
    if drift.active {
        drift.time += dt;
    }
    if drift.pushing() {
        if state.forward_speed() < effective.max_speed {
            // An extra shove that does not depend on the throttle.
            let shove = drift.params.boost_push * drift.push_level() * dt;
            state.vx += state.heading.cos() * shove;
            state.vy += state.heading.sin() * shove;
        }
        drift.push_left = (drift.push_left - dt).max(0.0);
    }
}
