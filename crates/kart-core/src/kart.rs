//! Arcade kart physics on a fixed 1/60 s step.
//!
//! Controls are `steer` in [-1, 1] (positive turns left) and `throttle` in [-1, 1] (positive
//! accelerates, negative brakes and then reverses). The steering wheel moves towards the
//! command at a limited rate, the available turning curvature shrinks with speed, and a
//! lateral grip term lets the kart slide a little in fast corners.

use crate::math::wrap_angle;

/// Physics step (s).
pub const DT: f64 = 1.0 / 60.0;
/// Below this forward speed, "brake" engages reverse (m/s).
pub const STOP_SPEED: f64 = 0.3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KartParams {
    /// Engine limit on asphalt; with drag it settles near 24 m/s.
    pub max_speed: f64,
    /// Full-throttle acceleration from standstill (m/s²).
    pub accel: f64,
    /// Full-brake deceleration (m/s²).
    pub brake: f64,
    pub reverse_accel: f64,
    pub max_reverse_speed: f64,
    /// Asphalt drag: a small constant part plus one proportional to speed. Even a light
    /// throttle moves the kart from rest, while coasting at speed still slows ~2 m/s².
    pub rolling_drag: f64,
    /// Extra deceleration per m/s of speed on asphalt (1/s).
    pub linear_drag: f64,
    pub grass_max_speed: f64,
    /// Constant deceleration on grass (m/s²).
    pub grass_drag: f64,
    /// Extra deceleration above the surface's limit (m/s²).
    pub overspeed_drag: f64,
    /// Steering wheel travel per second towards a turn (1/s).
    pub steer_rate: f64,
    /// Travel per second back towards the centre (1/s).
    pub steer_return_rate: f64,
    /// Path curvature at full lock when slow (1/m).
    pub max_curvature: f64,
    /// Speed at which the available curvature halves (m/s).
    pub curvature_speed: f64,
    /// Lateral velocity damping on asphalt (1/s).
    pub grip: f64,
    /// Lateral velocity damping on grass (1/s).
    pub grass_grip: f64,
}

impl Default for KartParams {
    fn default() -> Self {
        Self {
            max_speed: 26.0,
            accel: 14.0,
            brake: 22.0,
            reverse_accel: 6.0,
            max_reverse_speed: 5.0,
            rolling_drag: 0.5,
            linear_drag: 0.065,
            grass_max_speed: 9.0,
            grass_drag: 5.0,
            overspeed_drag: 15.0,
            steer_rate: 3.0,
            steer_return_rate: 4.5,
            max_curvature: 0.25,
            curvature_speed: 8.3,
            grip: 12.0,
            grass_grip: 5.0,
        }
    }
}

impl KartParams {
    /// Speed where full throttle balances the drag on asphalt (m/s).
    ///
    /// Solves `accel * (1 - (v / max_speed)^2) = rolling_drag + linear_drag * v`.
    pub fn cruise_speed(&self) -> f64 {
        let a = self.accel / (self.max_speed * self.max_speed);
        let b = self.linear_drag;
        let c = self.rolling_drag - self.accel;
        (-b + (b * b - 4.0 * a * c).sqrt()) / (2.0 * a)
    }

    /// Tightest path curvature (1/m) the kart can follow at `speed` with full lock.
    #[inline]
    pub fn max_path_curvature(&self, speed: f64) -> f64 {
        let ratio = speed / self.curvature_speed;
        self.max_curvature / (1.0 + ratio * ratio)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KartState {
    pub x: f64,
    pub y: f64,
    pub heading: f64,
    pub vx: f64,
    pub vy: f64,
    /// Current steering wheel position in [-1, 1].
    pub steer: f64,
}

impl KartState {
    pub fn at(x: f64, y: f64, heading: f64) -> Self {
        Self {
            x,
            y,
            heading,
            ..Self::default()
        }
    }

    pub fn forward_speed(&self) -> f64 {
        self.vx * self.heading.cos() + self.vy * self.heading.sin()
    }

    pub fn lateral_speed(&self) -> f64 {
        -self.vx * self.heading.sin() + self.vy * self.heading.cos()
    }
}

/// Advance `state` by one step of `dt` seconds on asphalt or grass.
pub fn step_kart(
    state: &mut KartState,
    steer: f64,
    throttle: f64,
    on_grass: bool,
    params: &KartParams,
    dt: f64,
) {
    let steer = steer.clamp(-1.0, 1.0);
    let throttle = throttle.clamp(-1.0, 1.0);

    // Steering wheel with a limited rate: faster back to centre than into a turn.
    let towards_centre = steer.abs() < state.steer.abs() || steer * state.steer < 0.0;
    let rate = if towards_centre {
        params.steer_return_rate
    } else {
        params.steer_rate
    };
    state.steer += (steer - state.steer).clamp(-rate * dt, rate * dt);

    let (sin_h, cos_h) = state.heading.sin_cos();
    let mut v = state.vx * cos_h + state.vy * sin_h;
    let mut v_lat = -state.vx * sin_h + state.vy * cos_h;

    let top = if on_grass {
        params.grass_max_speed
    } else {
        params.max_speed
    };
    let accel = if throttle > 0.0 {
        if v < -STOP_SPEED {
            throttle * params.brake
        } else {
            let ratio = v / top;
            throttle * params.accel * (1.0 - ratio * ratio).max(0.0)
        }
    } else if throttle < 0.0 {
        if v > STOP_SPEED {
            throttle * params.brake
        } else {
            let reverse = (-v).min(params.max_reverse_speed) / params.max_reverse_speed;
            throttle * params.reverse_accel * (1.0 - reverse * reverse)
        }
    } else {
        0.0
    };
    v += accel * dt;

    // Drag always opposes motion and never reverses it.
    let mut drag = if on_grass {
        params.grass_drag
    } else {
        params.rolling_drag + params.linear_drag * v.abs()
    };
    if v.abs() > top {
        drag += params.overspeed_drag;
    }
    v = (v.abs() - drag * dt).max(0.0).copysign(v);
    v = v.clamp(-params.max_reverse_speed, params.max_speed);

    let grip = if on_grass {
        params.grass_grip
    } else {
        params.grip
    };
    v_lat *= (-grip * dt).exp();

    state.vx = v * cos_h - v_lat * sin_h;
    state.vy = v * sin_h + v_lat * cos_h;
    state.heading = wrap_angle(state.heading + v * state.steer * params.max_path_curvature(v) * dt);
    state.x += state.vx * dt;
    state.y += state.vy * dt;
}
