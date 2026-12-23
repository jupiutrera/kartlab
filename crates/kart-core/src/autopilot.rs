//! Reference driver: pure pursuit on the centerline plus a curvature-based speed plan.
//!
//! It proves that tracks and physics are drivable and gives reference lap times. It is not
//! used to train the agent.

use crate::kart::KartParams;
use crate::math::wrap_angle;
use crate::race::Racer;
use crate::track::Track;

/// Share of the available curvature and braking the plan uses.
const GRIP_MARGIN: f64 = 0.8;
const BRAKE_MARGIN: f64 = 0.5;

/// Target speed at each centerline sample: corner limits plus braking distances.
pub fn speed_profile(track: &Track, params: &KartParams) -> Vec<f64> {
    let n = track.len();
    let usable = params.max_curvature * GRIP_MARGIN;
    let cruise = params.cruise_speed();
    let mut plan: Vec<f64> = (0..n)
        .map(|i| {
            let bend = (0..9) // look a few metres around
                .map(|k| track.curvature[(i + n + k - 4) % n].abs())
                .fold(0.0, f64::max);
            (params.curvature_speed * (usable / bend - 1.0).max(0.0).sqrt()).min(cruise)
        })
        .collect();
    let decel = (params.brake + params.rolling_drag) * BRAKE_MARGIN;
    for _ in 0..2 {
        // Two passes so braking wraps around the start line.
        for i in (0..n).rev() {
            let next = plan[(i + 1) % n];
            plan[i] = plan[i].min((next * next + 2.0 * decel * track.segment_lengths[i]).sqrt());
        }
    }
    plan
}

#[derive(Clone, Debug)]
pub struct Autopilot {
    pub plan: Vec<f64>,
}

impl Autopilot {
    pub fn new(track: &Track, params: &KartParams) -> Self {
        Self {
            plan: speed_profile(track, params),
        }
    }

    /// `(steer, throttle)` for the racer's current state.
    pub fn act(&self, racer: &Racer) -> (f64, f64) {
        let (track, kart) = (&racer.track, &racer.kart);
        let v = kart.forward_speed();
        let lookahead = 4.0 + 0.45 * v.abs();
        let (tx, ty, _) = track.pose_at(racer.position.s + lookahead, 0.0);
        let (dx, dy) = (tx - kart.x, ty - kart.y);
        let alpha = wrap_angle(dy.atan2(dx) - kart.heading);
        let wanted = 2.0 * alpha.sin() / dx.hypot(dy).max(1e-6);
        let steer = wanted / racer.params.max_path_curvature(v.abs().max(1.0));
        let target = self.plan[track.index_at(racer.position.s + 0.3 * v.abs())];
        (
            steer.clamp(-1.0, 1.0),
            ((target - v) * 0.6).clamp(-1.0, 1.0),
        )
    }
}
