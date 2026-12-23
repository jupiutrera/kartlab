//! Soft kart-to-kart contact for the human-versus-AI race.
//!
//! The learning environment never uses this: the agent trains alone on the track and does not
//! see other karts, so a bump is only a small nudge that the policy recovers from by itself.
//!
//! Each kart is two circles of 0.6 m, 0.45 m ahead of and behind its centre. For every pair of
//! circles (one of each kart) the contact looks at the gap between them and at how fast they
//! approach along the line between their centres:
//!
//! - the approach is never allowed to close more than the gap in one step (the karts meet,
//!   they do not cross, whatever the speed), so the part of the relative velocity that would
//!   take them through each other is removed entirely (no bounce, no spin, no damage);
//! - if the circles already overlap, a position correction proportional to the overlap (a
//!   fraction of it per step, with a cap) pushes the karts apart.
//!
//! Both are shared 60 % for the AI and 40 % for the human. The AI never takes more than
//! `MAX_DV_STEP` of speed change in one step, nor more than `MAX_DV_CONTACT` in one contact:
//! above that the human absorbs the rest. The total of a contact starts again after
//! `QUIET_RESET` without contact. Nothing happens inside a grace window (the start, an AI
//! restart) or between karts at different heights (a bridge over a tunnel).

use crate::kart::KartState;

const CIRCLE_RADIUS: f64 = 0.6;
/// Distance of each circle from the kart centre along its heading (m).
const CIRCLE_OFFSET: f64 = 0.45;
/// Share of the overlap corrected in one step.
const CORRECTION_RATE: f64 = 0.4;
/// Most the positions are corrected in one step (m).
const MAX_CORRECTION: f64 = 0.25;
/// Share of the push the AI kart takes (the human takes the rest).
const SHARE_AI: f64 = 0.6;
const SHARE_HUMAN: f64 = 1.0 - SHARE_AI;
/// Most speed the AI kart changes in one step of contact (m/s)...
pub const MAX_DV_STEP: f64 = 0.3;
/// ...and in one whole contact (m/s).
pub const MAX_DV_CONTACT: f64 = 1.2;
/// Seconds without contact after which the total above starts again.
const QUIET_RESET: f64 = 0.5;
/// No contact this long after the start (s).
pub const START_GRACE: f64 = 4.0;
/// No contact this long after an AI kart is put back on the track (s).
pub const RESTART_GRACE: f64 = 1.5;
/// Karts at least this far apart in height do not touch (m).
const LEVEL_GAP: f64 = 1.0;
/// Centres further apart than this cannot touch (m).
const REACH: f64 = 2.0 * (CIRCLE_RADIUS + CIRCLE_OFFSET);

type Vec2 = [f64; 2];

/// What contact needs of a kart.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub kart: KartState,
    /// Height of the road under the kart (bridges).
    pub level_z: f64,
    /// Race time until which it touches nobody (s).
    pub grace_until: f64,
}

/// Memory of one human-AI pair.
#[derive(Clone, Copy, Debug)]
pub struct PairState {
    /// Speed change the AI took in this contact.
    pub used: f64,
    pub quiet: f64,
}

impl Default for PairState {
    fn default() -> Self {
        Self {
            used: 0.0,
            quiet: QUIET_RESET,
        }
    }
}

impl PairState {
    fn rest(&mut self, dt: f64) {
        self.quiet += dt;
        if self.quiet >= QUIET_RESET {
            self.used = 0.0;
        }
    }
}

/// What one step of contact does. Positions are metres to add; velocities are m/s to add.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    pub push_human: Vec2,
    pub push_ai: Vec2,
    pub dv_human: Vec2,
    pub dv_ai: Vec2,
    /// Deepest overlap before the correction (m); 0 if the karts only met.
    pub depth: f64,
}

fn circles(kart: &KartState) -> [Vec2; 2] {
    let (sin, cos) = kart.heading.sin_cos();
    let (cx, cy) = (cos * CIRCLE_OFFSET, sin * CIRCLE_OFFSET);
    [[kart.x + cx, kart.y + cy], [kart.x - cx, kart.y - cy]]
}

fn may_touch(human: &Body, ai: &Body, now: f64) -> bool {
    now >= human.grace_until
        && now >= ai.grace_until
        && (human.level_z - ai.level_z).abs() < LEVEL_GAP
}

/// One step of contact between the human kart and one AI kart at race time `now`.
///
/// None if the karts neither overlap nor would cross each other in this step; the caller
/// applies the result (`Racer::displace` and the velocity changes).
pub fn resolve(
    human: &Body,
    ai: &Body,
    state: &mut PairState,
    now: f64,
    dt: f64,
) -> Option<Contact> {
    let (hk, ak) = (&human.kart, &ai.kart);
    let closing = (ak.vx - hk.vx).hypot(ak.vy - hk.vy) * dt;
    if !may_touch(human, ai, now) || (ak.x - hk.x).hypot(ak.y - hk.y) > REACH + closing {
        state.rest(dt);
        return None;
    }

    // Velocities after the pairs of circles seen so far.
    let (mut hv, mut av) = ([hk.vx, hk.vy], [ak.vx, ak.vy]);
    let (mut depth, mut normal) = (0.0, [1.0, 0.0]);
    for [hx, hy] in circles(hk) {
        for [ax, ay] in circles(ak) {
            let (mut dx, mut dy) = (ax - hx, ay - hy);
            let mut dist = dx.hypot(dy);
            if dist < 1e-9 {
                // Circles on top of each other: use the line between the centres.
                (dx, dy) = (ak.x - hk.x, ak.y - hk.y);
                dist = dx.hypot(dy);
                if dist < 1e-9 {
                    (dx, dy, dist) = (1.0, 0.0, 1.0);
                }
            }
            let [nx, ny] = [dx / dist, dy / dist]; // from the human circle to the AI circle
            let gap = dist - 2.0 * CIRCLE_RADIUS;
            if gap < 0.0 && -gap > depth {
                (depth, normal) = (-gap, [nx, ny]);
            }
            let approach = -((av[0] - hv[0]) * nx + (av[1] - hv[1]) * ny);
            let allowed = gap.max(0.0) / dt; // the most it may approach and still not overlap
            if approach > allowed {
                let remove = approach - allowed;
                av = [
                    av[0] + SHARE_AI * remove * nx,
                    av[1] + SHARE_AI * remove * ny,
                ];
                hv = [
                    hv[0] - SHARE_HUMAN * remove * nx,
                    hv[1] - SHARE_HUMAN * remove * ny,
                ];
            }
        }
    }
    let mut dv_human = [hv[0] - hk.vx, hv[1] - hk.vy];
    let mut dv_ai = [av[0] - ak.vx, av[1] - ak.vy];
    let kick = dv_ai[0].hypot(dv_ai[1]);
    let room = MAX_DV_STEP.min((MAX_DV_CONTACT - state.used).max(0.0));
    if kick > room {
        // The AI keeps its share up to its cap; the human takes the rest.
        let keep = room / kick;
        dv_human = [
            dv_human[0] - (1.0 - keep) * dv_ai[0],
            dv_human[1] - (1.0 - keep) * dv_ai[1],
        ];
        dv_ai = [keep * dv_ai[0], keep * dv_ai[1]];
    }
    state.used += dv_ai[0].hypot(dv_ai[1]);
    if depth == 0.0 && dv_human == [0.0, 0.0] && dv_ai == [0.0, 0.0] {
        state.rest(dt);
        return None;
    }
    state.quiet = 0.0;

    let correction = (CORRECTION_RATE * depth).min(MAX_CORRECTION);
    let push = |share: f64| {
        [
            share * correction * normal[0],
            share * correction * normal[1],
        ]
    };
    Some(Contact {
        push_human: push(-SHARE_HUMAN),
        push_ai: push(SHARE_AI),
        dv_human,
        dv_ai,
        depth,
    })
}
