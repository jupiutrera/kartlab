//! A bridge and a tunnel at a crossing: heights, walls and the solid embankment.
//!
//! One branch climbs a ramp, runs over a flat deck and comes down again; the other one stays
//! on the ground and goes through a tunnel under the deck. The simulation stays two
//! dimensional (the height changes no speed and no grip): the height is for the renderer, for
//! karts that must not touch because they are at different heights, and for the walls.
//!
//! - The walls are the parapets of the raised stretch (ramps included) and the tunnel. They
//!   stand `WALL_INSET` inside the asphalt edge and are one-way: a kart inside stays inside,
//!   one outside stays outside, so a kart on the grass is never pulled onto the road.
//! - The embankment is the solid ground under the ramps and the deck: a strip around the upper
//!   road, `EMBANKMENT_MARGIN` wider than the asphalt on each side. A kart of the lower branch
//!   cannot enter it except through the tunnel.

use crate::kart::KartState;
use crate::math::{argmin, modulo};
use crate::track::{Crossing, Track, TrackPosition};

pub const DEFAULT_DECK_HEIGHT: f64 = 3.5;
pub const DECK_HEIGHT_RANGE: (f64, f64) = (2.0, 6.0);
/// Horizontal length of each ramp (m).
pub const DEFAULT_RAMP: f64 = 25.0;
pub const RAMP_RANGE: (f64, f64) = (15.0, 50.0);

/// Flat deck beyond the footprint of the crossing, on each side (m).
const DECK_MARGIN: f64 = 3.0;
/// The wall stands this far inside the asphalt edge (m).
pub const WALL_INSET: f64 = 0.7;
/// The road is walled where it is higher than this (m).
pub const WALL_MIN_HEIGHT: f64 = 0.2;
/// Solid ground beyond the asphalt edge of the upper road (m).
pub const EMBANKMENT_MARGIN: f64 = 0.6;
/// A kart pushed out of a wall rests this far beyond the asphalt edge (m).
const OUTSIDE_EPS: f64 = 0.01;
/// The underside of the deck is this far below its surface (m).
const DECK_THICKNESS: f64 = 0.7;
/// The tunnel is never lower than this (m).
const MIN_CEILING: f64 = 1.6;
/// Extra tunnel length at each portal (m).
const PORTAL_MARGIN: f64 = 1.0;
/// The whole ramp keeps this far from the start line (m).
pub const START_CLEARANCE: f64 = 10.0;
/// The track is at least this many times longer than the bridge.
pub const MIN_LENGTH_RATIO: f64 = 4.0;
/// A crossing this close to parallel is invalid anyway: no division by ~0.
const MIN_TRIG: f64 = 1e-3;

/// Which branch, in driving order from the start line, goes over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Over {
    First,
    /// First the tunnel, then the bridge.
    #[default]
    Second,
}

impl Over {
    /// How a track file names it.
    pub fn key(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Second => "second",
        }
    }
}

/// The `bridge` key of a track file: which crossing is a bridge, and its shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeSpec {
    /// Index into the file's `crossings`.
    pub crossing: usize,
    pub over: Over,
    pub deck_height: f64,
    pub ramp: f64,
}

impl BridgeSpec {
    pub fn at(crossing: usize) -> Self {
        Self {
            crossing,
            over: Over::default(),
            deck_height: DEFAULT_DECK_HEIGHT,
            ramp: DEFAULT_RAMP,
        }
    }
}

/// Half the flat deck (m): it covers the whole footprint of the road underneath.
///
/// `angle` is the acute angle between the branches. The lower road, `width` wide, crosses the
/// upper one obliquely: its footprint along the upper axis is `width / sin` plus the upper
/// road's own half width over `tan` on each end.
pub fn deck_half_length(width: f64, angle: f64) -> f64 {
    let half = width / 2.0;
    half / angle.sin().max(MIN_TRIG) + half / angle.tan().max(MIN_TRIG) + DECK_MARGIN
}

/// Half the tunnel (m), measured along the lower road (same geometry as the deck).
pub fn tunnel_half_length(width: f64, angle: f64) -> f64 {
    let half = width / 2.0;
    (half + EMBANKMENT_MARGIN) / angle.sin().max(MIN_TRIG)
        + half / angle.tan().max(MIN_TRIG)
        + PORTAL_MARGIN
}

/// Half length of the whole raised stretch, ramps included (m).
pub fn bridge_reach(width: f64, angle: f64, bridge: &BridgeSpec) -> f64 {
    deck_half_length(width, angle) + bridge.ramp
}

fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// What a wall did to a kart.
#[derive(PartialEq)]
enum Wall {
    Nothing,
    PushedIn,
    PushedOut,
}

#[derive(Clone, Debug)]
pub struct Levels {
    pub bridge: BridgeSpec,
    pub crossing: Crossing,
    pub s_over: f64,
    pub s_under: f64,
    pub deck_height: f64,
    pub ramp: f64,
    pub deck_half: f64,
    /// Half length of the raised stretch (m).
    pub reach: f64,
    pub tunnel_half: f64,
    /// Half width of the embankment, across the upper road (m).
    pub embankment_half: f64,
    /// Height of the tunnel roof (m).
    pub ceiling: f64,
    /// Height of the road at each centerline sample.
    pub height: Vec<f64>,
    /// Samples with solid walls on both sides of the road.
    pub walled: Vec<bool>,
    /// The raised stretch (ramps included): drawn as geometry, not as floor.
    pub raised: Vec<bool>,
    /// Samples whose road may meet the embankment (the lower branch near the crossing).
    near_under: Vec<bool>,
    /// Samples that make up the embankment: the upper road's raised stretch.
    bank: Vec<usize>,
    half_width: f64,
    length: f64,
}

impl Levels {
    pub fn new(track: &Track, bridge: BridgeSpec, crossing: Crossing) -> Self {
        let (s_over, s_under) = match bridge.over {
            Over::First => (crossing.s_a, crossing.s_b),
            Over::Second => (crossing.s_b, crossing.s_a),
        };
        let deck_half = deck_half_length(track.width, crossing.angle);
        let mut levels = Self {
            bridge,
            crossing,
            s_over,
            s_under,
            deck_height: bridge.deck_height,
            ramp: bridge.ramp,
            deck_half,
            reach: deck_half + bridge.ramp,
            tunnel_half: tunnel_half_length(track.width, crossing.angle),
            embankment_half: track.half_width + EMBANKMENT_MARGIN,
            ceiling: (bridge.deck_height - DECK_THICKNESS).max(MIN_CEILING),
            height: Vec::new(),
            walled: Vec::new(),
            raised: Vec::new(),
            near_under: Vec::new(),
            bank: Vec::new(),
            half_width: track.half_width,
            length: track.length,
        };
        for (i, &s) in track.s.iter().enumerate() {
            let away = levels.wrap(s - s_over).abs();
            let under = levels.wrap(s - s_under).abs();
            let height = levels.deck_height * (1.0 - smoothstep((away - deck_half) / levels.ramp));
            levels.height.push(height);
            levels
                .walled
                .push(height > WALL_MIN_HEIGHT || under <= levels.tunnel_half);
            levels.raised.push(away <= levels.reach);
            levels
                .near_under
                .push(under <= levels.reach + 2.0 * levels.embankment_half);
            if away <= levels.reach + 1.0 {
                levels.bank.push(i);
            }
        }
        levels
    }

    /// Signed arc distance in [-length/2, length/2).
    pub fn wrap(&self, value: f64) -> f64 {
        modulo(value + self.length / 2.0, self.length) - self.length / 2.0
    }

    /// Deck height (m) at arc position `s`, linear between samples.
    pub fn height_at(&self, track: &Track, s: f64) -> f64 {
        let s = modulo(s, self.length);
        let i = track.index_at(s);
        let t = (s - track.s[i]) / track.segment_lengths[i];
        let (h0, h1) = (self.height[i], self.height[(i + 1) % self.height.len()]);
        h0 + (h1 - h0) * t
    }

    /// True if the point of the plane is over the tunnel's floor, or within `margin` metres of
    /// either mouth (the straight stretch of the lower road under the deck).
    pub fn in_tunnel_zone(&self, track: &Track, x: f64, y: f64, margin: f64) -> bool {
        let (cx, cy, heading) = track.pose_at(self.s_under, 0.0);
        let (dx, dy) = (x - cx, y - cy);
        let (sin, cos) = heading.sin_cos();
        (dy * cos - dx * sin).abs() <= self.half_width
            && (dx * cos + dy * sin).abs() <= self.tunnel_half + margin
    }

    /// Keep `kart` out of the walls and the embankment (in place); true if it moved.
    ///
    /// `position` is where the kart is now (on its own branch) and `previous` where it was one
    /// step ago. The correction moves the kart to the surface of the obstacle and removes only
    /// the velocity that points into it: no tangential friction.
    pub fn constrain(
        &self,
        track: &Track,
        kart: &mut KartState,
        position: &TrackPosition,
        previous: Option<&TrackPosition>,
    ) -> bool {
        let wall = self.push_off_wall(track, kart, position, previous);
        // `position` is from before the wall moved the kart: a kart the wall pushed back into
        // the tunnel is in the tunnel, whatever its old lateral offset said.
        let pushed_in = wall == Wall::PushedIn;
        let out_of_ground = self.near_under[position.index]
            && self.push_off_embankment(track, kart, position, pushed_in);
        wall != Wall::Nothing || out_of_ground
    }

    fn push_off_wall(
        &self,
        track: &Track,
        kart: &mut KartState,
        position: &TrackPosition,
        previous: Option<&TrackPosition>,
    ) -> Wall {
        let i = position.index;
        if !self.walled[i] {
            return Wall::Nothing;
        }
        let reach = position.lateral.abs();
        let outer = self.half_width; // the outside face of the wall: the asphalt edge
        let inner = outer - WALL_INSET; // the inside face
        // Inside the walls unless the kart came from the grass (it was beyond the asphalt).
        let inside = previous.is_none_or(|p| p.lateral.abs() <= outer);
        if (inside && reach <= inner) || (!inside && reach > outer) {
            return Wall::Nothing;
        }
        let sign = if position.lateral >= 0.0 { 1.0 } else { -1.0 };
        let [dx, dy] = track.segment_dirs[i];
        let (nx, ny) = (-dy, dx); // left normal: lateral grows along it
        let away = if inside { sign } else { -sign }; // which way the wall blocks the kart
        // Outside, a hair past the face so the next step still sees the kart as outside.
        let shift = if inside {
            inner - reach
        } else {
            outer + OUTSIDE_EPS - reach
        };
        kart.x += sign * nx * shift;
        kart.y += sign * ny * shift;
        cancel(kart, away * nx, away * ny);
        if inside {
            Wall::PushedIn
        } else {
            Wall::PushedOut
        }
    }

    /// Push a kart of the lower branch out of the solid ground under the upper road.
    fn push_off_embankment(
        &self,
        track: &Track,
        kart: &mut KartState,
        position: &TrackPosition,
        pushed_in: bool,
    ) -> bool {
        let inner = self.half_width - WALL_INSET;
        if self.walled[position.index] && (pushed_in || position.lateral.abs() <= inner + 1e-6) {
            return false; // inside the tunnel
        }
        let Some((dx, dy, depth)) = self.bank_hit(track, kart.x, kart.y) else {
            return false;
        };
        kart.x += dx * depth;
        kart.y += dy * depth;
        cancel(kart, -dx, -dy);
        true
    }

    /// `(dx, dy, depth)` to push a point out of the embankment, or None if it is outside:
    /// the unit direction of the shortest way out and how far.
    fn bank_hit(&self, track: &Track, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        let nearest = argmin(self.bank.iter().map(|&i| {
            let (dx, dy) = (track.points[i][0] - x, track.points[i][1] - y);
            dx * dx + dy * dy
        }));
        if nearest == 0 || nearest + 1 == self.bank.len() {
            return None; // beyond the end of the raised stretch
        }
        let pos = track.project(x, y, self.bank[nearest]);
        let along = self.wrap(pos.s - self.s_over);
        let across = pos.lateral.abs();
        if across >= self.embankment_half || along.abs() >= self.reach {
            return None;
        }
        let [ux, uy] = track.segment_dirs[pos.index];
        if self.embankment_half - across <= self.reach - along.abs() {
            let side = if pos.lateral >= 0.0 { 1.0 } else { -1.0 };
            return Some((-uy * side, ux * side, self.embankment_half - across));
        }
        let end = if along >= 0.0 { 1.0 } else { -1.0 };
        Some((ux * end, uy * end, self.reach - along.abs()))
    }
}

/// Remove the velocity component along `(ox, oy)` (the way the kart is blocked).
fn cancel(kart: &mut KartState, ox: f64, oy: f64) {
    let into = kart.vx * ox + kart.vy * oy;
    if into > 0.0 {
        kart.vx -= into * ox;
        kart.vy -= into * oy;
    }
}
