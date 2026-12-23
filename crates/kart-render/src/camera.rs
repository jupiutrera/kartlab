//! Cameras for the pseudo-3D view.
//!
//! A [`Lens`] is the fixed part (height, pitch, field of view, fog) from which the floor tables
//! are precomputed. A [`CameraPose`] is where it is this frame. The controllers move the pose
//! smoothly: positions ease towards their target and the heading turns with damping and a maximum
//! angular speed, so the view never snaps or shakes.

use std::f64::consts::{FRAC_PI_2, PI};

use kart_core::kart::KartState;
use kart_core::math::wrap_angle;
use kart_core::track::Track;

const DEGREE: f64 = PI / 180.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    /// Camera height above the ground (m).
    pub height: f64,
    /// Downward tilt (rad); pi/2 looks straight down.
    pub pitch: f64,
    /// Horizontal field of view (rad).
    pub fov: f64,
    /// Fog begins at this distance along the view (m).
    pub fog_start: f64,
    /// Fully fogged from this distance on (m).
    pub fog_end: f64,
    /// Floor rows farther than this are left to the sky (m).
    pub far: f64,
}

pub const CHASE: Lens = Lens {
    height: 3.2,
    pitch: 7.0 * DEGREE,
    fov: 70.0 * DEGREE,
    fog_start: 110.0,
    fog_end: 320.0,
    far: 420.0,
};
pub const BROADCAST: Lens = Lens {
    height: 20.0,
    pitch: 30.0 * DEGREE,
    fov: 62.0 * DEGREE,
    fog_start: 110.0,
    fog_end: 300.0,
    far: 380.0,
};
pub const TOP: Lens = Lens {
    height: 60.0,
    pitch: FRAC_PI_2,
    fov: 60.0 * DEGREE,
    fog_start: 1e9,
    fog_end: 2e9,
    far: 1e9,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraPose {
    pub x: f64,
    pub y: f64,
    pub heading: f64,
    /// Height of the camera above its lens height: on a bridge, in a tunnel (m).
    pub z: f64,
}

/// Screen geometry of a lens on a picture of a given size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    pub width: i32,
    pub height: i32,
    pub lens: Lens,
    /// Focal length (px).
    pub focal: f64,
}

impl Projection {
    pub fn new(width: i32, height: i32, lens: Lens) -> Self {
        Self {
            width,
            height,
            lens,
            focal: f64::from(width) / 2.0 / (lens.fov / 2.0).tan(),
        }
    }

    pub fn centre(&self) -> (f64, f64) {
        (f64::from(self.width) / 2.0, f64::from(self.height) / 2.0)
    }

    /// Screen row of the horizon; minus infinity when looking straight down.
    pub fn horizon(&self) -> f64 {
        if self.lens.pitch >= FRAC_PI_2 - 1e-6 {
            return f64::NEG_INFINITY;
        }
        f64::from(self.height) / 2.0 - self.focal * self.lens.pitch.tan()
    }

    /// The projection from one camera pose, ready for many points.
    pub fn from(&self, pose: &CameraPose) -> View {
        let (sin_h, cos_h) = pose.heading.sin_cos();
        let (sin_p, cos_p) = self.lens.pitch.sin_cos();
        let eye = self.lens.height + pose.z;
        View {
            x: pose.x,
            y: pose.y,
            eye,
            sin_h,
            cos_h,
            sin_p,
            cos_p,
            focal: self.focal,
            centre: self.centre(),
        }
    }
}

/// A point on the screen: column, row and depth (m). A depth of 0 or less is behind the camera.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Projected {
    pub x: f64,
    pub y: f64,
    pub depth: f64,
}

/// A [`Projection`] placed at a [`CameraPose`].
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub x: f64,
    pub y: f64,
    /// Height of the camera over the ground (m).
    pub eye: f64,
    sin_h: f64,
    cos_h: f64,
    sin_p: f64,
    cos_p: f64,
    pub focal: f64,
    pub centre: (f64, f64),
}

impl View {
    /// Where a world point lands on the screen.
    #[inline]
    pub fn project(&self, x: f64, y: f64, z: f64) -> Projected {
        let (dx, dy, up) = (x - self.x, y - self.y, z - self.eye);
        let ahead = dx * self.cos_h + dy * self.sin_h;
        let right = dx * self.sin_h - dy * self.cos_h;
        let depth = ahead * self.cos_p - up * self.sin_p;
        let vertical = ahead * self.sin_p + up * self.cos_p;
        let safe = if depth.abs() < 1e-6 { 1e-6 } else { depth };
        Projected {
            x: self.centre.0 + self.focal * right / safe,
            y: self.centre.1 - self.focal * vertical / safe,
            depth,
        }
    }

    /// Only the depth of a world point (m).
    #[inline]
    pub fn depth(&self, x: f64, y: f64, z: f64) -> f64 {
        let (dx, dy, up) = (x - self.x, y - self.y, z - self.eye);
        (dx * self.cos_h + dy * self.sin_h) * self.cos_p - up * self.sin_p
    }
}

/// Damped turn towards `target` that never exceeds `max_speed` rad/s.
fn approach_angle(current: f64, target: f64, rate: f64, max_speed: f64, dt: f64) -> f64 {
    let step = wrap_angle(target - current) * (1.0 - (-rate * dt).exp());
    let limit = max_speed * dt;
    current + step.clamp(-limit, limit)
}

/// The share of a distance covered in `dt` when easing at `rate` (1/s).
fn eased(rate: f64, dt: f64) -> f64 {
    1.0 - (-rate * dt).exp()
}

/// The camera ducks this far before the mouth of a tunnel (m).
const TUNNEL_MARGIN: f64 = 12.0;
/// Eye height below the tunnel roof (m).
const TUNNEL_HEADROOM: f64 = 0.4;
/// The camera follows the height of the road at this rate (1/s).
const RISE_RATE: f64 = 8.0;

/// Height of a camera over its lens height on a track with a bridge.
///
/// It follows the road under the kart (up the ramps and onto the deck, down again). A camera that
/// ducks (the chase one) also drops below the roof of the tunnel before it gets there, so it never
/// ends up inside the deck. Without levels it is 0 and nothing else changes.
#[derive(Clone, Debug, Default)]
struct RideHeight {
    duck: bool,
    hint: Option<usize>,
    z: Option<f64>,
}

impl RideHeight {
    fn reset(&mut self) {
        self.hint = None;
        self.z = None;
    }

    fn update(
        &mut self,
        kart: &KartState,
        eye: (f64, f64),
        dt: f64,
        track: &Track,
        lens: &Lens,
    ) -> f64 {
        let Some(levels) = &track.levels else {
            return 0.0;
        };
        let position = track.locate_following(kart.x, kart.y, self.hint);
        self.hint = Some(position.index);
        let ground = if position.lateral.abs() > track.half_width {
            0.0
        } else {
            track.height_at(position.s)
        };
        let ducks =
            self.duck && ground < 0.5 && levels.in_tunnel_zone(track, eye.0, eye.1, TUNNEL_MARGIN);
        let target = if ducks {
            (levels.ceiling - TUNNEL_HEADROOM - lens.height).min(0.0)
        } else {
            ground
        };
        let z = self
            .z
            .map_or(target, |z| z + (target - z) * eased(RISE_RATE, dt));
        self.z = Some(z);
        z
    }
}

/// Which camera follows the kart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CameraKind {
    /// Behind the kart, a little raised.
    #[default]
    Chase,
    /// High and steady, like a TV camera.
    Broadcast,
    /// Straight down over the kart, north always up.
    Top,
}

impl CameraKind {
    pub const ALL: [Self; 3] = [Self::Chase, Self::Broadcast, Self::Top];

    /// The name used in the settings file and on the command line.
    pub fn key(self) -> &'static str {
        match self {
            Self::Chase => "chase",
            Self::Broadcast => "broadcast",
            Self::Top => "top",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|camera| camera.key() == key)
    }

    /// The name shown to the player where there is room.
    pub fn name(self) -> &'static str {
        match self {
            Self::Chase => "persecución",
            Self::Broadcast => "retransmisión",
            Self::Top => "cenital",
        }
    }

    /// The name shown in the panel of the model.
    pub fn short_name(self) -> &'static str {
        match self {
            Self::Chase => "Persecución",
            Self::Broadcast => "Retransm.",
            Self::Top => "Cenital",
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }

    pub fn lens(self) -> Lens {
        match self {
            Self::Chase => CHASE,
            Self::Broadcast => BROADCAST,
            Self::Top => TOP,
        }
    }
}

/// A camera that follows a kart.
#[derive(Clone, Debug)]
pub struct Camera {
    pub kind: CameraKind,
    /// How far behind the kart it stays (m).
    pub distance: f64,
    turn_rate: f64,
    max_turn: f64,
    pose: Option<CameraPose>,
    /// Point the broadcast camera looks at.
    focus: (f64, f64),
    /// Centerline index of the previous frame.
    hint: Option<usize>,
    ride: RideHeight,
}

impl Camera {
    pub fn new(kind: CameraKind) -> Self {
        let (distance, turn_rate, max_turn) = match kind {
            CameraKind::Chase => (8.0, 4.0, 1.8),
            CameraKind::Broadcast => (28.0, 1.2, 0.6),
            CameraKind::Top => (0.0, 0.0, 0.0),
        };
        let ride = RideHeight {
            duck: kind == CameraKind::Chase,
            ..RideHeight::default()
        };
        Self {
            kind,
            distance,
            turn_rate,
            max_turn,
            pose: None,
            focus: (0.0, 0.0),
            hint: None,
            ride,
        }
    }

    /// Where it was in the last update.
    pub fn pose(&self) -> Option<CameraPose> {
        self.pose
    }

    /// Start again from the kart: the next update puts the camera there without easing.
    pub fn reset(&mut self) {
        self.pose = None;
    }

    pub fn update(&mut self, kart: &KartState, dt: f64, track: &Track) -> CameraPose {
        if self.pose.is_none() {
            self.hint = None;
            self.ride.reset();
        }
        let pose = match self.kind {
            CameraKind::Chase => self.chase(kart, dt, track),
            CameraKind::Broadcast => self.broadcast(kart, dt, track),
            CameraKind::Top => {
                let last = self.pose.unwrap_or(CameraPose {
                    x: kart.x,
                    y: kart.y,
                    ..CameraPose::default()
                });
                let k = eased(4.0, dt);
                let (x, y) = (
                    last.x + (kart.x - last.x) * k,
                    last.y + (kart.y - last.y) * k,
                );
                CameraPose {
                    x,
                    y,
                    heading: FRAC_PI_2,
                    z: 0.0,
                }
            }
        };
        self.pose = Some(pose);
        pose
    }

    fn chase(&mut self, kart: &KartState, dt: f64, track: &Track) -> CameraPose {
        let last = self.pose.unwrap_or(CameraPose {
            x: kart.x,
            y: kart.y,
            heading: kart.heading,
            z: 0.0,
        });
        let heading = approach_angle(
            last.heading,
            kart.heading,
            self.turn_rate,
            self.max_turn,
            dt,
        );
        let x = kart.x - heading.cos() * self.distance;
        let y = kart.y - heading.sin() * self.distance;
        let k = eased(12.0, dt);
        let (x, y) = (last.x + (x - last.x) * k, last.y + (y - last.y) * k);
        let z = self.ride.update(kart, (x, y), dt, track, &CHASE);
        CameraPose { x, y, heading, z }
    }

    /// It looks along the track at the kart's position, not along the kart's own heading, so an
    /// erratic driver does not shake it.
    fn broadcast(&mut self, kart: &KartState, dt: f64, track: &Track) -> CameraPose {
        // At a level crossing the nearest part of the track flips between the two roads, so the
        // heading would snap 90 degrees; the hint keeps the kart's branch.
        let position = track.locate_following(kart.x, kart.y, self.hint);
        self.hint = Some(position.index);
        let target = track.heading_at_index(position.index);
        let last = self.pose.unwrap_or_else(|| {
            self.focus = (kart.x, kart.y);
            CameraPose {
                x: kart.x,
                y: kart.y,
                heading: target,
                z: 0.0,
            }
        });
        let k = eased(3.0, dt);
        self.focus.0 += (kart.x - self.focus.0) * k;
        self.focus.1 += (kart.y - self.focus.1) * k;
        let heading = approach_angle(last.heading, target, self.turn_rate, self.max_turn, dt);
        let x = self.focus.0 - heading.cos() * self.distance;
        let y = self.focus.1 - heading.sin() * self.distance;
        let z = self.ride.update(kart, (x, y), dt, track, &BROADCAST);
        CameraPose { x, y, heading, z }
    }
}
