//! One kart driving on a track: physics, surface, progress and lap times.

use std::sync::Arc;

use crate::drift::{DriftState, step_drift};
use crate::kart::{DT, KartParams, KartState, step_kart};
use crate::math::{modulo, wrap_angle};
use crate::progress::Progress;
use crate::track::{Track, TrackPosition};

/// Grass around the track's bounding box before an invisible wall (m).
pub const WORLD_MARGIN: f64 = 60.0;
/// Any larger jump along the centerline in one step is a shortcut (m).
const MAX_STEP_DISTANCE: f64 = 5.0;
/// On tracks with crossings a lap needs driving through every tenth of it.
const LAP_SECTORS: u32 = 10;

/// Where and how a kart starts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Start {
    pub s: f64,
    pub lateral: f64,
    pub heading_offset: f64,
    pub speed: f64,
}

#[derive(Clone, Debug)]
pub struct Racer {
    pub track: Arc<Track>,
    pub params: KartParams,
    pub kart: KartState,
    /// How fast the time of this kart goes: below 1 it drives the same, in slow motion. Its
    /// speeds are in its own time. Only the AI of the races uses it.
    pub pace: f64,
    pub position: TrackPosition,
    pub progress: Progress,
    /// Time since the start (s).
    pub time: f64,
    pub lap_times: Vec<f64>,
    /// The kart hit a wall of the bridge or the tunnel in the last step.
    pub wall_hit: bool,
    lap_start: f64,
    laps: u32,
    visited: u32,
    grass: bool,
}

impl Racer {
    pub fn new(track: Arc<Track>, start: Start) -> Self {
        let mut racer = Self {
            params: KartParams::default(),
            kart: KartState::default(),
            pace: 1.0,
            position: TrackPosition {
                index: 0,
                s: 0.0,
                lateral: 0.0,
            },
            progress: Progress::new(track.length, 0.0),
            time: 0.0,
            lap_times: Vec::new(),
            wall_hit: false,
            lap_start: 0.0,
            laps: 0,
            visited: 0,
            grass: false,
            track,
        };
        racer.reset(start);
        racer
    }

    pub fn reset(&mut self, start: Start) {
        let (x, y, heading) = self.track.pose_at(start.s, start.lateral);
        let heading = heading + start.heading_offset;
        self.kart = KartState::at(x, y, heading);
        self.kart.vx = start.speed * heading.cos();
        self.kart.vy = start.speed * heading.sin();
        // With crossings the start belongs to the branch of `start.s`, even on the crossing.
        self.position = self
            .track
            .locate_following(x, y, Some(self.track.index_at(start.s)));
        self.progress = Progress::new(self.track.length, self.position.s);
        self.time = 0.0;
        self.lap_times.clear();
        self.wall_hit = false;
        self.lap_start = 0.0;
        self.laps = 0;
        self.visited = 0;
        self.update_surface();
    }

    /// Tracks whose crossings are all on one level: the second road is asphalt too.
    fn has_flat_crossing(&self) -> bool {
        !self.track.crossings.is_empty() && self.track.levels.is_none()
    }

    /// True if the kart is on no part of the track.
    pub fn on_grass(&self) -> bool {
        if self.has_flat_crossing() {
            return self.grass;
        }
        self.position.lateral.abs() > self.track.half_width
    }

    /// Height (m) of the ground under the kart: 0 except on a bridge and its ramps (a kart on
    /// the grass beside them is on the ground).
    pub fn level_z(&self) -> f64 {
        if self.position.lateral.abs() > self.track.half_width {
            return 0.0;
        }
        self.track.height_at(self.position.s)
    }

    /// Move the kart by `(dx, dy)` metres outside of the physics step (a nudge from another
    /// kart). Progress is untouched: the next step counts it as part of what the kart moved.
    pub fn displace(&mut self, dx: f64, dy: f64) {
        self.kart.x += dx;
        self.kart.y += dy;
        self.keep_in_world();
        self.relocate();
        self.update_surface();
    }

    fn relocate(&mut self) {
        self.position = self
            .track
            .locate_from(self.kart.x, self.kart.y, self.position.index);
    }

    fn update_surface(&mut self) {
        if self.has_flat_crossing() {
            self.grass = !self.track.contains(self.kart.x, self.kart.y);
        }
    }

    pub fn speed(&self) -> f64 {
        self.kart.forward_speed()
    }

    /// Completed laps. On a track with crossings a lap only counts if the kart also drove
    /// forward through every tenth of the track since the last one, so repeating a lobe of an
    /// eight adds nothing.
    pub fn laps(&self) -> u32 {
        if self.track.crossings.is_empty() {
            self.progress.laps
        } else {
            self.laps
        }
    }

    /// Time spent on the current lap (s).
    pub fn lap_time(&self) -> f64 {
        self.time - self.lap_start
    }

    pub fn best_lap(&self) -> Option<f64> {
        self.lap_times.iter().copied().reduce(f64::min)
    }

    /// Kart heading minus track heading, in [-pi, pi].
    pub fn heading_error(&self) -> f64 {
        wrap_angle(self.kart.heading - self.track.heading_at_index(self.position.index))
    }

    /// Advance one physics step and return the net progress gained (m).
    pub fn step(&mut self, steer: f64, throttle: f64) -> f64 {
        let grass = self.on_grass();
        let dt = DT * self.pace;
        step_kart(&mut self.kart, steer, throttle, grass, &self.params, dt);
        self.after_move()
    }

    /// `step` with the drift button.
    pub fn step_drifting(&mut self, steer: f64, throttle: f64, drift: &mut DriftState) -> f64 {
        let grass = self.on_grass();
        step_drift(
            &mut self.kart,
            steer,
            throttle,
            grass,
            &self.params,
            DT * self.pace,
            drift,
        );
        self.after_move()
    }

    fn after_move(&mut self) -> f64 {
        self.keep_in_world();
        let previous = self.position;
        self.relocate();
        self.collide(&previous);
        self.update_surface();
        let laps = self.progress.laps;
        let length = self.track.length;
        // Not from `previous`: a nudge may have moved the kart since the last step.
        let counted = self.progress.s();
        let jump = modulo(self.position.s - counted + length / 2.0, length) - length / 2.0;
        let crossings = !self.track.crossings.is_empty();
        let delta = if jump.abs() <= MAX_STEP_DISTANCE {
            self.progress.update(self.position.s)
        } else if crossings {
            // A branch switch at a crossing: s jumps although the kart barely moved. It never
            // credits distance; it is charged as the way back along the centerline, so any
            // closed loop (one lobe over and over) nets zero, however it is driven.
            let back = modulo(self.position.s - counted, length);
            let delta = if back > 0.0 { back - length } else { 0.0 };
            self.progress.charge(self.position.s, delta);
            delta
        } else {
            self.progress.rebase(self.position.s);
            0.0
        };
        self.time += DT;
        let mut finished = self.progress.laps > laps;
        if crossings {
            if delta > 0.0 {
                let sector = self.position.s / length * f64::from(LAP_SECTORS);
                self.visited |= 1 << (sector as u32 % LAP_SECTORS);
            }
            finished &= self.visited == (1 << LAP_SECTORS) - 1;
            if finished {
                self.laps += 1;
                self.visited = 0;
            }
        }
        if finished {
            self.lap_times.push(self.time - self.lap_start);
            self.lap_start = self.time;
        }
        delta
    }

    /// Walls of the bridge and tunnel, and the solid ground under the ramps.
    fn collide(&mut self, previous: &TrackPosition) {
        self.wall_hit = false;
        let track = Arc::clone(&self.track);
        let Some(levels) = &track.levels else { return };
        for _ in 0..2 {
            // A push out of the ground can end against a wall.
            if !levels.constrain(&track, &mut self.kart, &self.position, Some(previous)) {
                break;
            }
            self.wall_hit = true;
            self.relocate();
        }
    }

    fn keep_in_world(&mut self) {
        let [xmin, ymin, xmax, ymax] = self.track.bounds;
        let kart = &mut self.kart;
        let (low, high) = (xmin - WORLD_MARGIN, xmax + WORLD_MARGIN);
        if !(low..=high).contains(&kart.x) {
            kart.x = kart.x.clamp(low, high);
            kart.vx = 0.0;
        }
        let (low, high) = (ymin - WORLD_MARGIN, ymax + WORLD_MARGIN);
        if !(low..=high).contains(&kart.y) {
            kart.y = kart.y.clamp(low, high);
            kart.vy = 0.0;
        }
    }
}
