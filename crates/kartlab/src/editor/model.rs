//! The design being edited and its undo history. Nothing here knows about the screen.

use std::collections::VecDeque;

use kart_core::math::round_to;
use kart_core::trackcheck::{
    MAX_COORDINATE, MAX_RADIUS, MAX_WIDTH, MIN_CORNERS, MIN_RADIUS, MIN_WIDTH,
};
use kart_core::trackedit;
use kart_core::trackfile::{MAX_DECORATION_SEED, TrackSpec};

/// Undo steps kept.
pub const HISTORY_LIMIT: usize = 200;
/// Repeated nudges of one thing within this many seconds are one undo step.
pub const COALESCE_WINDOW: f64 = 0.8;
/// Corner positions are kept to 0.1 m, so the JSON stays readable.
const DECIMALS: usize = 1;

/// The circuit a new design starts from.
pub fn new_track() -> TrackSpec {
    TrackSpec {
        name: "Nuevo circuito".to_owned(),
        width: 12.0,
        corners: vec![
            [0.0, 0.0, 40.0],
            [260.0, 0.0, 40.0],
            [340.0, 110.0, 40.0],
            [260.0, 220.0, 40.0],
            [0.0, 220.0, 40.0],
            [-80.0, 110.0, 40.0],
        ],
        decoration_seed: 0,
        crossings: Vec::new(),
        start: None,
        bridge: None,
    }
}

/// What a nudge was done to.
#[derive(Clone, Copy, PartialEq)]
enum Nudged {
    Radius(usize),
    Position(usize),
    Width,
    Seed,
}

/// What `toggle_bridge` left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Toggled {
    Bridge,
    Level,
    /// The one bridge a file may have is at another crossing.
    Busy,
}

/// The track being edited, with a bounded undo/redo history.
///
/// A history entry is just the previous design, so undoing restores it exactly. A drag changes
/// the design many times but is one step (`begin_drag` / `end_drag`), and so are repeated
/// nudges of one thing within [`COALESCE_WINDOW`] seconds.
pub struct EditorModel {
    spec: TrackSpec,
    saved: Option<TrackSpec>,
    undo: VecDeque<TrackSpec>,
    redo: Vec<TrackSpec>,
    drag_origin: Option<TrackSpec>,
    last_nudge: Option<(Nudged, f64)>,
}

fn metres(value: f64) -> f64 {
    round_to(value.clamp(-MAX_COORDINATE, MAX_COORDINATE), DECIMALS)
}

impl EditorModel {
    /// `saved` is false for a design that is in no file yet.
    pub fn new(spec: TrackSpec, saved: bool) -> Self {
        Self {
            saved: saved.then(|| spec.clone()),
            spec,
            undo: VecDeque::new(),
            redo: Vec::new(),
            drag_origin: None,
            last_nudge: None,
        }
    }

    /// An undo goes back to `earlier`.
    pub fn since(mut self, earlier: TrackSpec) -> Self {
        if earlier != self.spec {
            self.undo.push_back(earlier);
        }
        self
    }

    pub fn spec(&self) -> &TrackSpec {
        &self.spec
    }

    pub fn dirty(&self) -> bool {
        self.saved.as_ref() != Some(&self.spec)
    }

    pub fn mark_saved(&mut self) {
        self.saved = Some(self.spec.clone());
    }

    pub fn dragging(&self) -> bool {
        self.drag_origin.is_some()
    }

    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    fn record(&mut self, before: TrackSpec, nudged: Option<(Nudged, f64)>) {
        let same_gesture = matches!(
            (nudged, self.last_nudge),
            (Some((what, now)), Some((last, then))) if what == last && now - then <= COALESCE_WINDOW
        );
        if !same_gesture {
            if self.undo.len() == HISTORY_LIMIT {
                self.undo.pop_front();
            }
            self.undo.push_back(before);
        }
        self.last_nudge = nudged;
        self.redo.clear();
    }

    fn change(&mut self, spec: TrackSpec, nudged: Option<(Nudged, f64)>) -> bool {
        if spec == self.spec {
            return false;
        }
        let before = std::mem::replace(&mut self.spec, spec);
        if self.drag_origin.is_none() {
            self.record(before, nudged);
        }
        true
    }

    /// Replace the design as one undoable step. False if nothing changed.
    pub fn apply(&mut self, spec: TrackSpec) -> bool {
        self.change(spec, None)
    }

    /// An edit that moves the road: the crossings and the start line stay on it.
    fn reshape(
        &mut self,
        edit: impl FnOnce(&mut TrackSpec),
        nudged: Option<(Nudged, f64)>,
    ) -> bool {
        let mut spec = self.spec.clone();
        edit(&mut spec);
        let spec = trackedit::follow_crossings(&spec, Some(&self.spec));
        self.change(spec, nudged)
    }

    pub fn undo(&mut self) -> bool {
        if self.dragging() {
            return false;
        }
        let Some(spec) = self.undo.pop_back() else {
            return false;
        };
        self.redo.push(std::mem::replace(&mut self.spec, spec));
        self.last_nudge = None;
        true
    }

    pub fn redo(&mut self) -> bool {
        if self.dragging() {
            return false;
        }
        let Some(spec) = self.redo.pop() else {
            return false;
        };
        self.undo.push_back(std::mem::replace(&mut self.spec, spec));
        self.last_nudge = None;
        true
    }

    /// Start a gesture: every change until `end_drag` is one undo step.
    pub fn begin_drag(&mut self) {
        if self.drag_origin.is_none() {
            self.drag_origin = Some(self.spec.clone());
        }
    }

    pub fn end_drag(&mut self) -> bool {
        match self.drag_origin.take() {
            Some(origin) if origin != self.spec => {
                self.record(origin, None);
                true
            }
            _ => false,
        }
    }

    pub fn move_corner(&mut self, index: usize, x: f64, y: f64) -> bool {
        self.reshape(
            |spec| {
                let corner = &mut spec.corners[index];
                [corner[0], corner[1]] = [metres(x), metres(y)];
            },
            None,
        )
    }

    /// Insert a corner on the side from corner `edge` to the next one, at (x, y). It starts a
    /// drag, so inserting and placing it is one undo step. Returns the new corner's index.
    pub fn insert_corner(&mut self, edge: usize, x: f64, y: f64) -> usize {
        let corners = &self.spec.corners;
        let (a, b) = (corners[edge], corners[(edge + 1) % corners.len()]);
        let radius = ((a[2] + b[2]) / 2.0)
            .round_ties_even()
            .clamp(MIN_RADIUS, MAX_RADIUS);
        let index = edge + 1;
        self.begin_drag();
        self.reshape(
            |spec| spec.corners.insert(index, [metres(x), metres(y), radius]),
            None,
        );
        index
    }

    pub fn delete_corner(&mut self, index: usize) -> bool {
        self.spec.corners.len() > MIN_CORNERS
            && self.reshape(
                |spec| {
                    spec.corners.remove(index);
                },
                None,
            )
    }

    pub fn set_radius(&mut self, index: usize, radius: f64, now: f64) -> bool {
        self.reshape(
            |spec| {
                spec.corners[index][2] = round_to(radius.clamp(MIN_RADIUS, MAX_RADIUS), DECIMALS);
            },
            Some((Nudged::Radius(index), now)),
        )
    }

    pub fn nudge_corner(&mut self, index: usize, dx: f64, dy: f64, now: f64) -> bool {
        self.reshape(
            |spec| {
                let corner = &mut spec.corners[index];
                [corner[0], corner[1]] = [metres(corner[0] + dx), metres(corner[1] + dy)];
            },
            Some((Nudged::Position(index), now)),
        )
    }

    pub fn set_width(&mut self, width: f64, now: f64) -> bool {
        self.reshape(
            |spec| spec.width = round_to(width.clamp(MIN_WIDTH, MAX_WIDTH), DECIMALS),
            Some((Nudged::Width, now)),
        )
    }

    /// Any number: it wraps around the seeds a file can hold.
    pub fn set_seed(&mut self, seed: i64, now: f64) -> bool {
        let seed = seed.rem_euclid(MAX_DECORATION_SEED as i64 + 1) as u64;
        let spec = TrackSpec {
            decoration_seed: seed,
            ..self.spec.clone()
        };
        self.change(spec, Some((Nudged::Seed, now)))
    }

    pub fn set_name(&mut self, name: &str) -> bool {
        let spec = TrackSpec {
            name: name.trim().to_owned(),
            ..self.spec.clone()
        };
        self.change(spec, None)
    }

    /// Declare the real cut nearest to `near` as a crossing. False if there is none.
    pub fn declare_crossing(&mut self, near: Option<[f64; 2]>) -> bool {
        trackedit::declare_crossing(&self.spec, near).is_some_and(|spec| self.apply(spec))
    }

    pub fn remove_crossing(&mut self, index: usize) -> bool {
        self.apply(trackedit::remove_crossing(&self.spec, index))
    }

    /// Put the start line where the road passes nearest to (x, y). False if nothing changed:
    /// without crossings the line goes by itself on a straight.
    pub fn move_start(&mut self, x: f64, y: f64) -> bool {
        trackedit::move_start(&self.spec, [x, y]).is_some_and(|spec| self.apply(spec))
    }

    /// Level crossing <-> bridge.
    pub fn toggle_bridge(&mut self, index: usize) -> Toggled {
        let Some(spec) = trackedit::toggle_bridge(&self.spec, index) else {
            return Toggled::Busy;
        };
        let state = if spec.bridge.is_some() {
            Toggled::Bridge
        } else {
            Toggled::Level
        };
        self.apply(spec);
        state
    }

    /// Swap the branch that goes over. False if the crossing is not the bridge.
    pub fn flip_over(&mut self, index: usize) -> bool {
        trackedit::flip_over(&self.spec, index).is_some_and(|spec| self.apply(spec))
    }
}
