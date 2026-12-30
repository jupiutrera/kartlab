//! The three goals of a circuit against the clock: the gold, a lap without touching the grass
//! and three big turbos in one lap.
//!
//! The gold is in the record. The other two are kept apart, in a small file for each circuit
//! that says only whether they have been done, so losing the record does not lose them.

use std::fs;
use std::path::PathBuf;

use kart_core::drift::DriftState;
use kart_core::io::write_atomic;
use kart_core::race::Racer;
use kart_core::timetrial::record_filename;
use kart_core::track::Track;
use kart_render::sparks::level_of;
use serde::{Deserialize, Serialize};

use crate::paths::Paths;

/// Turbos in one lap, and the smallest that counts: yellow. The cyan ones come out of a touch of
/// the button on a straight, thirty in a lap.
pub const TURBOS: u32 = 3;
const LEVEL: usize = 2;

/// Whether this step has let go of a drift with a turbo that counts. That of the start is not one
/// of a drift.
pub fn is_big_turbo(before: &DriftState, after: &DriftState) -> bool {
    before.active && after.push_id > before.push_id && level_of(before.charge()) >= LEVEL
}

/// What the player has done on a circuit, apart from the gold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Done {
    /// A lap without touching the grass.
    pub clean: bool,
    pub turbos: bool,
}

/// A goal by its short name, and whether it is done.
pub type Goal = (&'static str, bool);

impl Done {
    pub fn load(paths: &Paths, track: &Track) -> Self {
        // A damaged file is as good as none: the goals can be done again.
        fs::read_to_string(file(paths, track))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    /// The goals of the circuit. `gold` is whether the record has it, or `None` if there is no AI
    /// to set it; `turbos` is whether they can be done there.
    pub fn list(self, gold: Option<bool>, turbos: bool) -> Vec<Goal> {
        let gold = gold.map(|gold| ("Oro", gold));
        let turbos = (turbos || self.turbos).then_some(("3 turbos", self.turbos));
        let clean = Some(("Sin hierba", self.clean));
        [gold, clean, turbos].into_iter().flatten().collect()
    }
}

fn file(paths: &Paths, track: &Track) -> PathBuf {
    let folder = paths.records().join("objetivos");
    folder.join(record_filename(track))
}

/// Follows the laps of the player and keeps what they do.
#[derive(Clone, Debug)]
pub struct Goals {
    pub done: Done,
    file: PathBuf,
    /// In this lap.
    grass: bool,
    turbos: u32,
}

impl Goals {
    pub fn new(paths: &Paths, track: &Track) -> Self {
        Self {
            done: Done::load(paths, track),
            file: file(paths, track),
            grass: false,
            turbos: 0,
        }
    }

    /// A lap starts.
    pub fn begin(&mut self) {
        (self.grass, self.turbos) = (false, 0);
    }

    /// Account for one step driven by hand. How many big turbos there are in this lap, if it has
    /// just given one.
    pub fn follow(
        &mut self,
        racer: &Racer,
        before: &DriftState,
        after: &DriftState,
    ) -> Option<u32> {
        self.grass |= racer.on_grass();
        if !is_big_turbo(before, after) {
            return None;
        }
        self.turbos += 1;
        if self.turbos == TURBOS && !self.done.turbos {
            self.done.turbos = true;
            self.save();
        }
        Some(self.turbos)
    }

    /// A lap ends, `valid` if the player drove all of it. Whether it is their first clean one.
    pub fn on_lap(&mut self, valid: bool) -> bool {
        let first = valid && !self.grass && !self.done.clean;
        if first {
            self.done.clean = true;
            self.save();
        }
        self.begin();
        first
    }

    /// If the disk refuses, they last as long as the game: the record says that it was not saved.
    fn save(&self) {
        if let Ok(text) = serde_json::to_string(&self.done) {
            let _ = write_atomic(&self.file, format!("{text}\n").as_bytes());
        }
    }
}
