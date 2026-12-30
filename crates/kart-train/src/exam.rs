//! The exam of a run: its best policy drives some laps on each of the reserved tracks, which it
//! has never seen. `eval_best_model.yaml` keeps how it went, and that decides whether the game
//! races with it without being asked.

use std::fs;
use std::path::{Path, PathBuf};

use kart_core::tracksets::EVAL_TRACKS;
use serde::{Deserialize, Serialize};

use crate::evaluate::{EvalResult, TrackResult};
use crate::run::{RunPaths, write_yaml};

/// Laps on each track, without leaving it.
pub const LAPS: u32 = 3;
/// Tracks that it has to complete to pass, of the [`EVAL_TRACKS`].
pub const PASS: usize = 18;

/// The names of its tracks: all the reserved ones.
pub fn tracks() -> Vec<String> {
    (1..=EVAL_TRACKS).map(|n| format!("eval:{n}")).collect()
}

#[derive(Serialize)]
struct Report<'a> {
    model: &'a str,
    laps: u32,
    success_rate: f64,
    progress_mean: f64,
    lap_time_mean: Option<f64>,
    drifting_mean: f64,
    tracks: &'a [TrackResult],
}

/// Write how the exam of a model of `run` went, in the `eval_<model>.yaml` that it returns.
pub fn keep(run: &RunPaths, model: &Path, result: &EvalResult) -> Result<PathBuf, String> {
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    let path = run.root.join(format!("eval_{stem}.yaml"));
    let report = Report {
        model: &model.file_name().unwrap_or_default().to_string_lossy(),
        laps: LAPS,
        success_rate: result.success_rate(),
        progress_mean: result.progress_mean(),
        lap_time_mean: result.lap_time_mean(),
        drifting_mean: result.drifting_mean(),
        tracks: &result.tracks,
    };
    write_yaml(&path, &report)?;
    Ok(path)
}

/// How many of the tracks the best policy of `run` completed. `None` if it has not taken the
/// exam, or if what the file says is not one: it used to be written for any track and any laps.
pub fn grade(run: &RunPaths) -> Option<usize> {
    #[derive(Deserialize)]
    struct Driven {
        track: String,
    }
    #[derive(Deserialize)]
    struct Taken {
        laps: u32,
        success_rate: f64,
        tracks: Vec<Driven>,
    }
    let text = fs::read_to_string(run.root.join("eval_best_model.yaml")).ok()?;
    let taken: Taken = serde_yaml_ng::from_str(&text).ok()?;
    let whole = taken.laps == LAPS && taken.tracks.iter().map(|on| &on.track).eq(&tracks());
    let completed = taken.success_rate * EVAL_TRACKS as f64;
    (whole && (0.0..=1.0).contains(&taken.success_rate)).then_some(completed.round() as usize)
}
