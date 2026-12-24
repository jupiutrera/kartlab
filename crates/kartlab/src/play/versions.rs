//! The versions (checkpoints) of a run.
//!
//! A model file loads in a few milliseconds, so versions are loaded when they are asked for
//! and kept.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use kart_train::run::RunPaths;

use super::drivers::Version;
use super::runs::checkpoints;
use crate::paths::Paths;

/// The versions the progression shows, by training steps.
pub const PROGRESSION_TARGETS: [u64; 6] = [0, 10_000, 30_000, 100_000, 300_000, 1_000_000];
/// How often the checkpoint folder is listed again, as a run may be training (s).
const REFRESH_SECONDS: f64 = 5.0;

/// The checkpoints closest (on a log scale) to each target, plus the final one. Empty only if
/// there are none.
pub fn pick_checkpoints(available: &[u64], targets: &[u64]) -> Vec<u64> {
    let Some(&last) = available.last() else {
        return Vec::new();
    };
    let log = |steps: u64| (steps as f64).ln_1p();
    let mut picks: Vec<u64> = targets
        .iter()
        .filter(|&&target| target < last)
        .filter_map(|&target| {
            let far = |steps: &u64| (log(*steps) - log(target)).abs();
            available
                .iter()
                .copied()
                .min_by(|a, b| far(a).total_cmp(&far(b)))
        })
        .collect();
    picks.push(last);
    picks.sort_unstable();
    picks.dedup();
    picks
}

/// The run folders of `runs_dir`, newest first (their names start with the date).
fn folders(runs_dir: &Path) -> Vec<RunPaths> {
    let mut roots: Vec<_> = fs::read_dir(runs_dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    roots.sort_unstable_by(|a, b| b.cmp(a));
    roots.into_iter().map(|root| RunPaths { root }).collect()
}

fn showable(run: &RunPaths) -> bool {
    run.config().exists() && !checkpoints(run).is_empty()
}

/// The most recent run that has a configuration and at least one version to show.
pub fn latest_run_with_checkpoints(runs_dir: &Path) -> Option<RunPaths> {
    folders(runs_dir).into_iter().find(showable)
}

/// The AI that comes with the game, for whoever has not trained any.
pub fn built_in(paths: &Paths) -> Option<RunPaths> {
    let run = RunPaths {
        root: paths.built_in_ai(),
    };
    showable(&run).then_some(run)
}

/// `success_rate` of `eval_best_model.yaml` (written by `kartlab evaluate` on the reserved
/// tracks), or `None` if the run was not evaluated or the file cannot be read.
pub fn eval_success_rate(run: &RunPaths) -> Option<f64> {
    let text = fs::read_to_string(run.root.join("eval_best_model.yaml")).ok()?;
    let report: serde_yaml_ng::Value = serde_yaml_ng::from_str(&text).ok()?;
    report
        .get("success_rate")?
        .as_f64()
        .filter(|rate| rate.is_finite())
}

/// The run to race against by default: the highest success rate on the reserved tracks, the
/// most recent on a tie. Without any evaluated run, the latest one with versions.
pub fn best_generalist_run(runs_dir: &Path) -> Option<RunPaths> {
    let mut best: Option<(f64, RunPaths)> = None;
    for run in folders(runs_dir) {
        let Some(rate) = eval_success_rate(&run) else {
            continue;
        };
        let better = best.as_ref().is_none_or(|(top, _)| rate > *top);
        if better && run.best_model().exists() && showable(&run) {
            best = Some((rate, run));
        }
    }
    best.map(|(_, run)| run)
        .or_else(|| latest_run_with_checkpoints(runs_dir))
}

/// Which version of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pick {
    /// The best evaluated policy, or the latest version if there is none.
    Best,
    Steps(u64),
}

/// The best evaluated policy of a run.
pub fn load_best_version(run: &RunPaths) -> Result<Version, String> {
    let path = run.best_model();
    if !path.exists() {
        return Err(format!("{} no tiene best_model.json", run.root.display()));
    }
    Version::load(&path)
}

/// The versions of a run, with a cache.
pub struct VersionLibrary {
    pub run: RunPaths,
    steps: Vec<u64>,
    cache: HashMap<Pick, Result<Version, String>>,
    since_refresh: f64,
}

impl VersionLibrary {
    pub fn new(run: RunPaths) -> Self {
        Self {
            steps: checkpoints(&run),
            run,
            cache: HashMap::new(),
            since_refresh: 0.0,
        }
    }

    /// Steps of the versions there are, oldest first.
    pub fn steps(&self) -> &[u64] {
        &self.steps
    }

    /// The version that is the best model, if it is one of them.
    pub fn best_steps(&self) -> Option<u64> {
        let best = load_best_version(&self.run).ok()?.steps;
        self.steps.contains(&best).then_some(best)
    }

    /// List the folder again every few seconds; true if versions appeared.
    pub fn refresh(&mut self, dt: f64) -> bool {
        self.since_refresh += dt;
        if self.since_refresh < REFRESH_SECONDS {
            return false;
        }
        self.since_refresh = 0.0;
        let found = checkpoints(&self.run);
        // With the folder gone, what was there can still be shown.
        let changed = !found.is_empty() && found != self.steps;
        if changed {
            self.steps = found;
        }
        changed
    }

    /// The version `pick`, loaded the first time it is asked for. A failure is remembered,
    /// so a screen may ask on every frame, until `clear_failure`.
    pub fn load(&mut self, pick: Pick) -> Result<Version, String> {
        if let Some(known) = self.cache.get(&pick) {
            return known.clone();
        }
        let loaded = self.read(pick);
        self.cache.insert(pick, loaded.clone());
        loaded
    }

    /// Whether that version is already in memory.
    pub fn is_loaded(&self, steps: u64) -> bool {
        matches!(self.cache.get(&Pick::Steps(steps)), Some(Ok(_)))
    }

    pub fn clear_failure(&mut self, pick: Pick) {
        if self.cache.get(&pick).is_some_and(Result::is_err) {
            self.cache.remove(&pick);
        }
    }

    fn read(&self, pick: Pick) -> Result<Version, String> {
        let steps = match pick {
            Pick::Best if self.run.best_model().exists() => return load_best_version(&self.run),
            Pick::Best => *self.steps.last().ok_or_else(|| {
                format!("{} no tiene versiones guardadas", self.run.root.display())
            })?,
            Pick::Steps(steps) => steps,
        };
        if !self.steps.contains(&steps) {
            return Err(format!("no existe la versión de {steps} pasos"));
        }
        Version::load(&self.run.checkpoint(steps))
    }
}
