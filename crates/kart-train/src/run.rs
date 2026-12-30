//! Run folders: `runs/<date>_<time>_<name>/` with everything about one training.
//!
//! ```text
//! config.yaml          training configuration
//! meta.yaml            commit, machine and start time
//! metrics.csv          one row per update (read by the live viewer and the videos)
//! eval.csv             one row per evaluation while it learns
//! first_lap.yaml       when the first lap was completed
//! best_model.json      best evaluated policy
//! eval_best_model.yaml its exam, if it learns to drive any track (`exam.rs`)
//! summary.yaml         written at the end: steps, duration, first lap, best evaluation
//! checkpoints/         model_<steps>.json, and latest.json with the newest one
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::Local;
use kart_core::io::write_atomic;
use serde::{Deserialize, Serialize};

use crate::config::TrainConfig;

#[derive(Clone, Debug, PartialEq)]
pub struct RunPaths {
    pub root: PathBuf,
}

/// `latest.json`: the newest checkpoint that is complete.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Latest {
    pub steps: u64,
    pub model: String,
    /// Seconds of training.
    pub time_s: f64,
}

#[derive(Serialize)]
struct Meta {
    commit: Option<String>,
    branch: Option<String>,
    dirty: bool,
    started_at: String,
    kartlab: &'static str,
    platform: String,
    threads: usize,
}

impl RunPaths {
    /// Create `<runs_dir>/<date>_<time>_<name>/` with its configuration and metadata.
    pub fn create(config: &TrainConfig, runs_dir: &Path, threads: usize) -> Result<Self, String> {
        let now = Local::now();
        let folder = format!("{}_{}", now.format("%Y-%m-%d_%H%M"), config.name);
        let mut root = runs_dir.join(&folder);
        let mut number = 2;
        while root.exists() {
            root = runs_dir.join(format!("{folder}-{number}"));
            number += 1;
        }
        let run = Self { root };
        fs::create_dir_all(run.checkpoints())
            .map_err(|error| format!("no se puede crear {}: {error}", run.root.display()))?;
        write_yaml(&run.config(), config)?;
        let meta = Meta {
            commit: git(&["rev-parse", "HEAD"]),
            branch: git(&["rev-parse", "--abbrev-ref", "HEAD"]),
            dirty: git(&["status", "--porcelain", "--untracked-files=no"]).is_some(),
            started_at: now.format("%Y-%m-%dT%H:%M:%S").to_string(),
            kartlab: env!("CARGO_PKG_VERSION"),
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            threads,
        };
        write_yaml(&run.root.join("meta.yaml"), &meta)?;
        Ok(run)
    }

    /// The run created last (the folder names start with the date and time).
    pub fn latest(runs_dir: &Path) -> Option<Self> {
        fs::read_dir(runs_dir)
            .ok()?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.join("config.yaml").exists())
            .max()
            .map(|root| Self { root })
    }

    pub fn config(&self) -> PathBuf {
        self.root.join("config.yaml")
    }

    pub fn metrics(&self) -> PathBuf {
        self.root.join("metrics.csv")
    }

    pub fn evals(&self) -> PathBuf {
        self.root.join("eval.csv")
    }

    pub fn first_lap(&self) -> PathBuf {
        self.root.join("first_lap.yaml")
    }

    pub fn summary(&self) -> PathBuf {
        self.root.join("summary.yaml")
    }

    pub fn best_model(&self) -> PathBuf {
        self.root.join("best_model.json")
    }

    pub fn checkpoints(&self) -> PathBuf {
        self.root.join("checkpoints")
    }

    pub fn checkpoint(&self, steps: u64) -> PathBuf {
        self.checkpoints().join(format!("model_{steps:09}.json"))
    }

    fn latest_file(&self) -> PathBuf {
        self.checkpoints().join("latest.json")
    }

    /// Tell whoever is watching that there is a new checkpoint.
    pub fn announce(&self, steps: u64, time_s: f64) -> Result<(), String> {
        let latest = Latest {
            steps,
            model: format!("model_{steps:09}.json"),
            time_s,
        };
        let text = serde_json::to_vec(&latest).map_err(|error| error.to_string())?;
        write_file(&self.latest_file(), &text)
    }

    /// The newest complete checkpoint, as `latest.json` says.
    pub fn read_latest(&self) -> Option<Latest> {
        serde_json::from_slice(&fs::read(self.latest_file()).ok()?).ok()
    }
}

/// What git answers in the current folder, if it answers something.
fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (output.status.success() && !text.is_empty()).then_some(text)
}

pub fn write_yaml(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let text = serde_yaml_ng::to_string(value).map_err(|error| error.to_string())?;
    write_file(path, text.as_bytes())
}

fn write_file(path: &Path, contents: &[u8]) -> Result<(), String> {
    write_atomic(path, contents)
        .map_err(|error| format!("no se puede escribir {}: {error}", path.display()))
}
