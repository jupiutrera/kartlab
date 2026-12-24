//! What the game asks of a run folder beyond what the trainer does.

use std::fs;

use kart_core::env::EnvConfig;
use kart_train::config::TrainConfig;
use kart_train::run::RunPaths;

/// Steps of every saved checkpoint, oldest first. Only the JSON models count: the ones of the
/// first version of the program have to be converted.
pub fn checkpoints(run: &RunPaths) -> Vec<u64> {
    let mut steps: Vec<u64> = fs::read_dir(run.checkpoints())
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let name = entry.ok()?.file_name();
            let digits = name
                .to_str()?
                .strip_prefix("model_")?
                .strip_suffix(".json")?;
            digits.parse().ok()
        })
        .collect();
    steps.sort_unstable();
    steps
}

/// The environment the run trained in, which is the one its models drive in.
pub fn env_config(run: &RunPaths) -> Result<EnvConfig, String> {
    Ok(TrainConfig::load(&run.config())?.env_config()?.0)
}
