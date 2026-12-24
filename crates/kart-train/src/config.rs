//! Training configuration, loaded from YAML (see `configs/`). Each run keeps a copy of its own.

use std::fs;
use std::path::Path;

use kart_core::env::EnvConfig;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_yaml_ng::{Mapping, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LrSchedule {
    Constant,
    /// Decays to 0 at the end.
    Linear,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PpoParams {
    pub learning_rate: f64,
    pub lr_schedule: LrSchedule,
    /// Steps of each environment between updates.
    pub n_steps: usize,
    pub batch_size: usize,
    pub n_epochs: usize,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub ent_coef: f64,
    pub vf_coef: f64,
    pub max_grad_norm: f64,
    /// Neurons of each hidden layer, in both networks.
    pub net_arch: Vec<usize>,
    pub log_std_init: f32,
    /// The noise of the wheel and the pedal is kept below a line that goes from `log_std_init`
    /// to this at the end: a kart that trembles cannot drive on the limit.
    pub log_std_end: Option<f32>,
    /// The noise of the drift button, which stays the same from the beginning to the end.
    /// Until this step neither the learning rate nor the noise start to fall: a short training
    /// needs the time to find out that a drift is worth it.
    #[serde(skip_serializing_if = "is_zero")]
    pub settle_from: u64,
    pub button_log_std: f32,
}

#[expect(clippy::trivially_copy_pass_by_ref)] // what serde asks for
fn is_zero(steps: &u64) -> bool {
    *steps == 0
}

impl Default for PpoParams {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            lr_schedule: LrSchedule::Constant,
            n_steps: 512,
            batch_size: 256,
            n_epochs: 10,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_range: 0.2,
            ent_coef: 0.0,
            vf_coef: 0.5,
            max_grad_norm: 0.5,
            net_arch: vec![64, 64],
            log_std_init: -0.5,
            log_std_end: None,
            settle_from: 0,
            button_log_std: -0.7,
        }
    }
}

/// From `from_steps` on, new random tracks use these ranges (`None` keeps the current).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurriculumStage {
    pub from_steps: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_length: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_width: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_curviness: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub practice: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_track_penalty: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainConfig {
    pub name: String,
    pub seed: u64,
    pub total_steps: u64,
    pub n_envs: usize,
    /// The runs trained with the Python version have it, and `torch_threads`: they mean nothing.
    #[serde(skip_serializing)]
    pub vec_env: IgnoredAny,
    #[serde(skip_serializing)]
    pub torch_threads: IgnoredAny,
    pub low_priority: bool,
    /// Only `false` here: the observations are already between -1 and 1.
    pub normalize_obs: bool,
    pub normalize_reward: bool,
    /// Changes to `EnvConfig`, and `track` to train on a fixed one.
    pub env: Mapping,
    pub ppo: PpoParams,
    pub checkpoint_every: u64,
    /// Extra checkpoints, closer together at the beginning, for the videos.
    pub checkpoint_at: Vec<u64>,
    pub eval_every: u64,
    pub eval_tracks: Vec<String>,
    pub eval_laps: u32,
    pub curriculum: Vec<CurriculumStage>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            seed: 0,
            total_steps: 1_000_000,
            n_envs: 8,
            vec_env: IgnoredAny,
            torch_threads: IgnoredAny,
            low_priority: true,
            normalize_obs: false,
            normalize_reward: true,
            env: Mapping::new(),
            ppo: PpoParams::default(),
            checkpoint_every: 20_000,
            checkpoint_at: vec![
                0, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000,
            ],
            eval_every: 100_000,
            eval_tracks: (1..=10).map(|i| format!("eval:{i}")).collect(),
            eval_laps: 3,
            curriculum: Vec::new(),
        }
    }
}

impl TrainConfig {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|error| format!("no se puede leer {}: {error}", path.display()))?;
        Self::parse(&text).map_err(|error| format!("{}: {error}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let config: Self = serde_yaml_ng::from_str(text).map_err(|error| error.to_string())?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("falta name, el nombre del run".into());
        }
        if self.normalize_obs {
            return Err("normalize_obs no se admite: las observaciones ya van de -1 a 1".into());
        }
        let ppo = &self.ppo;
        for (name, value) in [
            ("n_envs", self.n_envs),
            ("checkpoint_every", self.checkpoint_every as usize),
            ("eval_every", self.eval_every as usize),
            ("eval_laps", self.eval_laps as usize),
            ("ppo.n_steps", ppo.n_steps),
            ("ppo.batch_size", ppo.batch_size),
            ("ppo.n_epochs", ppo.n_epochs),
            (
                "ppo.net_arch",
                ppo.net_arch.iter().copied().min().unwrap_or(1),
            ),
        ] {
            if value < 1 {
                return Err(format!("{name} tiene que ser al menos 1"));
            }
        }
        let (_, track) = self.env_config()?;
        if track.is_some_and(|track| track.starts_with("eval:")) {
            return Err("los circuitos de evaluación no se usan para entrenar".into());
        }
        Ok(())
    }

    /// The environment, and the track it trains on if it is always the same.
    pub fn env_config(&self) -> Result<(EnvConfig, Option<String>), String> {
        let mut options = self.env.clone();
        let track = match options.remove("track") {
            None | Some(Value::Null) => None,
            Some(Value::String(name)) => Some(name),
            Some(Value::Number(seed)) => Some(seed.to_string()),
            Some(_) => return Err("env.track tiene que ser un nombre o una semilla".into()),
        };
        let config: EnvConfig = serde_yaml_ng::from_value(Value::Mapping(options))
            .map_err(|error| format!("env: {error}"))?;
        config.validate().map_err(|error| format!("env: {error}"))?;
        Ok((config, track))
    }
}
