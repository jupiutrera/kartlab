//! What the agent is: a network that drives (the actor), another that estimates how much
//! reward is left (the critic), and the noise it explores with. Also the file it is saved in.
//!
//! The file is JSON so that both versions of the program read it (`train/policyfile.py` in
//! the Python one, which also converts the models trained with Stable-Baselines3).

use std::fs;
use std::path::Path;

use kart_core::io::write_atomic;
use kart_core::rng::Rng;
use serde::{Deserialize, Serialize};

use crate::network::{Activations, Mlp};
use crate::rollout::RunningStats;

pub const ACTIONS: usize = 2; // steer and throttle
const FORMAT: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub actor: Mlp,
    pub critic: Mlp,
    /// Logarithm of the standard deviation of each action while exploring.
    pub log_std: [f32; ACTIONS],
}

impl Policy {
    /// An untrained policy: it barely moves the wheel, and explores with `log_std`.
    pub fn new(observations: usize, hidden: &[usize], log_std: f32, rng: &mut Rng) -> Self {
        let sizes = |outputs: usize| [&[observations], hidden, &[outputs]].concat();
        let mut actor = Mlp::new(&sizes(ACTIONS));
        let mut critic = Mlp::new(&sizes(1));
        actor.initialise(rng, 2f64.sqrt(), 0.01);
        critic.initialise(rng, 2f64.sqrt(), 1.0);
        Self {
            actor,
            critic,
            log_std: [log_std; ACTIONS],
        }
    }

    pub fn observations(&self) -> usize {
        self.actor.inputs()
    }

    /// The best action for one observation, without exploring.
    pub fn act(&self, observation: &[f32], acts: &mut Activations) -> [f32; ACTIONS] {
        let output = self.actor.forward(observation, acts);
        std::array::from_fn(|k| output[k])
    }
}

/// A policy as it is kept on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedPolicy {
    /// Training steps it had when it was saved.
    pub steps: u64,
    pub policy: Policy,
    /// The critic was trained on rewards divided by the deviation in these statistics.
    pub reward_scale: Option<RunningStats>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyFile {
    format: u32,
    steps: u64,
    log_std: [f32; ACTIONS],
    actor: Vec<LayerFile>,
    critic: Vec<LayerFile>,
    reward_scale: Option<RunningStats>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerFile {
    /// One row per output.
    weights: Vec<Vec<f32>>,
    biases: Vec<f32>,
}

impl SavedPolicy {
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let file = PolicyFile {
            format: FORMAT,
            steps: self.steps,
            log_std: self.policy.log_std,
            actor: layers_of(&self.policy.actor),
            critic: layers_of(&self.policy.critic),
            reward_scale: self.reward_scale,
        };
        let text = serde_json::to_vec(&file).map_err(|error| error.to_string())?;
        write_atomic(path, &text)
            .map_err(|error| format!("no se puede escribir {}: {error}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let wrong = |error: String| format!("{}: {error}", path.display());
        let text = fs::read(path)
            .map_err(|error| format!("no se puede leer {}: {error}", path.display()))?;
        let file: PolicyFile =
            serde_json::from_slice(&text).map_err(|error| wrong(error.to_string()))?;
        if file.format != FORMAT {
            return Err(wrong(format!("formato {} desconocido", file.format)));
        }
        let actor = network_of(&file.actor).map_err(wrong)?;
        let critic = network_of(&file.critic).map_err(wrong)?;
        if (actor.outputs(), critic.outputs()) != (ACTIONS, 1) || actor.inputs() != critic.inputs()
        {
            return Err(wrong("las redes no encajan entre sí".into()));
        }
        Ok(Self {
            steps: file.steps,
            policy: Policy {
                actor,
                critic,
                log_std: file.log_std,
            },
            reward_scale: file.reward_scale,
        })
    }
}

fn layers_of(network: &Mlp) -> Vec<LayerFile> {
    network
        .layers()
        .map(|(inputs, weights, biases)| LayerFile {
            weights: weights.chunks_exact(inputs).map(<[f32]>::to_vec).collect(),
            biases: biases.to_vec(),
        })
        .collect()
}

fn network_of(layers: &[LayerFile]) -> Result<Mlp, String> {
    let inputs = layers.first().and_then(|layer| layer.weights.first());
    let mut sizes = vec![inputs.map_or(0, Vec::len)];
    for layer in layers {
        let width = sizes[sizes.len() - 1];
        let fits = layer.weights.iter().all(|row| row.len() == width);
        if width == 0 || !fits || layer.weights.len() != layer.biases.len() {
            return Err("las capas de la red no encajan".into());
        }
        sizes.push(layer.biases.len());
    }
    if sizes.len() < 2 {
        return Err("la red no tiene capas".into());
    }
    let mut network = Mlp::new(&sizes);
    let numbers = layers
        .iter()
        .flat_map(|layer| layer.weights.iter().flatten().chain(&layer.biases));
    for (param, number) in network.params.iter_mut().zip(numbers) {
        if !number.is_finite() {
            return Err("la red tiene números no válidos".into());
        }
        *param = *number;
    }
    Ok(network)
}
