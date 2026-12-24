//! What the agent is: a network that drives (the actor), another that estimates how much
//! reward is left (the critic), and the noise it explores with. Also the file it is saved in.
//!
//! The file is JSON. The Python version (the tag `python-final`) reads it too, and converts to it
//! the models trained with Stable-Baselines3.

use std::fs;
use std::path::Path;

use kart_core::env::EnvConfig;
use kart_core::io::write_atomic;
use kart_core::rng::Rng;
use serde::{Deserialize, Serialize};

use crate::network::{Activations, Mlp};
use crate::rollout::RunningStats;

const FORMAT: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub actor: Mlp,
    pub critic: Mlp,
    /// Logarithm of the standard deviation of each action while exploring.
    pub log_std: Vec<f32>,
}

impl Policy {
    /// An untrained policy: it barely moves the wheel, and explores with `log_std`.
    pub fn new(
        observations: usize,
        actions: usize,
        hidden: &[usize],
        log_std: f32,
        rng: &mut Rng,
    ) -> Self {
        let sizes = |outputs: usize| [&[observations], hidden, &[outputs]].concat();
        let mut actor = Mlp::new(&sizes(actions));
        let mut critic = Mlp::new(&sizes(1));
        actor.initialise(rng, 2f64.sqrt(), 0.01);
        critic.initialise(rng, 2f64.sqrt(), 1.0);
        Self {
            actor,
            critic,
            log_std: vec![log_std; actions],
        }
    }

    pub fn observations(&self) -> usize {
        self.actor.inputs()
    }

    /// How many numbers its actions have.
    pub fn actions(&self) -> usize {
        self.actor.outputs()
    }

    /// Whether it can drive in this environment, and if not, why.
    pub fn check(&self, config: &EnvConfig) -> Result<(), String> {
        let (seen, given) = (self.observations(), config.observation_len());
        if seen != given {
            return Err(format!(
                "el modelo espera {seen} observaciones y el entorno da {given}"
            ));
        }
        let (has, needed) = (self.actions(), config.action_len());
        if has != needed {
            return Err(format!(
                "el modelo da {has} mandos y el entorno pide {needed}"
            ));
        }
        Ok(())
    }

    /// What the actor does on average for each row of `observations`.
    ///
    /// The drift button is kept between -1 and 1: if the network could be sure of never
    /// pressing it, it would stop trying before learning what a drift is good for.
    pub fn means<'a>(&self, observations: &[f32], acts: &'a mut Activations) -> &'a [f32] {
        self.actor.forward(observations, acts);
        let means = acts.output_mut();
        if let Some(button) = self.button() {
            let actions = self.actions();
            for row in means.chunks_exact_mut(actions) {
                row[button] = row[button].tanh();
            }
        }
        means
    }

    /// Which number of the action is the drift button.
    pub fn button(&self) -> Option<usize> {
        (self.actions() > 2).then_some(2)
    }

    /// The best action for one observation, without exploring.
    pub fn act<'a>(&self, observation: &[f32], acts: &'a mut Activations) -> &'a [f32] {
        self.means(observation, acts)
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
    log_std: Vec<f32>,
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
            log_std: self.policy.log_std.clone(),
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
        let fits = matches!(actor.outputs(), 2 | 3)
            && file.log_std.len() == actor.outputs()
            && critic.outputs() == 1
            && actor.inputs() == critic.inputs();
        if !fits {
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
