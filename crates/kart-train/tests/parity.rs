//! The learner against Stable-Baselines3: the same experience has to give the same numbers.
//! The data were recorded with the Python version.

use std::path::Path;

use kart_train::config::PpoParams;
use kart_train::network::Activations;
use kart_train::policy::SavedPolicy;
use kart_train::ppo::Learner;
use kart_train::rollout::{Experience, RewardScaler, Rollout};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};

#[derive(Deserialize)]
struct Golden {
    ppo: PpoParams,
    before: Box<RawValue>,
    after: Box<RawValue>,
    rewards: Vec<Vec<f64>>,
    dones: Vec<Vec<bool>>,
    cuts: Vec<Cut>,
    observations: Vec<Vec<f32>>,
    last_observations: Vec<Vec<f32>>,
    actions: Vec<[f32; 2]>,
    values: Vec<f32>,
    log_probs: Vec<f32>,
    advantages: Vec<f32>,
    returns: Vec<f32>,
    orders: Vec<Vec<usize>>,
    stats: Stats,
}

#[derive(Deserialize)]
struct Cut {
    step: usize,
    env: usize,
    observation: Vec<f32>,
}

#[derive(Deserialize)]
struct Stats {
    clip_fraction: f64,
    value_loss: f64,
    explained_variance: f64,
}

fn golden() -> Golden {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/ppo.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Read a recorded policy through a file, as the program does.
fn policy(recorded: &RawValue, name: &str) -> SavedPolicy {
    let path = std::env::temp_dir().join(format!("kartlab-{}-{name}.json", std::process::id()));
    std::fs::write(&path, recorded.get()).unwrap();
    let saved = SavedPolicy::load(&path).unwrap();
    // Saving it again gives the same numbers, to the last digit.
    saved.save(&path).unwrap();
    let again: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let recorded: Value = serde_json::from_str(recorded.get()).unwrap();
    assert_eq!(again, recorded);
    std::fs::remove_file(&path).unwrap();
    saved
}

fn assert_close(name: &str, ours: &[f32], theirs: &[f32], tolerance: f32) {
    assert_eq!(ours.len(), theirs.len(), "{name}");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(
            (a - b).abs() <= tolerance,
            "{name}[{i}]: {a} instead of {b}"
        );
    }
}

/// The recorded batch as our environments would have left it, with our critic's values.
fn experience(golden: &Golden, start: &SavedPolicy) -> Vec<Experience> {
    let steps = golden.rewards.len();
    let critic = |rows: &[f32]| {
        let mut acts = Activations::default();
        start.policy.critic.forward(rows, &mut acts).to_vec()
    };
    (0..golden.last_observations.len())
        .map(|env| {
            let part = env * steps..(env + 1) * steps;
            let mut observations = golden.observations[part.clone()].concat();
            observations.extend(&golden.last_observations[env]);
            let mut cut_values = vec![0.0; steps];
            for cut in golden.cuts.iter().filter(|cut| cut.env == env) {
                cut_values[cut.step] = critic(&cut.observation)[0];
            }
            Experience {
                values: critic(&observations),
                observations,
                actions: golden.actions[part.clone()].concat(),
                log_probs: golden.log_probs[part].to_vec(),
                rewards: golden.rewards.iter().map(|row| row[env]).collect(),
                dones: golden.dones.iter().map(|row| row[env]).collect(),
                cut_values,
            }
        })
        .collect()
}

#[test]
fn a_batch_and_its_update_match_stable_baselines() {
    let golden = golden();
    let start = policy(&golden.before, "before");
    let end = policy(&golden.after, "after");
    let parts = experience(&golden, &start);
    let mut scaler = RewardScaler::new(parts.len(), golden.ppo.gamma);
    let rollout = Rollout::assemble(
        &parts.iter().collect::<Vec<_>>(),
        Some(&mut scaler),
        golden.ppo.gamma,
        golden.ppo.gae_lambda,
    );
    assert_close("values", &rollout.values, &golden.values, 2e-6);
    assert_close("advantages", &rollout.advantages, &golden.advantages, 1e-5);
    assert_close("returns", &rollout.returns, &golden.returns, 1e-5);
    let expected = end.reward_scale.unwrap();
    assert!((scaler.stats.var - expected.var).abs() < 1e-9 * expected.var);
    assert!((scaler.stats.mean - expected.mean).abs() < 1e-9);

    let mut trained = start.policy.clone();
    let mut orders = golden.orders.iter();
    let stats = Learner::new(&trained, golden.ppo.clone()).update_in_order(
        &mut trained,
        &rollout,
        golden.ppo.learning_rate,
        |order| order.copy_from_slice(orders.next().unwrap()),
    );
    assert!(orders.next().is_none());
    let moved = |a: &[f32], b: &[f32]| {
        let steps = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        steps.fold(0.0, f32::max)
    };
    assert!(moved(&start.policy.actor.params, &end.policy.actor.params) > 0.01);
    assert_close("log_std", &trained.log_std, &end.policy.log_std, 2e-6);
    assert_close(
        "actor",
        &trained.actor.params,
        &end.policy.actor.params,
        2e-5,
    );
    assert_close(
        "critic",
        &trained.critic.params,
        &end.policy.critic.params,
        2e-5,
    );

    let theirs = &golden.stats;
    assert!((stats.clip_fraction - theirs.clip_fraction).abs() < 1e-6);
    assert!((stats.value_loss - theirs.value_loss).abs() < 1e-4 * theirs.value_loss);
    assert!((stats.explained_variance - theirs.explained_variance).abs() < 1e-4);
    assert!(stats.approx_kl > 0.0);
}

/// The log-probabilities recorded are those of the policy that drove, so before learning
/// anything the new policy and the old one are the same: no divergence and nothing clipped.
#[test]
fn log_probabilities_match_stable_baselines() {
    let golden = golden();
    let start = policy(&golden.before, "log-probs");
    let parts = experience(&golden, &start);
    let rollout = Rollout::assemble(&parts.iter().collect::<Vec<_>>(), None, 0.99, 0.95);
    let whole = PpoParams {
        batch_size: rollout.log_probs.len(),
        n_epochs: 1,
        ..golden.ppo
    };
    let mut policy = start.policy.clone();
    let stats = Learner::new(&policy, whole).update_in_order(&mut policy, &rollout, 0.0, |_| {});
    assert!(stats.approx_kl.abs() < 1e-7, "{}", stats.approx_kl);
    assert_eq!(stats.clip_fraction, 0.0);
    assert_eq!(policy, start.policy); // with a learning rate of 0 nothing moves
}
