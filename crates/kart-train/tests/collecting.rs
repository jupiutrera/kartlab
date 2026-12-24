//! Collecting experience: what is written down has to be what happened.

use std::sync::Arc;

use kart_core::env::{EnvConfig, KartEnv};
use kart_core::rng::Rng;
use kart_core::tracksets::resolve_track;
use kart_train::config::PpoParams;
use kart_train::policy::Policy;
use kart_train::ppo::Learner;
use kart_train::rollout::{Rollout, Worker, moments};

const STEPS: usize = 2000;

/// An untrained policy driving on one track. The starts are wild and the episodes last two
/// seconds at most, so some end off the track and the rest are cut.
fn collected() -> (Policy, EnvConfig, Worker) {
    let config = EnvConfig {
        max_seconds: 2.0,
        start_speed: 20.0,
        start_heading: 1.2,
        ..EnvConfig::default()
    };
    let policy = Policy::new(18, 2, &[16], -0.5, &mut Rng::new(5));
    let track = resolve_track("harbor").unwrap();
    let env = KartEnv::new(config.clone(), Some(track), 7).unwrap();
    let mut worker = Worker::new(env, Rng::from_seeds(&[7, 0, 1]));
    worker.collect(&policy, STEPS).unwrap();
    (policy, config, worker)
}

/// Replaying the actions in an environment with the same seed gives the same story.
#[test]
fn the_experience_is_what_the_environment_did() {
    let (policy, config, worker) = collected();
    let lived = &worker.experience;
    let track = resolve_track("harbor").unwrap();
    let mut env = KartEnv::new(config, Some(Arc::clone(&track)), 7).unwrap();
    let mut seen = vec![0.0; 18];
    let mut acts = Default::default();
    let (mut reward, mut length, mut episodes, mut cuts) = (0.0, 0, 0, 0);
    env.observe(&mut seen);
    for step in 0..STEPS {
        assert_eq!(lived.observations[step * 18..(step + 1) * 18], seen);
        let result = env.step(&lived.actions[step * 2..(step + 1) * 2]);
        env.observe(&mut seen);
        reward += result.reward;
        length += 1;
        assert_eq!(lived.rewards[step], result.reward);
        assert_eq!(lived.dones[step], result.terminated || result.truncated);
        let mut left = 0.0;
        if result.truncated {
            left = policy.critic.forward(&seen, &mut acts)[0];
            cuts += 1;
        }
        assert_eq!(lived.cut_values[step], left);
        if lived.dones[step] {
            let episode = worker.episodes[episodes];
            assert_eq!((episode.step, episode.length), (step, length));
            assert!((episode.reward - reward).abs() < 1e-9);
            (reward, length) = (0.0, 0);
            episodes += 1;
            env.reset(None).unwrap();
            env.observe(&mut seen);
        }
    }
    assert_eq!(lived.observations[STEPS * 18..], seen);
    assert_eq!(episodes, worker.episodes.len());
    assert!(cuts > 10 && episodes > cuts, "{cuts} cut of {episodes}");
}

/// The learner, asked about the same actions, agrees with the probabilities written down.
#[test]
fn the_probabilities_are_those_of_the_policy() {
    let (mut policy, _, worker) = collected();
    let rollout = Rollout::assemble(&[&worker.experience], None, 0.99, 0.95);
    let whole = PpoParams {
        batch_size: STEPS,
        n_epochs: 1,
        ..PpoParams::default()
    };
    let largest = worker
        .experience
        .actions
        .iter()
        .fold(0f32, |m, a| m.max(a.abs()));
    assert!(largest > 1.5); // kept as drawn, though the kart only takes them up to 1
    let stats = Learner::new(&policy, whole).update_in_order(&mut policy, &rollout, 0.0, |_| {});
    assert!(stats.approx_kl.abs() < 1e-7, "{}", stats.approx_kl);
    assert_eq!(stats.clip_fraction, 0.0);
}

#[test]
fn the_noise_is_normal() {
    let mut rng = Rng::new(9);
    let draws: Vec<f64> = (0..200_000).map(|_| rng.normal()).collect();
    let (mean, var) = moments(draws.iter().copied());
    let within = |limit: f64| draws.iter().filter(|x| x.abs() < limit).count() as f64 / 2e5;
    assert!(
        mean.abs() < 0.01 && (var - 1.0).abs() < 0.015,
        "{mean} {var}"
    );
    assert!((within(1.0) - 0.6827).abs() < 0.005 && (within(2.0) - 0.9545).abs() < 0.003);
}
