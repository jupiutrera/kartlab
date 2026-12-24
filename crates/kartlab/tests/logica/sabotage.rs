//! Spoiling the senses of the AI, and what it looks at.

use kart_core::env::EnvConfig;
use kart_core::rng::Rng;
use kart_train::network::Activations;
use kart_train::policy::Policy;
use kartlab::play::drivers::{PolicyDriver, Version};
use kartlab::play::sabotage::{Sabotage, Trick, looks_at};

use super::{golden, harbor};

const RAYS: usize = 11;

fn seen() -> Vec<f32> {
    (0..18).map(|k| 0.3 + 0.02 * k as f32).collect()
}

fn spoiled(tricks: &[Trick]) -> Vec<f32> {
    let mut sabotage = Sabotage::default();
    tricks.iter().for_each(|&trick| sabotage.toggle(trick));
    let mut observation = seen();
    sabotage.spoil(&mut observation, RAYS);
    observation
}

#[test]
fn each_side_goes_blind_on_its_own_side() {
    // The angles of the rays grow to the left: the first ones look to the right.
    let sensor = kart_core::sensors::RaySensor::new(&harbor(), RAYS, 3.0, 60.0);
    assert!(sensor.angles[0] < 0.0 && sensor.angles[RAYS - 1] > 0.0);
    let left = spoiled(&[Trick::BlindLeft]);
    assert_eq!(left[..6], seen()[..6]);
    assert_eq!(left[6..RAYS], [1.0; 5]);
    let right = spoiled(&[Trick::BlindRight]);
    assert_eq!(right[..5], [1.0; 5]);
    assert_eq!(right[5..], seen()[5..]);
    let both = spoiled(&[Trick::BlindLeft, Trick::BlindRight, Trick::Noise]);
    assert_eq!((&both[..5], &both[6..RAYS]), (&[1.0; 5][..], &[1.0; 5][..]));
}

#[test]
fn noise_touches_only_the_rays_and_is_the_same_every_time() {
    let noisy = spoiled(&[Trick::Noise]);
    assert_eq!(noisy, spoiled(&[Trick::Noise]));
    assert!((0..RAYS).all(|k| noisy[k] != seen()[k] && (0.0..=1.0).contains(&noisy[k])));
    assert_eq!(noisy[RAYS..], seen()[RAYS..]);
}

#[test]
fn slow_reflexes_see_what_happened_three_decisions_ago() {
    let mut sabotage = Sabotage::default();
    sabotage.toggle(Trick::SlowReflexes);
    let got: Vec<f32> = (0..6)
        .map(|now| {
            let mut observation = vec![now as f32; 18];
            sabotage.spoil(&mut observation, RAYS);
            observation[17]
        })
        .collect();
    assert_eq!(got, [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
}

fn drive(sabotage: impl Fn(&mut Sabotage), tracking: bool) -> Vec<(f64, f64)> {
    let version = Version::load(&golden("policy.json")).unwrap();
    let mut driver = PolicyDriver::new(version, harbor(), &EnvConfig::default()).unwrap();
    driver.set_tracking(tracking);
    sabotage(&mut driver.sabotage);
    let mut path = Vec::new();
    for _ in 0..1200 {
        driver.step();
        path.push((driver.racer().kart.x, driver.racer().kart.y));
    }
    assert_eq!(driver.looks_at.is_some(), tracking);
    path
}

#[test]
fn without_tricks_nothing_changes_and_with_them_it_drives_otherwise() {
    let normal = drive(|_| {}, false);
    assert_eq!(
        normal,
        drive(|_| {}, true),
        "looking at the brain changes nothing"
    );
    let undone = |sabotage: &mut Sabotage| {
        sabotage.toggle(Trick::Noise);
        sabotage.toggle(Trick::BlindLeft);
        sabotage.clear();
        assert_eq!(sabotage.active().count(), 0);
    };
    assert_eq!(normal, drive(undone, false));
    for trick in Trick::ALL {
        assert_ne!(
            normal,
            drive(|sabotage| sabotage.toggle(trick), false),
            "{trick:?}"
        );
    }
}

#[test]
fn it_looks_at_the_ray_that_moves_the_wheel() {
    for ray in [0, 4, 10] {
        // A policy whose wheel depends on one ray: `[weights: 2 x 18, biases: 2]`.
        let mut policy = Policy::new(18, 2, &[], 0.0, &mut Rng::new(0));
        policy.actor.params.fill(0.0);
        let layer = policy.actor.layers().next().unwrap();
        assert_eq!((layer.1.len(), layer.2.len()), (36, 2));
        // Find the weight that joins this input with the wheel, whatever the order.
        let mut acts = Activations::default();
        let mut one = vec![0.0; 18];
        one[ray] = 1.0;
        let found = (0..36).find(|&k| {
            policy.actor.params[k] = 1.0;
            let moves = policy.act(&one, &mut acts)[0] != 0.0;
            if !moves {
                policy.actor.params[k] = 0.0;
            }
            moves
        });
        assert!(found.is_some());
        assert_eq!(looks_at(&policy, &seen(), RAYS, &mut acts), ray);
    }
}
