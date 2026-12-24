//! Two hundred karts at once.

use std::collections::HashSet;

use kart_core::env::EnvConfig;
use kartlab::play::drivers::Version;
use kartlab::play::swarm::{Fate, GROUPS, PER_GROUP, SECONDS, Swarm, pick_versions};

use super::{careful_policy, fixed, fixed_policy, harbor};

fn swarm() -> Swarm {
    let mut quiet = careful_policy(2.0);
    quiet.policy.log_std = vec![-3.0; 2];
    let mut noisy = careful_policy(2.0);
    noisy.policy.log_std = vec![0.0; 2];
    let mut wild = fixed_policy(0.0, 1.0);
    wild.policy.log_std = vec![0.0; 2];
    let versions = vec![
        Version::new(wild),
        fixed(0.2, 1.0),
        Version::new(noisy),
        Version::new(quiet),
    ];
    Swarm::new(versions, &harbor(), &EnvConfig::default()).unwrap()
}

#[test]
fn it_shows_the_first_the_last_and_two_in_between() {
    let steps = [0, 10_000, 30_000, 100_000, 300_000, 1_000_000, 1_500_000];
    assert_eq!(pick_versions(&steps), [0, 30_000, 300_000, 1_500_000]);
    assert_eq!(pick_versions(&[0, 100]), [0, 100]);
    assert_eq!(pick_versions(&[5]), [5]);
    assert!(pick_versions(&[]).is_empty());
}

#[test]
fn those_who_can_drive_are_left_and_it_is_the_same_every_time() {
    let mut swarm = swarm();
    assert_eq!(swarm.karts.len(), GROUPS * PER_GROUP);
    assert_eq!(swarm.left(), 200);
    let mut places = HashSet::new();
    for step in 0..60 * 30 {
        swarm.step();
        if step == 5 * 60 {
            // Not a blob: at five seconds they are spread over the road.
            let here = swarm.karts.iter().map(|kart| kart.position());
            places.extend(here.map(|(x, y)| ((x / 2.0) as i64, (y / 2.0) as i64)));
        }
    }
    assert!(places.len() >= 40, "{} places", places.len());
    let left: Vec<usize> = (0..GROUPS).map(|group| swarm.left_of(group)).collect();
    assert_eq!(left.iter().sum::<usize>(), swarm.left());
    assert_eq!(left[1], 0, "turning always leaves the road");
    assert!(left[3] > 40 && left[0] < left[3], "{left:?}");

    let mut again = self::swarm();
    (0..60 * 30).for_each(|_| again.step());
    let end = |swarm: &Swarm| -> Vec<(f64, f64)> {
        swarm.karts.iter().map(|kart| kart.position()).collect()
    };
    assert_eq!(end(&swarm), end(&again));
}

#[test]
fn who_leaves_the_road_stays_where_it_left_it() {
    let mut swarm = swarm();
    while swarm.karts[1].fate != Fate::Out {
        swarm.step();
    }
    let place = swarm.karts[1].position();
    (0..120).for_each(|_| swarm.step());
    assert_eq!(swarm.karts[1].position(), place);
    assert!(!swarm.is_over() && swarm.time() < SECONDS);
}
