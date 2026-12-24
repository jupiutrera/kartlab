//! The turbo of the start.

use kart_core::drift::DriftState;
use kart_render::sparks::{RING_SECONDS, level_age, level_of, push_charge};
use kartlab::play::launch::Launch;

const COUNTDOWN: u32 = 180;

/// A whole countdown with the throttle down while `held` says so, by the steps left. Every level
/// that was announced, and the kart at the start.
fn countdown(held: impl Fn(u32) -> bool) -> (Vec<usize>, DriftState) {
    let (mut launch, mut drift) = (Launch::default(), DriftState::default());
    let levels = (1..=COUNTDOWN)
        .rev()
        .filter_map(|left| launch.wait(held(left), left))
        .collect();
    launch.go(&mut drift);
    launch.go(&mut drift);
    assert!(drift.push_id <= 1, "only once");
    (levels, drift)
}

#[test]
fn the_closer_to_the_start_the_bigger_the_turbo() {
    let level = |from: u32| {
        let (said, drift) = countdown(|left| left <= from);
        let won = if drift.pushing() {
            level_of(push_charge(&drift))
        } else {
            0
        };
        assert_eq!(said, if won > 0 { vec![won] } else { vec![] });
        won
    };
    let by_steps: Vec<usize> = [1, 12, 13, 27, 28, 48, 49, 180].map(level).to_vec();
    assert_eq!(by_steps, [3, 3, 2, 2, 1, 1, 0, 0]);
    assert_eq!(level(0), 0, "after the start there is nothing to win");
}

#[test]
fn letting_go_loses_it_and_pressing_again_counts_anew() {
    let (said, drift) = countdown(|left| (5..=10).contains(&left));
    assert!(said == [3] && !drift.pushing(), "it was up at the start");
    let (said, drift) = countdown(|left| left > 60 || left <= 20);
    assert!(said == [2] && drift.pushing(), "the first one was too soon");
}

/// The colour says at once what has been won, with the ring of a new level, and does not change
/// while the pedal is down.
#[test]
fn the_wheels_show_the_turbo_from_the_moment_the_pedal_goes_down() {
    for (from, wanted) in [(120, 0), (48, 1), (27, 2), (12, 3)] {
        let mut launch = Launch::default();
        assert!(launch.sparks().is_none());
        for left in (1..=from).rev() {
            launch.wait(true, left);
            let sparks = launch.sparks().unwrap();
            assert!(sparks.active && level_of(sparks.charge()) == wanted);
            if left == from && wanted > 0 {
                assert!(level_age(&sparks).unwrap().1 < RING_SECONDS / 10.0);
            }
        }
        launch.wait(false, 1);
        assert!(launch.sparks().is_none());
    }
}
