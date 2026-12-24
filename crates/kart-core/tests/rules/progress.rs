//! Progress is the net distance along the track: what a lap counts.

use kart_core::progress::Progress;

const LENGTH: f64 = 100.0;

/// Move along arc positions from `start` to `end` (unwrapped) and add up what was gained.
fn drive(progress: &mut Progress, start: f64, end: f64) -> f64 {
    let step = 0.5_f64.copysign(end - start);
    (1..=((end - start) / step).round() as usize)
        .map(|k| progress.update((start + k as f64 * step).rem_euclid(LENGTH)))
        .sum()
}

#[test]
fn a_whole_lap_counts_once_from_wherever_it_starts() {
    let mut progress = Progress::new(LENGTH, 0.0);
    assert!((drive(&mut progress, 0.0, 100.5) - 100.5).abs() < 1e-9);
    assert_eq!(progress.laps, 1);
    let mut progress = Progress::new(LENGTH, 63.0);
    drive(&mut progress, 63.0, 262.0);
    assert_eq!(progress.laps, 1);
    drive(&mut progress, 262.0, 264.0);
    assert_eq!(progress.laps, 2);
}

#[test]
fn going_backwards_subtracts_and_must_be_made_up() {
    let mut progress = Progress::new(LENGTH, 50.0);
    assert!((drive(&mut progress, 50.0, 20.0) + 30.0).abs() < 1e-9);
    let mut progress = Progress::new(LENGTH, 0.0);
    drive(&mut progress, 0.0, -20.0);
    drive(&mut progress, -20.0, 99.0);
    assert_eq!(progress.laps, 0);
    drive(&mut progress, 99.0, 100.5);
    assert_eq!(progress.laps, 1);
    // Back over the line and forward again is not another lap.
    drive(&mut progress, 100.5, 98.0);
    drive(&mut progress, 98.0, 102.0);
    assert_eq!(progress.laps, 1);
}

#[test]
fn a_jump_counts_nothing() {
    let mut progress = Progress::new(LENGTH, 10.0);
    progress.rebase(60.0);
    assert_eq!(progress.distance, 0.0);
    assert!((progress.update(61.0) - 1.0).abs() < 1e-9);
}
