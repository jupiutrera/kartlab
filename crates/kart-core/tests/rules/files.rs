//! Refusals of track files that the recorded designs do not reach, and what export writes.

use std::path::Path;

use kart_core::geometry::{closed_length, find_crossings};
use kart_core::io::write_atomic;
use kart_core::levels::{deck_half_length, tunnel_half_length};
use kart_core::track::TrackParams;
use kart_core::trackcheck::analyze;
use kart_core::trackedit;
use kart_core::trackfile::{TrackSpec, build_track};
use kart_core::tracksets::train_track;

fn file(name: &str) -> TrackSpec {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
    TrackSpec::load(&folder.join(name)).unwrap()
}

fn codes(spec: &TrackSpec) -> Vec<&'static str> {
    analyze(spec, true)
        .problems
        .iter()
        .map(|p| p.code)
        .collect()
}

#[test]
fn a_circuit_that_crosses_itself_without_saying_so_is_refused() {
    let mut eight = file("ocho.json");
    (eight.crossings, eight.start) = (Vec::new(), None);
    let found = analyze(&eight, true);
    assert!(
        found.problems.iter().any(|p| p.is_cut()),
        "{:?}",
        codes(&eight)
    );
    assert!(build_track(&eight).is_err());
}

#[test]
fn a_bridge_needs_a_circuit_much_longer_than_itself() {
    let mut eight = file("ocho_puente.json");
    for corner in &mut eight.corners {
        let [x, y, r] = *corner;
        *corner = [x * 0.34, y * 0.34, (r * 0.34).max(14.5)];
    }
    eight.start = None;
    for point in &mut eight.crossings {
        *point = point.map(|v| v * 0.34);
    }
    eight.bridge.as_mut().unwrap().ramp = 50.0;
    assert!(
        codes(&eight).contains(&"bridge_too_short"),
        "{:?}",
        codes(&eight)
    );
}

/// A slightly skewed rectangle sampled every metre and rotated: the samples of one side are in
/// line up to rounding, which must not read as crossings.
#[test]
fn stretches_in_line_or_almost_parallel_are_not_crossings() {
    let corners = [
        [2.07, -0.79],
        [402.01, -0.77],
        [402.01, 199.27],
        [2.07, 199.27],
    ];
    let (sin, cos) = 0.0417_f64.sin_cos();
    let mut points = Vec::new();
    for (i, a) in corners.iter().enumerate() {
        let b: [f64; 2] = corners[(i + 1) % 4];
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        for k in 0..length as usize {
            let f = k as f64 / length;
            let (x, y) = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f);
            points.push([x * cos - y * sin, x * sin + y * cos]);
        }
    }
    assert!(closed_length(&points) > 1000.0);
    assert!(find_crossings(&points).is_empty());
    let tilted = [
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, -2.0],
        [0.0, -2.0],
        [0.25, -1e-13],
        [0.75, 1e-13],
        [0.5, 2.0],
    ];
    assert!(find_crossings(&tilted).is_empty());
    for angle in [0.0, 1e-12, 1e-6] {
        assert!(deck_half_length(12.0, angle).is_finite());
        assert!(tunnel_half_length(12.0, angle).is_finite());
    }
}

/// Eights with their corners moved about used to give crossings of angle zero and stop the
/// editor: they are judged, not a crash.
#[test]
fn any_moved_eight_is_judged_and_made_a_bridge_without_stopping() {
    let eight = file("ocho.json");
    let mut rng = kart_core::rng::Rng::new(7);
    let mut bridges = 0;
    for _ in 0..30 {
        let mut design = eight.clone();
        (design.crossings, design.start) = (Vec::new(), None);
        let jitter = [1.0, 2.0, 5.0, 10.0][rng.integers(4) as usize];
        for corner in &mut design.corners {
            corner[0] += rng.uniform(-jitter, jitter);
            corner[1] += rng.uniform(-jitter, jitter);
            corner[2] += rng.uniform(-5.0, 5.0);
        }
        let Some(mut declared) = trackedit::declare_crossing(&design, None) else {
            continue;
        };
        let made = trackedit::toggle_bridge(&declared, 0);
        if let Some(made) = made {
            declared = made;
        }
        let valid = analyze(&declared, true).is_valid();
        assert_eq!(build_track(&declared).is_ok(), valid);
        bridges += u32::from(valid && declared.bridge.is_some());
    }
    assert!(bridges >= 1);
}

#[test]
fn an_exported_seed_is_the_same_circuit_every_time_and_close_to_the_generated_one() {
    for seed in [0, 5, 11] {
        let spec = TrackSpec::from_seed(seed).unwrap();
        assert_eq!(spec, TrackSpec::from_seed(seed).unwrap());
        assert!(analyze(&spec, true).is_valid(), "seed {seed}");
        let built = build_track(&spec).unwrap();
        let generated = train_track(seed, &TrackParams::default()).unwrap();
        assert!((built.length / generated.length - 1.0).abs() < 0.05);
        assert_eq!(built.width, generated.width);
    }
}

#[test]
fn an_atomic_write_replaces_the_file_or_keeps_the_old_one() {
    let folder = std::env::temp_dir().join(format!("kart-atomic-{}", std::process::id()));
    let target = folder.join("sub").join("file.txt");
    write_atomic(&target, b"uno\n").expect("written, folders included");
    write_atomic(&target, "dos con tilde: ñ\n".as_bytes()).expect("replaced");
    assert_eq!(
        std::fs::read(&target).expect("read"),
        "dos con tilde: ñ\n".as_bytes()
    );

    // A target that cannot be replaced (a folder) makes the write fail and leaves nothing.
    let busy = folder.join("sub").join("busy");
    std::fs::create_dir_all(busy.join("inside")).expect("a folder in the way");
    assert!(write_atomic(&busy, b"nuevo").is_err());
    let mut left: Vec<_> = std::fs::read_dir(folder.join("sub"))
        .expect("listed")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    left.sort();
    assert_eq!(left, ["busy", "file.txt"]);
    std::fs::remove_dir_all(&folder).expect("cleaned up");
}
