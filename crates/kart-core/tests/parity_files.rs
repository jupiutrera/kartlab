//! Track files against the Python version: the same designs are valid, for the same reasons.
//!
//! `scripts/golden_core.py` recorded the designs (good and broken) and the verdicts.

use std::path::Path;

use kart_core::track::Track;
use kart_core::trackcheck::analyze;
use kart_core::trackedit;
use kart_core::trackfile::{TrackSpec, build_track, load_track_file};
use serde_json::Value;

fn golden(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn near(got: f64, want: f64, tolerance: f64) -> bool {
    got == want || (got - want).abs() <= tolerance
}

fn check_samples(track: &Track, case: &Value, what: &str) {
    assert_eq!(
        track.len(),
        case["count"].as_u64().unwrap() as usize,
        "{what}"
    );
    for (k, p) in case["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(numbers)
        .enumerate()
    {
        let q = track.points[60 * k];
        assert!(
            (q[0] - p[0]).hypot(q[1] - p[1]) < 1e-8,
            "{what}: sample {k}"
        );
    }
    assert_eq!(track.levels.is_some(), case["levels"].is_array(), "{what}");
    if let Some(levels) = &track.levels {
        for (k, want) in numbers(&case["levels"]).into_iter().enumerate() {
            assert!(
                near(levels.height[20 * k], want, 1e-7),
                "{what}: height {k}"
            );
        }
    }
}

#[test]
fn every_design_gets_the_same_verdict_messages_and_places() {
    let cases = golden("designs");
    for (n, case) in cases.iter().enumerate() {
        let text = case["json"].as_str().unwrap();
        let spec = TrackSpec::from_json(text).unwrap();
        assert_eq!(
            spec.to_json(),
            text,
            "case {n}: the file is written differently"
        );
        let found = analyze(&spec, true);
        let messages: Vec<&str> = found.problems.iter().map(|p| p.message.as_str()).collect();
        let expected = case["issues"].as_array().unwrap();
        let wanted: Vec<&str> = expected
            .iter()
            .map(|issue| issue[1].as_str().unwrap())
            .collect();
        assert_eq!(messages, wanted, "case {n}: {text}");
        for (problem, issue) in found.problems.iter().zip(expected) {
            assert_eq!(problem.code, issue[0].as_str().unwrap(), "case {n}");
            let corners: Vec<f64> = problem.corners.iter().map(|&i| i as f64).collect();
            assert_eq!(corners, numbers(&issue[2]), "case {n}: {}", problem.message);
            let edges: Vec<Vec<f64>> = problem
                .edges
                .iter()
                .map(|&(a, b)| vec![a as f64, b as f64])
                .collect();
            let wanted: Vec<Vec<f64>> = issue[3].as_array().unwrap().iter().map(numbers).collect();
            assert_eq!(edges, wanted, "case {n}");
            let places = issue[4].as_array().unwrap();
            assert_eq!(problem.points.len(), places.len(), "case {n}");
            for (point, place) in problem.points.iter().zip(places) {
                let place = numbers(place);
                let off = (point[0] - place[0]).hypot(point[1] - place[1]);
                assert!(off < 1e-6, "case {n}: {} is {off} m away", problem.message);
            }
            assert_eq!(
                problem.crossing.map(|k| k as u64),
                issue[5].as_u64(),
                "case {n}"
            );
        }
        let quick: Vec<String> = analyze(&spec, false)
            .problems
            .into_iter()
            .map(|p| p.message)
            .collect();
        let wanted: Vec<&str> = case["quick"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_str().unwrap())
            .collect();
        assert_eq!(quick, wanted, "case {n}, quick");
        let figures =
            [found.length, found.min_radius, found.gap].map(|v| v.filter(|v| v.is_finite()));
        for (k, (got, want)) in figures
            .iter()
            .zip(case["figures"].as_array().unwrap())
            .enumerate()
        {
            match (got, want.as_f64()) {
                (Some(got), Some(want)) => assert!(
                    near(*got, want, 1e-6),
                    "case {n}, figure {k}: {got} instead of {want}"
                ),
                (got, want) => assert_eq!(*got, want, "case {n}, figure {k}"),
            }
        }
        assert_eq!(
            found.crossings as u64,
            case["crossings"].as_u64().unwrap(),
            "case {n}"
        );
        match build_track(&spec) {
            Ok(track) => check_samples(&track, case, &format!("case {n}")),
            Err(error) => assert_eq!(error.problems, messages, "case {n}"),
        }
    }
    assert!(cases.iter().filter(|case| case["count"].is_u64()).count() > 40);
}

#[test]
fn crossing_edits_give_the_same_designs() {
    for (n, case) in golden("edits").iter().enumerate() {
        let read = |value: &Value| TrackSpec::from_json(value.as_str().unwrap()).unwrap();
        let (spec, argument) = (read(&case[1]), &case[2]);
        let index = || argument.as_u64().unwrap() as usize;
        let name = case[0].as_str().unwrap();
        let result = match name {
            "declare" => {
                let near = argument.is_array().then(|| numbers(argument));
                trackedit::declare_crossing(&spec, near.map(|p| [p[0], p[1]]))
            }
            "remove" => Some(trackedit::remove_crossing(&spec, index())),
            "toggle" => trackedit::toggle_bridge(&spec, index()),
            "flip" => trackedit::flip_over(&spec, index()),
            _ => {
                let before = argument.is_string().then(|| read(argument));
                Some(trackedit::follow_crossings(&spec, before.as_ref()))
            }
        };
        let result = result.map(|spec| spec.to_json());
        assert_eq!(
            result.as_deref(),
            case[3].as_str(),
            "case {n}: {name} on {}",
            case[1]
        );
    }
}

#[test]
fn structural_errors_give_the_same_messages() {
    for case in golden("texts") {
        let text = case[0].as_str().unwrap();
        match TrackSpec::from_json(text) {
            Ok(_) => assert!(case[1].is_null(), "accepted {text}"),
            Err(error) => {
                let wanted: Vec<&str> = case[1]
                    .as_array()
                    .unwrap_or_else(|| panic!("rejected {text}: {error}"))
                    .iter()
                    .map(|m| m.as_str().unwrap())
                    .collect();
                assert_eq!(error.problems, wanted, "{text}");
            }
        }
    }
}

#[test]
fn unreadable_files_are_a_clear_error() {
    let folder = std::env::temp_dir().join(format!("kart-core-files-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let message = |name: &str, bytes: Option<&[u8]>| {
        let path = folder.join(name);
        if let Some(bytes) = bytes {
            std::fs::write(&path, bytes).unwrap();
        }
        load_track_file(&path).unwrap_err().to_string()
    };
    assert!(message("missing.json", None).ends_with("no existe el fichero"));
    assert!(message("cut.json", Some(b"{\"format\": 1,")).contains("JSON no válido o incompleto"));
    assert!(message("nan.json", Some(b"{\"width\": NaN}")).contains("JSON no válido"));
    assert!(message("latin.json", Some(b"{\"name\": \"\xf1\"}")).ends_with("no está en UTF-8"));
    assert!(message("big.json", Some(&vec![b' '; 1_000_001])).contains("demasiado grande"));
    let deep = "[".repeat(200_000);
    assert!(message("deep.json", Some(deep.as_bytes())).contains("JSON no válido"));

    // A byte order mark (some Windows editors write it) is fine, and saving replaces the file.
    let spec = TrackSpec::from_showcase("canyon").unwrap();
    let path = folder.join("bom.json");
    std::fs::write(&path, format!("\u{feff}{}", spec.to_json())).unwrap();
    assert_eq!(TrackSpec::load(&path).unwrap(), spec);
    spec.save(&path).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), spec.to_json());
    assert_eq!(load_track_file(&path).unwrap().name, "Cañón");
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn the_tracks_of_the_repository_load() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
    let bridge = load_track_file(&folder.join("ocho_puente.json")).unwrap();
    assert!(bridge.levels.is_some());
    assert_eq!(bridge.flat_crossings(), 0);
    assert_eq!(
        load_track_file(&folder.join("ocho.json"))
            .unwrap()
            .flat_crossings(),
        1
    );
    assert!(
        load_track_file(&folder.join("ejemplo.json"))
            .unwrap()
            .crossings
            .is_empty()
    );
}
