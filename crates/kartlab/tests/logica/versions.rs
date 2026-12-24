//! Which versions a run has and which run to use.

use std::fs;

use kart_core::tracksets::resolve_track;
use kart_train::run::RunPaths;
use kartlab::paths::Paths;
use kartlab::play::rival::best_laps;
use kartlab::play::runs::{checkpoints, env_config};
use kartlab::play::versions::{
    PROGRESSION_TARGETS, Pick, VersionLibrary, best_generalist_run, built_in, eval_success_rate,
    latest_run_with_checkpoints, pick_checkpoints,
};

use super::{Folder, fixed_policy};

/// A run folder with versions at these steps.
fn make_run(
    runs: &Folder,
    name: &str,
    steps: &[u64],
    success: Option<&str>,
    best: bool,
) -> RunPaths {
    let run = RunPaths {
        root: runs.0.join(name),
    };
    fs::create_dir_all(run.checkpoints()).unwrap();
    fs::write(run.config(), "name: x\n").unwrap();
    for &steps in steps {
        let mut saved = fixed_policy(0.0, 0.0);
        saved.steps = steps;
        saved.save(&run.checkpoint(steps)).unwrap();
    }
    if best {
        fixed_policy(0.0, 1.0).save(&run.best_model()).unwrap();
    }
    if let Some(rate) = success {
        let text = format!("model: best_model.json\nsuccess_rate: {rate}\n");
        fs::write(run.root.join("eval_best_model.yaml"), text).unwrap();
    }
    run
}

#[test]
fn checkpoints_are_the_json_models_in_order_of_steps() {
    let runs = Folder::new("list");
    let run = make_run(&runs, "a", &[1_000_000_000, 512, 0], None, false);
    fs::write(run.checkpoints().join("model_000000777.zip"), "old").unwrap();
    fs::write(run.checkpoints().join("latest.json"), "{}").unwrap();
    assert_eq!(checkpoints(&run), [0, 512, 1_000_000_000]);
}

#[test]
fn the_progression_takes_the_closest_version_to_each_target_and_the_last() {
    let available = [0, 9_000, 25_000, 40_000, 120_000, 280_000, 400_000];
    let picks = pick_checkpoints(&available, &PROGRESSION_TARGETS);
    assert_eq!(picks, [0, 9_000, 25_000, 120_000, 280_000, 400_000]);
    assert_eq!(pick_checkpoints(&[5], &PROGRESSION_TARGETS), [5]);
    assert!(pick_checkpoints(&[], &PROGRESSION_TARGETS).is_empty());
}

#[test]
fn the_latest_run_is_the_newest_with_a_config_and_a_version() {
    let runs = Folder::new("latest");
    assert_eq!(latest_run_with_checkpoints(&runs.0.join("nothing")), None);
    let good = make_run(&runs, "2026-01-01_0000_a", &[1], None, false);
    make_run(&runs, "2026-01-02_0000_empty", &[], None, false);
    let bare = make_run(&runs, "2026-01-03_0000_bare", &[1], None, false);
    fs::remove_file(bare.config()).unwrap();
    assert_eq!(latest_run_with_checkpoints(&runs.0), Some(good));
}

#[test]
fn the_default_opponent_is_the_best_evaluated_generalist_the_latest_on_a_tie() {
    let runs = Folder::new("generalist");
    make_run(&runs, "2026-01-01_0000_fixed", &[1], Some("0.55"), true);
    let best = make_run(&runs, "2026-01-02_0000_random", &[1], Some("1.0"), true);
    make_run(&runs, "2026-01-03_0000_weak", &[1], Some("0.33"), true);
    make_run(&runs, "2026-01-04_0000_unevaluated", &[1], None, true);
    assert_eq!(best_generalist_run(&runs.0), Some(best));
    let tie = make_run(&runs, "2026-01-05_0000_random2", &[1], Some("1.0"), true);
    assert_eq!(best_generalist_run(&runs.0).as_ref(), Some(&tie));
    make_run(&runs, "2026-01-06_0000_nobest", &[1], Some("1.0"), false);
    for (name, value) in [
        ("nan", ".nan"),
        ("inf", ".inf"),
        ("word", "true"),
        ("minf", "-.inf"),
    ] {
        let run = make_run(
            &runs,
            &format!("2026-01-07_0000_{name}"),
            &[1],
            Some(value),
            true,
        );
        assert_eq!(eval_success_rate(&run), None, "{value}");
    }
    assert_eq!(best_generalist_run(&runs.0), Some(tie));
}

#[test]
fn without_any_evaluation_the_latest_run_is_the_opponent() {
    let runs = Folder::new("fallback");
    make_run(&runs, "2026-01-01_0000_a", &[1], None, true);
    let broken = make_run(&runs, "2026-01-02_0000_b", &[1], Some("[oops"), true);
    assert_eq!(best_generalist_run(&runs.0), Some(broken));
    assert_eq!(best_generalist_run(&runs.0.join("nothing")), None);
}

#[test]
fn a_broken_version_is_an_error_once_and_the_rest_still_load() {
    let runs = Folder::new("broken-version");
    let run = make_run(&runs, "a", &[256, 512], None, true);
    fs::write(run.checkpoint(256), "not a model").unwrap();
    let mut library = VersionLibrary::new(run.clone());
    let error = library.load(Pick::Steps(256)).unwrap_err();
    assert!(error.contains("model_000000256"), "{error}");
    assert_eq!(library.load(Pick::Steps(512)).unwrap().steps, 512);
    assert!(
        library
            .load(Pick::Steps(999))
            .unwrap_err()
            .contains("no existe")
    );
    assert_eq!(library.load(Pick::Best).unwrap().steps, 0);

    fixed_policy(0.0, 0.0).save(&run.checkpoint(256)).unwrap();
    assert!(library.load(Pick::Steps(256)).is_err(), "remembered");
    library.clear_failure(Pick::Steps(256));
    assert!(library.load(Pick::Steps(256)).is_ok());
}

#[test]
fn without_a_best_model_the_best_is_the_latest_version() {
    let runs = Folder::new("nobest");
    let mut library = VersionLibrary::new(make_run(&runs, "a", &[1, 9], None, false));
    assert_eq!(library.load(Pick::Best).unwrap().steps, 9);
    let mut empty = VersionLibrary::new(make_run(&runs, "b", &[], None, false));
    assert!(empty.load(Pick::Best).unwrap_err().contains("versiones"));
}

#[test]
fn new_versions_are_noticed_every_few_seconds() {
    let runs = Folder::new("growing");
    let run = make_run(&runs, "a", &[1], None, false);
    let mut library = VersionLibrary::new(run.clone());
    fixed_policy(0.0, 0.0).save(&run.checkpoint(2)).unwrap();
    assert!(!library.refresh(1.0), "too soon to look again");
    assert!(library.refresh(10.0));
    assert_eq!(library.steps(), [1, 2]);
    assert!(!library.refresh(10.0));
    // A folder that goes away does not take what is on screen with it.
    fs::remove_dir_all(run.checkpoints()).unwrap();
    assert!(!library.refresh(10.0));
    assert_eq!(library.steps(), [1, 2]);
}

/// What a new player races against and watches learn.
#[test]
fn the_ai_of_the_game_is_whole_and_drives_well() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let run = built_in(&Paths::new(root)).expect("assets/ia/de-serie");
    let config = env_config(&run).unwrap();
    let steps = checkpoints(&run);
    let picked = pick_checkpoints(&steps, &PROGRESSION_TARGETS);
    assert_eq!(picked.len(), PROGRESSION_TARGETS.len() + 1, "{steps:?}");
    let mut library = VersionLibrary::new(run.clone());
    for step in steps {
        assert_eq!(library.load(Pick::Steps(step)).unwrap().steps, step);
    }
    assert_eq!(eval_success_rate(&run), Some(1.0));
    let best = library.load(Pick::Best).unwrap();
    for track in ["harbor", "canyon", "eval:7"] {
        let track = resolve_track(track).unwrap();
        let laps = best_laps(&best, &track, &config);
        assert!(laps.is_some(), "{}", track.name);
    }
    let size = |file: std::path::PathBuf| std::fs::metadata(file).unwrap().len();
    let models = std::fs::read_dir(run.checkpoints()).unwrap();
    let all: u64 = models.map(|file| size(file.unwrap().path())).sum();
    assert!(all < 2_000_000, "it goes in the repository");
}
