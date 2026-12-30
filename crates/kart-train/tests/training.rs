//! Whole trainings, short ones: what they leave on disk and what they must not depend on.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use kart_core::env::EnvConfig;
use kart_core::rng::Rng;
use kart_train::config::{LrSchedule, TrainConfig};
use kart_train::evaluate::{End, EvalResult, TrackResult, eval_tracks, evaluate};
use kart_train::exam;
use kart_train::policy::{Policy, SavedPolicy};
use kart_train::run::RunPaths;
use kart_train::train::{Options, train};

/// A folder for one test, deleted at the end.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("kartlab-{}-{name}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const TINY: &str = "
name: tiny
total_steps: 1000
n_envs: 4
low_priority: false
ppo: {n_steps: 32, batch_size: 48, n_epochs: 2, net_arch: [16], lr_schedule: linear}
checkpoint_every: 300
checkpoint_at: [0, 100]
eval_every: 500
eval_tracks: [plateau]
eval_laps: 1
";

fn run(config: &TrainConfig, folder: &Folder, threads: usize) -> RunPaths {
    let options = Options {
        runs_dir: &folder.0,
        stop_file: None,
        interrupted: &AtomicBool::new(false),
        threads,
        quiet: true,
    };
    train(config, &options).unwrap()
}

/// The rows of a CSV file, without its header.
fn rows(path: &Path) -> Vec<Vec<f64>> {
    let text = fs::read_to_string(path).unwrap();
    let numbers = |line: &str| line.split(',').map(|x| x.parse().unwrap_or(-1.0)).collect();
    text.lines().skip(1).map(numbers).collect()
}

#[test]
fn a_run_leaves_everything_it_did_on_disk() {
    let folder = Folder::new("complete");
    let config = TrainConfig::parse(TINY).unwrap();
    let run = run(&config, &folder, 2);

    // 1000 steps are 8 batches of 128. Checkpoints are named after the step they were due at,
    // and the best policy of the evaluations is one of them too.
    let mut names: Vec<String> = fs::read_dir(run.checkpoints())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    let best = SavedPolicy::load(&run.best_model()).unwrap();
    assert_eq!(
        best,
        SavedPolicy::load(&run.checkpoint(best.steps)).unwrap()
    );
    let mut expected = vec![0, 100, 300, 600, 900, 1024, best.steps];
    expected.sort_unstable();
    expected.dedup();
    let expected = expected
        .into_iter()
        .map(|steps| format!("model_{steps:09}.json"));
    let expected: Vec<_> = expected.collect();
    assert_eq!(names[1..], expected);
    assert_eq!(names[0], "latest.json");
    assert_eq!(run.read_latest().unwrap().steps, 1024);
    for name in expected {
        let saved = SavedPolicy::load(&run.checkpoints().join(&name)).unwrap();
        assert_eq!(name, format!("model_{:09}.json", saved.steps));
        assert_eq!(saved.policy.observations(), 18);
        assert_eq!(saved.reward_scale.unwrap().count > 1.0, saved.steps > 0);
    }

    let metrics = rows(&run.metrics());
    let steps: Vec<f64> = metrics.iter().map(|row| row[0]).collect();
    assert_eq!(
        steps,
        (1..=8).map(|k| f64::from(k * 128)).collect::<Vec<_>>()
    );
    let rates: Vec<f64> = metrics.iter().map(|row| row[13]).collect();
    assert!(rates.windows(2).all(|pair| pair[1] < pair[0]));
    assert_eq!(rates[7], 0.0); // linear: nothing left at the end
    let evals = rows(&run.evals());
    assert_eq!(
        evals.iter().map(|row| row[0]).collect::<Vec<_>>(),
        [500.0, 1000.0, 1024.0]
    );
    assert!(run.best_model().exists() && run.summary().exists());

    // The copy of the configuration means the same as the original.
    assert_eq!(TrainConfig::load(&run.config()).unwrap(), config);
    assert_eq!(RunPaths::latest(&folder.0), Some(run));
}

/// The game asks no one: it races with the AI of the player if this file says it is good enough.
#[test]
fn the_best_policy_takes_the_exam_if_it_learned_any_track() {
    let folder = Folder::new("exam");
    let config = TrainConfig::parse(TINY).unwrap();
    let report = |run: &RunPaths| run.root.join("eval_best_model.yaml");
    let examined = run(&config, &folder, 2);
    let written = fs::read_to_string(report(&examined)).unwrap();
    assert_eq!(exam::grade(&examined), Some(0));

    // What it says is what the best policy does, taking the exam again.
    let best = SavedPolicy::load(&examined.best_model()).unwrap();
    let (env, _) = config.env_config().unwrap();
    let tracks = eval_tracks(&exam::tracks()).unwrap();
    let again = evaluate(&best.policy, &tracks, &env, exam::LAPS).unwrap();
    assert_eq!(again.tracks.len(), 20);
    let path = exam::keep(&examined, &examined.best_model(), &again).unwrap();
    assert_eq!(path, report(&examined));
    assert_eq!(fs::read_to_string(path).unwrap(), written);

    // The one that learns a single track is judged there, and without a best policy there is
    // nothing to examine.
    for change in ["env: {track: harbor}", "eval_tracks: []"] {
        let text = TINY.replace("eval_tracks: [plateau]\n", "") + change;
        let run = run(&TrainConfig::parse(&text).unwrap(), &folder, 2);
        assert!(!report(&run).exists(), "{change}");
        assert_eq!(exam::grade(&run), None);
    }
}

#[test]
fn the_result_does_not_depend_on_the_threads_but_on_the_seed() {
    let folder = Folder::new("threads");
    let mut config = TrainConfig::parse(TINY).unwrap();
    let last = |config: &TrainConfig, threads| {
        let path = run(config, &folder, threads).checkpoint(1024);
        SavedPolicy::load(&path).unwrap()
    };
    let one = last(&config, 1);
    assert_eq!(one, last(&config, 3));
    config.seed = 1;
    assert_ne!(one, last(&config, 1));
}

/// The kart trembles less and less, but goes on trying the drift button as much as ever.
#[test]
fn the_noise_goes_down_to_what_was_asked_except_that_of_the_button() {
    let folder = Folder::new("noise");
    let mut config = TrainConfig::parse(TINY).unwrap();
    config.env.insert("drift".into(), true.into());
    config.ppo.log_std_end = Some(-2.0);
    let run = run(&config, &folder, 2);
    let noise = |steps| {
        let saved = SavedPolicy::load(&run.checkpoint(steps)).unwrap();
        saved.policy.log_std
    };
    let button = config.ppo.button_log_std;
    assert_eq!(noise(0), [-0.5, -0.5, button]);
    let half = noise(600); // the policy of 512 steps
    assert!(half[..2].iter().all(|std| *std < -1.0), "{half:?}");
    let end = noise(1024);
    assert!(end[..2].iter().all(|std| *std <= -2.0), "{end:?}");
    assert_eq!((half[2], end[2]), (button, button));

    // Until `settle_from` it stays where it was, and it still ends in the same place.
    config.ppo.settle_from = 700;
    let run = self::run(&config, &folder, 2);
    let noise = |steps| {
        let saved = SavedPolicy::load(&run.checkpoint(steps)).unwrap();
        saved.policy.log_std
    };
    assert!(noise(600)[..2].iter().all(|std| *std > -0.7));
    assert!(noise(1024)[..2].iter().all(|std| *std <= -2.0));
}

#[test]
fn stopping_keeps_the_last_policy_and_skips_the_evaluation() {
    let folder = Folder::new("stop");
    let mut config = TrainConfig::parse(TINY).unwrap();
    config.total_steps = 1_000_000_000; // only a stop can end it
    let stop_file = folder.0.join("stop");
    fs::write(&stop_file, "").unwrap();
    for (stop_file, interrupted) in [(Some(stop_file.as_path()), false), (None, true)] {
        let interrupted = AtomicBool::new(interrupted);
        let options = Options {
            runs_dir: &folder.0,
            stop_file,
            interrupted: &interrupted,
            threads: 1,
            quiet: true,
        };
        let run = train(&config, &options).unwrap();
        assert_eq!(run.read_latest().unwrap().steps, 128);
        assert!(run.checkpoint(128).exists());
        assert!(rows(&run.evals()).is_empty() && !run.best_model().exists());
        let summary = fs::read_to_string(run.summary()).unwrap();
        assert!(summary.contains("interrupted: true"), "{summary}");
        interrupted.store(false, Ordering::Relaxed);
    }
}

/// The point of all this: driving gets better with practice. With this many steps the Python
/// version gave rewards of 39 and 46 in its two runs on this track.
#[test]
fn it_learns_to_drive() {
    let folder = Folder::new("learns");
    let config = TrainConfig::parse(
        "
name: learns
total_steps: 80000
low_priority: false
env: {track: plateau}
ppo: {batch_size: 1024}
eval_tracks: []
",
    )
    .unwrap();
    let run = run(&config, &folder, 2);
    let rewards: Vec<f64> = rows(&run.metrics()).iter().map(|row| row[4]).collect();
    let (first, last) = (rewards[0], rewards[rewards.len() - 1]);
    assert!(first < 0.0 && last > 25.0, "from {first} to {last}");
}

#[test]
fn wrong_configurations_are_refused() {
    for (change, complaint) in [
        ("total_step: 5", "total_step"),
        ("ppo: {learning_rat: 1}", "learning_rat"),
        ("ppo: {lr_schedule: cosine}", "cosine"),
        ("ppo: {batch_size: 0}", "batch_size"),
        ("env: {ray_cuont: 3}", "ray_cuont"),
        ("env: {track_width: [14, 10]}", "track_width"),
        ("env: {track: 'eval:3'}", "evaluación"),
        ("curriculum: [{track_width: [10, 14]}]", "from_steps"),
        ("normalize_obs: true", "normalize_obs"),
        ("n_envs: 0", "n_envs"),
    ] {
        let error = TrainConfig::parse(&format!("name: x\n{change}")).unwrap_err();
        assert!(error.contains(complaint), "{change}: {error}");
    }
    assert!(TrainConfig::parse("seed: 1").unwrap_err().contains("name"));
}

#[test]
fn the_configurations_of_the_project_are_valid() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
    let mut count = 0;
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "yaml") {
            continue;
        }
        let config = TrainConfig::load(&path).unwrap();
        let (env, track) = config.env_config().unwrap();
        assert_eq!(config.ppo.batch_size, 2048, "{}", config.name);
        assert_eq!(config.ppo.lr_schedule, LrSchedule::Linear);
        // All of them teach how to drift.
        assert!(env.drift && env.start_drifting > 0.0, "{}", config.name);
        if config.name == "random-tracks" {
            assert_eq!((env.track_length, track), ((700.0, 1400.0), None));
        }
        count += 1;
    }
    assert!(count >= 3);
}

#[test]
fn a_policy_that_does_nothing_gets_stuck() {
    let mut policy = Policy::new(18, 2, &[8], 0.0, &mut Rng::new(0));
    policy.actor.params.fill(0.0);
    let tracks = eval_tracks(&["harbor".into(), "eval:1".into()]).unwrap();
    let result = evaluate(&policy, &tracks, &EnvConfig::default(), 1).unwrap();
    assert!(result.tracks.iter().all(|track| track.end == End::Stuck));
    assert_eq!((result.success_rate(), result.progress_mean()), (0.0, 0.0));
    assert_eq!(result.lap_time_mean(), None);

    let blind = EnvConfig {
        ray_count: 5,
        ..EnvConfig::default()
    };
    assert!(evaluate(&policy, &tracks, &blind, 1).is_err());
}

/// However much it practised elsewhere, it is judged on the track of the evaluation.
#[test]
fn a_policy_that_practised_elsewhere_is_evaluated_on_the_track_asked_for() {
    let policy = Policy::new(18, 2, &[8], 0.0, &mut Rng::new(3));
    let tracks = eval_tracks(&["harbor".into(), "canyon".into(), "plateau".into()]).unwrap();
    let practised = EnvConfig {
        practice: 1.0,
        ..EnvConfig::default()
    };
    let usual = evaluate(&policy, &tracks, &EnvConfig::default(), 1).unwrap();
    assert_eq!(evaluate(&policy, &tracks, &practised, 1).unwrap(), usual);
}

#[test]
fn a_curriculum_stage_changes_the_tracks_only_from_its_step_on() {
    let folder = Folder::new("curriculum");
    let mut config = TrainConfig::parse(TINY).unwrap();
    let policies = |config: &TrainConfig| {
        let run = run(config, &folder, 1);
        [300, 1024].map(|steps| SavedPolicy::load(&run.checkpoint(steps)).unwrap())
    };
    let plain = policies(&config);
    let staged = format!("{TINY}curriculum: [{{from_steps: 500, track_width: [18, 18]}}]\n");
    config.curriculum = TrainConfig::parse(&staged).unwrap().curriculum;
    let changed = policies(&config);
    assert_eq!(plain[0], changed[0]);
    assert_ne!(plain[1], changed[1]);
}

/// First on any track, then on the one it has to learn.
#[test]
fn a_curriculum_stage_changes_how_much_it_practises_elsewhere() {
    let folder = Folder::new("practice");
    let policies = |curriculum: &str| {
        let text = format!("{TINY}env: {{track: harbor, practice: 1.0}}\n{curriculum}");
        let run = run(&TrainConfig::parse(&text).unwrap(), &folder, 1);
        [300, 1024].map(|steps| SavedPolicy::load(&run.checkpoint(steps)).unwrap())
    };
    let plain = policies("");
    let staged = policies("curriculum: [{from_steps: 500, practice: 0.0}]\n");
    assert_eq!(plain[0], staged[0]);
    assert_ne!(plain[1], staged[1]);
}

#[test]
fn the_best_policy_finishes_more_then_drives_further_then_laps_faster() {
    let result = |success, progress, lap: f64| EvalResult {
        tracks: vec![TrackResult {
            track: "eval:1".to_owned(),
            success,
            laps: 3,
            progress,
            seconds: 3.0 * lap,
            lap_times: vec![lap; 3],
            drifting: 0.0,
            end: End::Laps,
        }],
    };
    let base = result(false, 0.5, 30.0);
    assert!(result(true, 0.4, 40.0).is_better_than(&base));
    assert!(result(false, 0.6, 40.0).is_better_than(&base));
    assert!(result(false, 0.5, 29.0).is_better_than(&base));
    assert!(!result(false, 0.5, 30.0).is_better_than(&base));
    assert!(!result(false, 0.5, 31.0).is_better_than(&base));
}
