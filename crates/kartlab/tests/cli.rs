//! The whole program from the command line, end to end: a tiny training, its files, its
//! evaluation and a video of it, and the other commands that open no window.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// An empty folder of its own, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("kartlab-cli-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Whether `kartlab <arguments>` succeeded, what it printed and what it complained about.
fn kartlab(arguments: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_kartlab"))
        .args(arguments)
        .current_dir(repo())
        .output()
        .expect("the program runs");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn must(arguments: &[&str]) -> String {
    let (ok, out, errors) = kartlab(arguments);
    assert!(ok, "kartlab {arguments:?}: {errors}");
    out
}

#[test]
fn a_tiny_training_is_evaluated_and_recorded() {
    let folder = Folder::new("train");
    let config = "name: smoke\ntotal_steps: 512\nn_envs: 2\nlow_priority: false\n\
                  ppo:\n  n_steps: 64\n  batch_size: 64\n  n_epochs: 1\n\
                  checkpoint_every: 256\ncheckpoint_at: [0]\neval_tracks: []\n\
                  env:\n  track: harbor\n";
    fs::write(folder.0.join("smoke.yaml"), config).unwrap();
    let runs = folder.file("runs");
    let said = must(&["train", &folder.file("smoke.yaml"), "--runs-dir", &runs]);
    assert!(said.contains("Terminado"), "{said}");

    let run = fs::read_dir(&runs).unwrap().next().unwrap().unwrap().path();
    for file in [
        "config.yaml",
        "meta.yaml",
        "metrics.csv",
        "summary.yaml",
        "checkpoints/model_000000000.json",
        "checkpoints/model_000000512.json",
        "checkpoints/latest.json",
    ] {
        assert!(run.join(file).is_file(), "{file} is missing");
    }

    // No evaluation ran in so short a training, so there is no best model yet.
    fs::copy(
        run.join("checkpoints/model_000000512.json"),
        run.join("best_model.json"),
    )
    .unwrap();
    let run_text = run.display().to_string();
    let report = run.join("eval_best_model.yaml");
    // A look at something else is not the exam that the game goes by.
    for look in [
        &["--track", "harbor", "--laps", "1"][..],
        &["--tracks", "2"],
        &["--laps", "2"],
        &["--track-file", "tracks/ejemplo.json"],
    ] {
        let said = must(&[&["evaluate", "--run", &run_text], look].concat());
        assert!(said.contains("Éxito:"), "{said}");
        assert!(said.contains("no se guarda"), "{look:?}: {said}");
        assert!(!report.exists(), "{look:?}");
    }
    let said = must(&["evaluate", "--run", &run_text]);
    assert!(said.contains("Resultados en"), "{said}");
    let whole = fs::read_to_string(&report).unwrap();
    assert!(whole.contains("laps: 3\nsuccess_rate: 0.0\n"), "{whole}");
    must(&["evaluate", "--run", &run_text, "--track", "harbor"]);
    assert_eq!(fs::read_to_string(&report).unwrap(), whole);

    let out = folder.file("demo.mp4");
    let (ok, said, errors) = kartlab(&[
        "video",
        "demo",
        "--run",
        &run_text,
        "--out",
        &out,
        "--track",
        "plateau",
        "--seconds",
        "0.5",
    ]);
    if errors.contains("ffmpeg") && errors.contains("Instálalo") {
        eprintln!("SKIPPED the video: {errors}");
        assert!(!ok);
        return;
    }
    assert!(ok, "{errors}");
    assert!(said.contains("1920x1080, 60 fps, 239 fotogramas"), "{said}");
    assert!(fs::metadata(&out).is_ok_and(|file| file.len() > 0));
    assert!(!folder.0.join("demo.part.mp4").exists());
}

#[test]
fn a_video_of_a_folder_that_is_no_run_is_refused() {
    let folder = Folder::new("norun");
    let (ok, _, errors) = kartlab(&["video", "race", "--run", &folder.file("nothing")]);
    assert!(!ok && errors.contains("no existe"), "{errors}");
}

#[test]
fn the_gallery_and_the_benchmarks_run() {
    let folder = Folder::new("tools");
    let gallery = folder.file("gallery.png");
    must(&["gallery", "--count", "2", "--showcase", "--out", &gallery]);
    assert!(fs::metadata(&gallery).is_ok_and(|file| file.len() > 0));
    must(&["track", "validate", "tracks/ejemplo.json"]);
    let timed = must(&["render-bench", "--frames", "2", "--drift", "--light"]);
    for part in [
        "persecución",
        "retransmisión",
        "cenital",
        "suelo",
        "interfaz",
        "1280x720",
        "1920x1080",
    ] {
        assert!(timed.contains(part), "{part} is not in: {timed}");
    }
}

#[test]
fn track_files_are_checked_and_exported() {
    let folder = Folder::new("tracks");
    let out = folder.file("seed.json");
    must(&["track", "export", "--seed", "3", "--out", &out]);
    let said = must(&["track", "validate", &out]);
    assert!(said.starts_with("OK "), "{said}");
    let cut = folder.file("cut.json");
    fs::write(&cut, "{\"format\": 1,").unwrap();
    let (ok, _, errors) = kartlab(&["track", "validate", &out, &cut]);
    assert!(!ok && errors.contains("JSON no válido"), "{errors}");
    for seed in ["1000000", "-1"] {
        let (ok, _, _) = kartlab(&["track", "export", "--seed", seed, "--out", &cut]);
        assert!(!ok, "seed {seed}");
    }
    let (ok, _, errors) = kartlab(&["evaluate", "--track-file", &cut, "--runs-dir", &out]);
    assert!(!ok && errors.contains("JSON no válido"), "{errors}");
}
