//! Trainings launched from the menu, with the real program as the trainer.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime};

use kart_train::exam;
use kartlab::play::training::{
    Folders, JOB_FILE_NAME, Outcome, STOP_WAIT, TrainingJob, estimate_minutes, estimate_text,
    first_comment, hold_lock, last_metrics_steps, list_configs, live_run, load_config,
    trainer_command,
};

use super::Folder;
use super::versions::report;

const PROGRAM: &str = env!("CARGO_BIN_EXE_kartlab");

/// A configuration that trains for `steps`, small and without evaluations.
fn config(folder: &Folder, steps: u64) -> PathBuf {
    let text = format!(
        "# Una prueba\nname: mini\ntotal_steps: {steps}\nn_envs: 2\nlow_priority: false\n\
         ppo: {{n_steps: 64, batch_size: 64, n_epochs: 1}}\ncheckpoint_at: [0]\n\
         eval_tracks: []\nenv: {{max_seconds: 5.0, track: harbor}}\n"
    );
    folder.write("mini.yaml", &text)
}

fn wait(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "waiting for {what}"
        );
        sleep(Duration::from_millis(50));
    }
}

/// Stops the trainer when a test ends, however it ends, and waits for it.
struct StopOnDrop(TrainingJob);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.request_stop(SystemTime::now());
        let start = Instant::now();
        while self.0.running() && start.elapsed() < Duration::from_secs(20) {
            sleep(Duration::from_millis(50));
        }
    }
}

fn summary(run: &Path) -> String {
    fs::read_to_string(run.join("summary.yaml")).unwrap()
}

#[test]
fn estimates_do_not_promise_more_than_they_know() {
    assert_eq!(estimate_text(100_000), "unos segundos");
    assert_eq!(estimate_text(1_500_000), "menos de un minuto");
    assert_eq!(estimate_text(10_000_000), "unos 3 min");
    assert_eq!(estimate_minutes(1), 1);
}

#[test]
fn configs_are_listed_with_name_steps_and_first_comment() {
    let folder = Folder::new("configs");
    folder.write("a.yaml", "# Primera línea\n# Segunda\nname: a\n");
    folder.write("b.yaml", "name: b\ntotal_steps: 200000000\n");
    folder.write("c.yaml", "name: c\nnope: 1\n");
    folder.write("d.yaml", "name: d\ntotal_steps: [");
    folder.write("notes.txt", "x");
    let found = list_configs(&folder.0);
    let [a, b, c, d] = found.as_slice() else {
        panic!("{found:?}")
    };
    assert_eq!(
        (a.name.as_str(), a.comment.as_str()),
        ("a", "Primera línea")
    );
    assert_eq!((b.comment.as_str(), b.total_steps), ("", 200_000_000));
    assert!(b.is_long() && !a.is_long());
    let error = c.error.as_deref().unwrap();
    assert!(
        error.starts_with("c.yaml: configuración no válida"),
        "{error}"
    );
    assert!(
        error.contains("nope") && error.contains("línea 2"),
        "{error}"
    );
    assert_eq!((c.name.as_str(), c.total_steps), ("c", 0));
    assert!(d.error.is_some());
    assert_eq!(first_comment(&folder.0.join("missing.yaml")), "");
    assert!(
        load_config(&folder.0.join("nada.yaml"))
            .unwrap_err()
            .contains("no existe")
    );
}

#[test]
fn the_trainer_gets_the_config_the_runs_folder_and_a_stop_file() {
    let command = trainer_command(
        Path::new("kartlab"),
        Path::new("c.yaml"),
        Path::new("runs"),
        Path::new("s.stop"),
    );
    let args: Vec<_> = command.get_args().map(|a| a.to_string_lossy()).collect();
    assert_eq!(
        args,
        [
            "train",
            "c.yaml",
            "--runs-dir",
            "runs",
            "--stop-file",
            "s.stop"
        ]
    );
}

#[test]
fn a_launch_that_fails_and_a_bad_config_are_said() {
    let folder = Folder::new("nolaunch");
    let folders = Folders::in_root(&folder.0);
    let now = SystemTime::now();
    let bad = folder.write("bad.yaml", "name: x\nplayers: 3\n");
    let error = TrainingJob::start(Path::new(PROGRAM), &bad, &folders, now);
    assert!(error.err().unwrap().contains("players"));
    let missing = folder.0.join("no-such-program");
    let error = TrainingJob::start(&missing, &config(&folder, 1000), &folders, now);
    assert!(error.err().unwrap().starts_with("No se pudo lanzar"));
    assert!(!folders.logs.join(JOB_FILE_NAME).exists());
}

#[test]
fn a_training_runs_to_its_end_and_leaves_no_job_files() {
    let folder = Folder::new("finish");
    let folders = Folders::in_root(&folder.0);
    let start = SystemTime::now();
    let mut job =
        TrainingJob::start(Path::new(PROGRAM), &config(&folder, 1024), &folders, start).unwrap();
    assert!(folders.logs.join(JOB_FILE_NAME).exists());
    wait("the end", || !job.running());
    let outcome = job.outcome();
    assert_eq!(outcome, Some(Outcome::Finished), "{:?}", job.log_tail(5));
    assert_eq!(job.status_line(start), "Entrenamiento terminado: mini");
    let run = job.run().expect("the run folder");
    assert_eq!(job.steps(), 1024);
    assert!(summary(&run.root).contains("interrupted: false"));
    assert!(job.log_tail(1)[0].starts_with("Terminado"));
    job.request_stop(start);
    assert!(!job.stop_path().exists(), "nothing to stop");
    job.update(start);
    assert!(!folders.logs.join(JOB_FILE_NAME).exists());
    assert!(TrainingJob::adopt(&folders, start).is_none());
}

#[test]
fn a_finished_training_does_not_forget_the_one_of_another_window() {
    let folder = Folder::new("two-windows");
    let folders = Folders::in_root(&folder.0);
    let start = SystemTime::now();
    let mut first =
        TrainingJob::start(Path::new(PROGRAM), &config(&folder, 1024), &folders, start).unwrap();
    wait("the end", || !first.running());
    let other = folders.logs.join("train-9.stop");
    write_job(&folders, std::process::id(), &other, 2);
    let _lock = hold_lock(&other).unwrap();
    first.update(start);
    assert!(!first.stop_path().exists());
    assert!(TrainingJob::adopt(&folders, start).is_some());
}

#[test]
fn a_new_session_adopts_a_live_training_and_stops_it_cleanly() {
    let folder = Folder::new("adopt");
    let folders = Folders::in_root(&folder.0);
    let start = SystemTime::now();
    let endless = config(&folder, 30_000_000);
    let job = TrainingJob::start(Path::new(PROGRAM), &endless, &folders, start).unwrap();
    let mut guard = StopOnDrop(job);
    let first = &mut guard.0;
    wait("some steps", || first.steps() > 0);
    assert!(live_run(&folders.runs, SystemTime::now()).is_some());
    let later = start + Duration::from_secs(192);
    let line = first.status_line(later);
    assert!(
        line.starts_with("Entrenando: mini, ") && line.ends_with(" %, 3:12"),
        "{line}"
    );

    let mut adopted = TrainingJob::adopt(&folders, start).expect("still alive");
    assert!(adopted.running() && !adopted.stopping());
    assert_eq!(
        (adopted.name(), adopted.total_steps()),
        ("mini", 30_000_000)
    );
    let run = adopted.run().unwrap();
    assert_eq!(Some(&run), first.run().as_ref());
    adopted.request_stop(start);
    assert!(adopted.stop_path().exists() && adopted.stopping());
    assert_eq!(adopted.status_line(start), "Parando: mini…");
    let mut again = TrainingJob::adopt(&folders, start).expect("still saving");
    assert!(again.stopping() || !again.running());
    wait("the stop", || !first.running());
    let summary = summary(&run.root);
    assert!(summary.contains("interrupted: true"), "{summary}");
    assert!(run.read_latest().is_some());
    assert!(
        live_run(&folders.runs, SystemTime::now()).is_none(),
        "it has its summary"
    );
    adopted.update(start);
    assert!(!folders.logs.join(JOB_FILE_NAME).exists() && !adopted.stop_path().exists());
}

#[test]
fn a_trainer_that_ignores_the_stop_file_is_ended_after_the_grace() {
    let folder = Folder::new("deaf");
    let folders = Folders::in_root(&folder.0);
    let stop = folders.logs.join("train-1.stop");
    fs::create_dir_all(&folders.logs).unwrap();
    // Something that runs for long, and this test holding the lock in its name.
    let mut deaf = if cfg!(windows) {
        let mut command = Command::new("ping");
        command.args(["-n", "60", "127.0.0.1"]);
        command
    } else {
        let mut command = Command::new("sleep");
        command.arg("60");
        command
    };
    let mut child = deaf.stdout(std::process::Stdio::null()).spawn().unwrap();
    let lock = hold_lock(&stop).unwrap();
    write_job(&folders, child.id(), &stop, 2);
    let now = SystemTime::now();
    let mut job = TrainingJob::adopt(&folders, now).unwrap();
    job.request_stop(now);
    job.update(now + STOP_WAIT - Duration::from_secs(1));
    assert!(
        child.try_wait().unwrap().is_none(),
        "it still has time to save"
    );
    job.update(now + STOP_WAIT + Duration::from_secs(1));
    wait("the end", || child.try_wait().unwrap().is_some());
    drop(lock);
    assert!(!job.running());
}

pub fn write_job(folders: &Folders, pid: u32, stop: &Path, format: u32) {
    let job = serde_json::json!({
        "format": format, "pid": pid, "started_at": 1_700_000_000_000_u64, "name": "previo",
        "total_steps": 400_000, "config": "previo.yaml", "log": folders.logs.join("x.log"),
        "stop": stop, "runs_dir": folders.runs, "run": null,
    });
    fs::create_dir_all(&folders.logs).unwrap();
    fs::write(folders.logs.join(JOB_FILE_NAME), job.to_string()).unwrap();
}

/// Nobody tells a later session how the trainer of an earlier one ended.
#[test]
fn an_adopted_training_ended_well_only_if_it_left_its_summary() {
    let folder = Folder::new("ending");
    let folders = Folders::in_root(&folder.0);
    let stop = folders.logs.join("train-4.stop");
    let now = SystemTime::now();
    let ends = |leaves: &[(&str, &str)]| {
        write_job(&folders, std::process::id(), &stop, 2);
        let lock = hold_lock(&stop).unwrap();
        let mut job = TrainingJob::adopt(&folders, now).unwrap();
        assert_eq!(job.outcome(), None);
        for (file, text) in leaves {
            folder.write(&format!("runs/2026-01-01_0000_x/{file}"), text);
        }
        drop(lock);
        job.update(now);
        let said = (job.outcome().unwrap(), job.status_line(now));
        assert!(!folders.logs.join(JOB_FILE_NAME).exists());
        said
    };
    let broken = Outcome::Broken(None);
    let cut = "previo: se cortó antes de acabar".to_owned();
    assert_eq!(ends(&[]), (broken, cut.clone()), "it left nothing at all");
    let half = [
        ("config.yaml", "name: x\n"),
        ("metrics.csv", "steps\n512\n"),
    ];
    assert_eq!(ends(&half), (broken, cut));
    let finished = "Entrenamiento terminado: previo".to_owned();
    let summary = ("summary.yaml", "steps: 512\n");
    assert_eq!(ends(&[summary]), (Outcome::Finished, finished.clone()));

    // One that does not pass the exam will not be the rival: better to say it now.
    let graded = |rate| report(&exam::tracks(), exam::LAPS, rate);
    let failed = "previo: acaba 9 de 20, aún no corre".to_owned();
    let exam = "eval_best_model.yaml";
    assert_eq!(ends(&[(exam, &graded("0.45"))]).1, failed);
    assert_eq!(ends(&[(exam, &graded("0.9"))]).1, finished);
}

#[test]
fn a_job_file_of_a_dead_or_corrupt_training_is_removed_and_an_old_one_left_alone() {
    let folder = Folder::new("stale");
    let folders = Folders::in_root(&folder.0);
    let job_file = folders.logs.join(JOB_FILE_NAME);
    let stop = folders.logs.join("train-2.stop");
    let now = SystemTime::now();
    write_job(&folders, std::process::id(), &stop, 2);
    assert!(
        TrainingJob::adopt(&folders, now).is_none(),
        "nobody holds the lock"
    );
    assert!(!job_file.exists());
    for text in ["", "{", "[1]", "{\"pid\": \"x\"}", "null"] {
        fs::write(&job_file, text).unwrap();
        assert!(TrainingJob::adopt(&folders, now).is_none());
        assert!(!job_file.exists(), "{text}");
    }
    write_job(&folders, std::process::id(), &stop, 1);
    assert!(TrainingJob::adopt(&folders, now).is_none());
    assert!(
        job_file.exists(),
        "a training of the Python version is not ours to forget"
    );
}

#[test]
fn a_trainer_launched_a_moment_ago_is_adopted_even_if_it_is_still_starting() {
    let folder = Folder::new("starting");
    let folders = Folders::in_root(&folder.0);
    let stop = folders.logs.join("train-3.stop");
    write_job(&folders, std::process::id(), &stop, 2);
    let now = SystemTime::now();
    let since_1970 = now.duration_since(SystemTime::UNIX_EPOCH).unwrap();
    let job_file = folders.logs.join(JOB_FILE_NAME);
    let text = fs::read_to_string(&job_file).unwrap();
    let started = since_1970.as_millis().to_string();
    fs::write(&job_file, text.replace("1700000000000", &started)).unwrap();
    let trainer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        hold_lock(&stop).unwrap()
    });
    let job = TrainingJob::adopt(&folders, now);
    let _lock = trainer.join().unwrap();
    assert!(job.is_some_and(|mut job| job.running()));
    assert!(job_file.exists());
}

#[test]
fn the_progress_is_read_from_the_last_whole_row() {
    let folder = Folder::new("metrics");
    let path = folder.0.join("metrics.csv");
    assert_eq!(last_metrics_steps(&path), 0);
    let rows: String = (1..2000).map(|i| format!("{},{i}\n", i * 512)).collect();
    fs::write(&path, format!("steps,time_s\n{rows}")).unwrap();
    assert_eq!(last_metrics_steps(&path), 1999 * 512);
}

#[test]
fn a_run_is_live_while_its_metrics_are_fresh_and_it_has_no_summary() {
    let folder = Folder::new("live");
    let runs = folder.0.join("runs");
    folder.write("runs/2026-01-01_0000_x/config.yaml", "name: x\n");
    assert!(
        live_run(&runs, SystemTime::now()).is_none(),
        "no metrics yet"
    );
    folder.write("runs/2026-01-01_0000_x/metrics.csv", "steps\n1\n");
    let now = SystemTime::now();
    assert!(live_run(&runs, now + Duration::from_secs(30)).is_some());
    assert!(live_run(&runs, now + Duration::from_secs(120)).is_none());
    folder.write("runs/2026-01-01_0000_x/summary.yaml", "steps: 1\n");
    assert!(live_run(&runs, now).is_none());
}
