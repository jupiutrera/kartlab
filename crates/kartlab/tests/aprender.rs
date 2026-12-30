//! «La IA aprende tu circuito»: what each rule of the screen and of its trainer promises.
//! The trainings here are tiny and the specialist is recorded beforehand (the hand made
//! policy of the logic tests drives clean laps), so nothing has to learn to drive.

use std::cell::RefCell;
use std::fs::{self, File, TryLockError};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::Arc;
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime};

use kart_core::rng::Rng;
use kart_core::track::Track;
use kart_core::trackfile::TrackSpec;
use kart_render::camera::CameraKind;
use kart_render::palette::{Variant, rgb};
use kart_train::config::TrainConfig;
use kart_train::policy::{Policy, SavedPolicy};
use kart_train::run::RunPaths;
use kartlab::app::{Event, Key, Stage};
use kartlab::paths::Paths;
use kartlab::play::pilots::{
    self, Attempt, CROSSING_REFUSAL, Circuit, EVAL_REFUSAL, Outcome, Plan, Point, Trainer,
};
use kartlab::play::rival;
use kartlab::play::training::{Folders, TrainingJob};
use kartlab::screens::learn::{BUSY, LearnOptions, LearnScreen, Stage as Phase};
use kartlab::screens::menu::{MenuOptions, MenuScreen};
use kartlab::screens::viewer::{Mode, ViewerOptions, ViewerScreen};

const PROGRAM: &str = env!("CARGO_BIN_EXE_kartlab");

/// An empty project folder of its own, removed when the test ends.
struct Project(Paths);

impl Project {
    fn new(name: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("kartlab-learn-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Self(Paths::new(root))
    }

    /// The circuit of the repository called `name`.
    fn shipped(&self, name: &str) -> Circuit {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tracks")
            .join(name);
        Circuit::from_choice(&self.0, path.to_str().unwrap()).unwrap()
    }

    /// The circuit the hand made policy drives.
    fn plateau(&self) -> Circuit {
        Circuit::from_choice(&self.0, "plateau").unwrap()
    }

    fn harbor(&self) -> Circuit {
        Circuit::from_choice(&self.0, "harbor").unwrap()
    }

    fn options(&self, circuit: Circuit) -> LearnOptions {
        let mut options = LearnOptions::new(circuit);
        options.program = PROGRAM.into();
        options.total_steps = 16_000;
        options.threads = Some(2);
        options
    }

    /// A finished training of `circuit`: an untrained model, two that hardly drive and, as
    /// the last and best one, a model that drives clean laps.
    fn record_specialist(&self, circuit: &Circuit) -> RunPaths {
        let folder = pilots::folder(&self.0, &circuit.track);
        let run = RunPaths {
            root: folder.join("2026-01-01_0000_aprende"),
        };
        fs::create_dir_all(run.checkpoints()).unwrap();
        fs::write(
            run.config(),
            "name: aprende\nn_envs: 8\ntotal_steps: 64000\n\
             checkpoint_at: [0, 8000, 16000, 32000, 64000]\nenv: {track: plateau}\n",
        )
        .unwrap();
        let good = SavedPolicy::load(&golden()).unwrap();
        let steady = |steer: f32, throttle: f32| {
            let mut policy = Policy::new(18, 2, &[], 0.0, &mut Rng::new(0));
            policy.actor.params.fill(0.0);
            let end = policy.actor.params.len();
            policy.actor.params[end - 2..].copy_from_slice(&[steer, throttle]);
            policy
        };
        let models = [
            (0, steady(0.0, 0.0)),
            (8_000, steady(0.0, 1.0)),
            (16_000, steady(0.15, 0.6)),
            (32_000, steady(-0.05, 0.5)),
            (64_000, good.policy.clone()),
        ];
        for (steps, policy) in models {
            let saved = SavedPolicy {
                steps,
                policy,
                reward_scale: None,
            };
            saved.save(&run.checkpoint(steps)).unwrap();
        }
        good.save(&run.best_model()).unwrap();
        run
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0.root);
    }
}

fn golden() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/policy.json")
}

/// A stage over a learn screen that the test can still ask things.
struct Probe {
    stage: Stage,
    screen: Rc<RefCell<LearnScreen>>,
}

struct Shared(Rc<RefCell<LearnScreen>>);

impl kartlab::app::Activity for Shared {
    fn event(&mut self, event: &kartlab::app::Event, ctx: &mut kartlab::app::Context) {
        self.0.borrow_mut().event(event, ctx);
    }

    fn frame(
        &mut self,
        canvas: &mut kart_render::surface::Surface,
        ctx: &mut kartlab::app::Context,
    ) {
        self.0.borrow_mut().frame(canvas, ctx);
    }
}

impl Probe {
    fn new(screen: LearnScreen, interactive: bool) -> Self {
        let screen = Rc::new(RefCell::new(screen));
        let stage = Stage::new(Box::new(Shared(Rc::clone(&screen))), interactive);
        Self { stage, screen }
    }

    fn phase(&self) -> Phase {
        self.screen.borrow().stage()
    }

    /// How many of the colours of the attempts are on the canvas, old or fresh.
    fn tones(&self) -> usize {
        let pairs = [(15, 10), (16, 20), (18, 25), (32, 30), (9, 7)];
        // Only the map: the header and the strip have their own colours.
        let width = self.stage.canvas.width() as usize;
        let map = &self.stage.canvas.pixels[width * 33..width * 154];
        let seen = |ink| map.contains(&rgb(ink));
        pairs
            .iter()
            .filter(|&&(fresh, old)| seen(fresh) || seen(old))
            .count()
    }

    fn save(&self, name: &str) {
        // For a look at them after the tests.
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("aprender");
        fs::create_dir_all(&folder).unwrap();
        self.stage.canvas.save_png(&folder.join(name)).unwrap();
    }
}

fn lock_is_free(file: &File) -> bool {
    match file.try_lock() {
        Ok(()) => {
            file.unlock().unwrap();
            true
        }
        Err(TryLockError::WouldBlock) => false,
        Err(TryLockError::Error(error)) => panic!("{error}"),
    }
}

fn wait(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "waiting for {what}"
        );
        sleep(Duration::from_millis(20));
    }
}

#[test]
fn circuits_with_crossings_and_evaluation_circuits_are_refused() {
    let project = Project::new("refused");
    for name in ["ocho.json", "ocho_puente.json"] {
        let circuit = project.shipped(name);
        assert_eq!(circuit.refusal(), Some(CROSSING_REFUSAL), "{name}");
        let error = LearnScreen::new(&project.0, project.options(circuit)).err();
        assert_eq!(error.as_deref(), Some(CROSSING_REFUSAL));
    }
    assert_eq!(
        Circuit::from_choice(&project.0, "eval:1").err().as_deref(),
        Some(EVAL_REFUSAL)
    );
    assert_eq!(
        Circuit::from_seed(1_000_003).err().as_deref(),
        Some(EVAL_REFUSAL)
    );
    // Exported to a file and renamed, an evaluation circuit is still one.
    let mut spec = TrackSpec::from_seed(1_000_000).unwrap();
    spec.name = "Mío".to_owned();
    let file = project.0.root.join("mio.json");
    spec.save(&file).unwrap();
    let circuit = Circuit::from_choice(&project.0, "mio.json").unwrap();
    assert_eq!(circuit.refusal(), Some(EVAL_REFUSAL));
    assert!(!project.0.pilots().exists());
}

#[test]
fn every_way_of_naming_a_circuit_gives_one_that_can_be_learned() {
    let project = Project::new("choices");
    project
        .harbor()
        .spec
        .save(&project.0.root.join("copia.json"))
        .unwrap();
    for choice in ["harbor", "canyon", "plateau", "1234", "file:copia.json"] {
        let circuit = Circuit::from_choice(&project.0, choice).unwrap();
        assert_eq!(circuit.refusal(), None, "{choice}");
        kart_core::trackfile::build_track(&circuit.spec).expect(choice);
    }
}

#[test]
fn a_training_leaves_everything_in_pilots_and_nothing_in_runs() {
    let project = Project::new("runs");
    // A run of the user: the one the menu uses must still be it afterwards.
    let own = project.0.runs().join("2026-01-01_0000_mio");
    fs::create_dir_all(own.join("checkpoints")).unwrap();
    fs::write(own.join("config.yaml"), "name: mio\n").unwrap();
    fs::copy(golden(), own.join("checkpoints/model_000000000.json")).unwrap();
    fs::copy(golden(), own.join("best_model.json")).unwrap();
    let list = || {
        fs::read_dir(project.0.runs())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect::<Vec<_>>()
    };
    let (before, default) = (list(), rival::generalist(&project.0));
    assert_eq!(default, Some(RunPaths { root: own }));

    let circuit = project.harbor();
    let folder = pilots::folder(&project.0, &circuit.track);
    let screen = LearnScreen::new(&project.0, project.options(circuit)).unwrap();
    let mut probe = Probe::new(screen, false);
    probe.stage.frames(1);

    assert_eq!(probe.screen.borrow().attempts().len(), 3);
    assert_eq!(list(), before);
    assert_eq!(rival::generalist(&project.0), default);
    assert!(!project.0.records().exists() && !project.0.logs().exists());
    assert!(folder.join("circuito.json").exists());
    let recipe = TrainConfig::load(&folder.join("aprende.yaml")).unwrap();
    assert_eq!((recipe.name.as_str(), recipe.seed), ("aprende", 2));
    assert_eq!((recipe.n_envs, recipe.total_steps), (32, 16_000));
    assert_eq!(recipe.checkpoint_at, [0, 8_000, 16_000]);
    assert_eq!((recipe.ppo.n_steps, recipe.ppo.batch_size), (256, 2048));
    // It learns to drift, and nothing it is paid for can be had by going in circles.
    let env = recipe.env_config().unwrap().0;
    assert!(env.drift && env.lap_bonus == 0.0 && env.par_speed > 0.0);
    assert!(env.stuck_penalty >= env.off_track_penalty);
    // First on any track, then on this one.
    let stage = &recipe.curriculum[0];
    assert_eq!((stage.from_steps, recipe.ppo.settle_from), (6_400, 6_400));
    assert!(env.practice == 1.0 && stage.practice.unwrap() < 0.5);
    assert_eq!(recipe.eval_laps, 3);
    // No stop or lock file is left behind.
    let left: Vec<String> = fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("parar"))
        .collect();
    assert_eq!(left, Vec::<String>::new());

    // A model this young fails; trying again is another training, not the same one.
    probe.stage.frames(400);
    assert_eq!(probe.phase(), Phase::Over { learned: false });
    probe.save("fallo.png");
    probe.stage.press(Key::Enter);
    probe.stage.frames(1);
    let recipe = TrainConfig::load(&folder.join("aprende.yaml")).unwrap();
    assert_eq!(recipe.seed, 9);
}

#[test]
fn the_stretches_driven_drifting_are_told_apart() {
    let attempt = |drifting: &[bool]| Attempt {
        steps: 0,
        path: drifting
            .iter()
            .map(|&drifting| Point {
                s: 0.0,
                lateral: 0.0,
                distance: 0.0,
                drifting,
            })
            .collect(),
        outcome: Outcome::Lap(60.0),
        reached: 1.0,
    };
    let (on, off) = (true, false);
    assert_eq!(attempt(&[off, off]).drifts(), []);
    assert_eq!(
        attempt(&[on, on, off, on, off, off, on]).drifts(),
        [0..2, 3..4, 6..7]
    );
}

#[test]
fn the_specialist_is_the_same_with_any_number_of_threads() {
    let project = Project::new("threads");
    let circuit = project.harbor();
    let model = |threads| {
        let plan = Plan {
            program: Path::new(PROGRAM),
            total_steps: 16_000,
            threads: Some(threads),
        };
        let mut trainer = Trainer::start(&project.0, &circuit, &plan).unwrap();
        assert!(trainer.wait(Duration::from_secs(120)));
        let run = trainer.run().unwrap();
        let bytes = fs::read(run.best_model()).unwrap();
        // Out of the way, so that the next one has the same seed.
        fs::remove_dir_all(run.root).unwrap();
        bytes
    };
    assert_eq!(model(2), model(4));
}

#[test]
fn leaving_halfway_leaves_no_trainer_alive() {
    let project = Project::new("leave");
    for close_window in [false, true] {
        let mut options = project.options(project.harbor());
        options.total_steps = 50_000_000;
        let screen = LearnScreen::new(&project.0, options).unwrap();
        let mut probe = Probe::new(screen, true);
        let path = probe.screen.borrow().trainer_lock().unwrap();
        wait("the trainer to start", || path.exists());
        let lock = File::open(&path).unwrap();
        wait("the trainer to hold its lock", || !lock_is_free(&lock));
        if close_window {
            probe.stage.request_quit();
            drop(probe.stage);
            drop(probe.screen);
        } else {
            // Esc asks first, and «Seguir» goes on training.
            probe.stage.press(Key::Escape);
            probe.stage.press(Key::Enter);
            assert!(!probe.stage.is_over() && !lock_is_free(&lock));
            probe.stage.press(Key::Escape);
            probe.stage.press(Key::Right);
            probe.stage.press(Key::Enter);
            assert!(probe.stage.is_over());
        }
        // By now it is dead. On Linux, a `git` it was starting has the lock too until it is
        // under way; a trainer still alive would keep it for much longer than this waits.
        wait("the trainer to be gone", || lock_is_free(&lock));
    }
}

#[test]
fn a_trainer_whose_parent_is_gone_ends_by_itself() {
    let project = Project::new("orphan");
    let config = project.0.root.join("largo.yaml");
    fs::write(
        &config,
        "name: largo\ntotal_steps: 50000000\neval_tracks: []\nenv: {track: harbor}\n",
    )
    .unwrap();
    let mut child = Command::new(PROGRAM)
        .args([
            "train",
            "largo.yaml",
            "--runs-dir",
            "runs",
            "--die-with-parent",
            "--threads",
            "2",
        ])
        .current_dir(&project.0.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    wait("the run to start", || project.0.runs().is_dir());
    drop(child.stdin.take());
    wait("the trainer to end", || child.try_wait().unwrap().is_some());
}

#[test]
fn it_does_not_start_beside_a_training_of_the_menu() {
    let project = Project::new("busy");
    let config = project.0.root.join("largo.yaml");
    fs::write(
        &config,
        "name: largo\ntotal_steps: 3000000\nlow_priority: false\neval_tracks: []\n\
         env: {track: harbor}\n",
    )
    .unwrap();
    let folders = Folders::in_root(&project.0.root);
    let mut job =
        TrainingJob::start(Path::new(PROGRAM), &config, &folders, SystemTime::now()).unwrap();
    // Not through `adopt`: it forgets a job whose trainer has not taken its lock yet.
    let lock = job.stop_path().with_extension("lock");
    wait("the trainer to hold its lock", || {
        File::open(&lock).is_ok_and(|file| !lock_is_free(&file))
    });
    let error = LearnScreen::new(&project.0, project.options(project.harbor())).err();
    job.request_stop(SystemTime::now());
    wait("the trainer to stop", || !job.running());
    assert_eq!(error.as_deref(), Some(BUSY));
}

#[test]
fn a_trainer_that_fails_says_why() {
    let project = Project::new("fails");
    let mut options = project.options(project.harbor());
    options.threads = Some(0); // not a number of threads the trainer takes
    let screen = LearnScreen::new(&project.0, options).unwrap();
    let mut probe = Probe::new(screen, false);
    probe.stage.frames(1);
    assert_eq!(probe.phase(), Phase::Failed);
    let said = probe.screen.borrow().error().join(" ");
    assert!(said.contains("threads"), "{said}");
    probe.save("error.png");
    probe.stage.press(Key::Escape);
    assert!(probe.stage.is_over());
}

#[test]
fn a_circuit_it_knows_shows_how_it_learned_it() {
    let project = Project::new("known");
    let circuit = project.plateau();
    let run = project.record_specialist(&circuit);
    assert_eq!(
        pilots::specialist(&project.0, &circuit.track),
        Some(run.clone())
    );
    let screen = LearnScreen::new(&project.0, project.options(circuit)).unwrap();
    let mut probe = Probe::new(screen, false);
    probe.stage.frames(1);
    assert_eq!(probe.phase(), Phase::Known);
    probe.save("ya-sabe.png");

    // «Ver cómo aprendió»: every attempt in turn, and no training.
    probe.stage.press(Key::Enter);
    assert!(probe.screen.borrow().trainer_lock().is_none());
    assert_eq!(probe.screen.borrow().attempts().len(), 5);
    probe.stage.frames(3 * 72 + 30);
    assert_eq!(probe.screen.borrow().shown(), 3);
    assert_eq!(probe.phase(), Phase::Learning);
    assert!(probe.tones() >= 3, "{} colours", probe.tones());
    probe.save("aprendiendo.png");

    probe.stage.frames(2 * 72 + 60);
    assert_eq!(probe.phase(), Phase::Over { learned: true });
    assert!(probe.tones() >= 3, "{} colours", probe.tones());
    probe.save("aprendido.png");

    probe.stage.press(Key::Char('r'));
    assert_eq!(probe.phase(), Phase::Learning);
    assert_eq!(probe.screen.borrow().shown(), 0);
    probe.stage.press(Key::Enter); // skip
    assert_eq!(probe.phase(), Phase::Over { learned: true });

    // «Correr contra él»: the options of the race, and leaving them comes back here.
    probe.stage.press(Key::Char('c'));
    assert_eq!(probe.stage.depth(), 2);
    probe.stage.frames(30);
    probe.save("correr-contra-el.png");
    probe.stage.press(Key::Escape);
    assert_eq!(probe.stage.depth(), 1);
    // The race itself, which comes back here too.
    probe.stage.press(Key::Char('c'));
    probe.stage.press(Key::Enter);
    probe.stage.frames(2);
    assert_eq!(probe.stage.depth(), 3);
    probe.stage.frames(60);
    probe.save("carrera.png");
    // It asks first, and the last line leaves.
    for key in [Key::Escape, Key::Up, Key::Enter] {
        probe.stage.press(key);
    }
    probe.stage.frames(1);
    assert_eq!(probe.stage.depth(), 1);
    assert_eq!(probe.phase(), Phase::Over { learned: true });
}

#[test]
fn the_specialist_is_the_rival_where_the_usual_ai_does_not_drive() {
    let project = Project::new("rival");
    let circuit = project.plateau();
    let usual = RunPaths {
        root: project.0.runs().join("2026-01-01_0000_ai"),
    };
    fs::create_dir_all(usual.checkpoints()).unwrap();
    fs::write(usual.config(), "name: ai\nenv: {track: plateau}\n").unwrap();
    let untrained = SavedPolicy {
        steps: 0,
        policy: Policy::new(18, 2, &[], 0.0, &mut Rng::new(0)),
        reward_scale: None,
    };
    untrained.save(&usual.checkpoint(0)).unwrap();
    untrained.save(&usual.best_model()).unwrap();

    let on = |track: &Arc<Track>| rival::opponent(&project.0, track, usual.clone());
    let (run, notice) = on(&circuit.track);
    assert_eq!(run, usual);
    assert!(notice.unwrap().contains("enséñale en Entrenar"));
    assert!(rival::find(&project.0, &circuit.track, Some(&usual)).is_none());

    let learned = project.record_specialist(&circuit);
    let (run, notice) = on(&circuit.track);
    assert_eq!(run, learned);
    assert_eq!(notice, Some("Rival: especialista de este circuito"));
    let (run, laps) = rival::find(&project.0, &circuit.track, Some(&usual)).unwrap();
    assert!(run == learned && laps.best().lap_time > 10.0);
    // On another circuit it is not a rival.
    assert_eq!(on(&project.harbor().track).0, usual);

    // Without any other, the last that learned a circuit is the usual one.
    assert_eq!(rival::usual(&project.0), Some(usual.clone()));
    fs::rename(project.0.runs(), project.0.root.join("otros")).unwrap();
    assert_eq!(rival::usual(&project.0), Some(learned));
    fs::rename(project.0.root.join("otros"), project.0.runs()).unwrap();

    // One that knows the circuit races without a word.
    let good = SavedPolicy::load(&golden()).unwrap();
    good.save(&usual.best_model()).unwrap();
    assert_eq!(on(&circuit.track), (usual.clone(), None));
}

#[test]
fn it_is_opened_from_the_training_page_and_comes_back_to_it() {
    let project = Project::new("menu");
    let circuit = project.plateau();
    project.record_specialist(&circuit);
    let options = MenuOptions {
        open: Some("entrenar".to_owned()),
        backdrop: false,
        trainer: PROGRAM.into(),
        ..MenuOptions::default()
    };
    let mut stage = Stage::new(Box::new(MenuScreen::new(project.0.clone(), options)), false);
    stage.press(Key::Enter); // «Aprender un circuito», the first row
    stage.press(Key::Right);
    stage.press(Key::Right); // Puerto, Cañón, Meseta
    stage.press(Key::Enter);
    stage.frames(2);
    assert_eq!(stage.depth(), 2);
    let settings = fs::read_to_string(project.0.settings()).unwrap();
    assert!(settings.contains("plateau"), "{settings}");
    // It knows it: nothing is trained, and Esc leads to the page it was opened from.
    stage.press(Key::Escape);
    assert_eq!(stage.depth(), 1);
    // The list, the main list, and twice to leave.
    for _ in 0..3 {
        stage.press(Key::Escape);
    }
    assert_eq!(stage.depth(), 1);
    stage.press(Key::Escape);
    assert!(stage.is_over());
}

#[test]
fn watching_it_drive_opens_the_viewer_on_top_and_esc_comes_back() {
    let project = Project::new("watch");
    let circuit = project.plateau();
    project.record_specialist(&circuit);
    let screen = LearnScreen::new(&project.0, project.options(circuit)).unwrap();
    let mut probe = Probe::new(screen, false);
    probe.stage.press(Key::Enter);
    probe.stage.press(Key::Enter);
    probe.stage.press(Key::Enter);
    assert_eq!(probe.stage.depth(), 2);
    probe.stage.press(Key::Escape);
    assert_eq!(probe.stage.depth(), 1);
    assert_eq!(probe.phase(), Phase::Over { learned: true });
    probe.stage.press(Key::Escape);
    assert!(probe.stage.is_over());
}

/// With the light and the camera that the player has chosen, as everywhere else.
#[test]
fn watching_it_drive_follows_the_settings() {
    let project = Project::new("watch-settings");
    let circuit = project.plateau();
    let run = project.record_specialist(&circuit);
    let chosen = r#"{"light": "night", "camera": "top", "tempo": "normal"}"#;
    fs::write(project.0.settings(), chosen).unwrap();
    let viewer = ViewerScreen::new(ViewerOptions {
        mode: Some(Mode::Watch),
        embedded: true,
        camera: Some(CameraKind::Top),
        variant: Variant::Night,
        ..ViewerOptions::new(run, Arc::clone(&circuit.track))
    });
    let mut wanted = Stage::new(Box::new(viewer.unwrap()), false);
    wanted.frames(40);

    let screen = LearnScreen::new(&project.0, project.options(circuit)).unwrap();
    let mut probe = Probe::new(screen, false);
    probe.stage.press(Key::Enter);
    probe.stage.press(Key::Enter);
    probe.stage.event(&Event::KeyDown(Key::Enter));
    assert_eq!(probe.stage.depth(), 2);
    probe.stage.frames(40);
    assert!(probe.stage.canvas.pixels == wanted.canvas.pixels);
}

#[test]
fn the_buttons_of_the_known_circuit_work_with_the_mouse() {
    let project = Project::new("mouse");
    let circuit = project.plateau();
    project.record_specialist(&circuit);
    let screen = LearnScreen::new(&project.0, project.options(circuit)).unwrap();
    let mut probe = Probe::new(screen, false);
    probe.stage.frames(1);
    probe.stage.click((160, 109)); // «Cancelar», the third button
    assert!(probe.stage.is_over());
}
