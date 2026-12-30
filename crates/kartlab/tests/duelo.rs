//! The duel on screen: an AI that learns while the player races against it. One test trains for
//! real, a few seconds; the others race against generations made by hand.

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use kart_core::autopilot::Autopilot;
use kart_core::kart::KartParams;
use kart_core::timetrial::{Record, Sample, Signature};
use kart_core::tracksets::resolve_track;
use kart_render::surface::Surface;
use kart_train::policy::SavedPolicy;
use kart_train::run::RunPaths;
use kartlab::app::{Activity, Context, Event, Key, Stage};
use kartlab::paths::Paths;
use kartlab::play::drivers::Version;
use kartlab::play::duel::{Duel, DuelOptions, Generation, LIVES, Ladder, mark_file, try_out};
use kartlab::play::pilots::{Circuit, duel_folder};
use kartlab::play::session::State;
use kartlab::screens::drive::{DriveOptions, DriveScreen};
use kartlab::sound::Cue;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("kartlab-duel-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn paths(&self) -> Paths {
        Paths::new(&self.0)
    }

    fn harbor(&self) -> Circuit {
        Circuit::from_choice(&self.paths(), "harbor").unwrap()
    }

    /// A duel on harbor with the real trainer.
    fn options(&self, total_steps: u64) -> DuelOptions {
        DuelOptions {
            total_steps,
            threads: Some(2),
            ..DuelOptions::new(self.harbor(), env!("CARGO_BIN_EXE_kartlab").into())
        }
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The linear policy of `policy.json` at a speed it can hold: 67 s a lap in harbor.
fn able() -> SavedPolicy {
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/policy.json");
    let mut saved = SavedPolicy::load(&golden).unwrap();
    *saved.policy.actor.params.last_mut().unwrap() = 2.4;
    saved
}

/// Two beginners and two generations: one of 67 s and the same drive in 40 s, which the
/// autopilot cannot match.
fn ladder() -> Ladder {
    let track = resolve_track("harbor").unwrap();
    let config = Default::default();
    let mut ladder = Ladder::default();
    for (steps, side, steer) in [(0, 2.0, 0.3), (16_000, -2.0, -0.2)] {
        let mut policy = able();
        policy.policy.actor.params.fill(0.0);
        let end = policy.policy.actor.params.len();
        policy.policy.actor.params[end - 2..].copy_from_slice(&[steer, 0.8]);
        let version = Version {
            steps,
            ..Version::new(policy)
        };
        ladder.offer(try_out(version, &track, &config, side).expect("it leaves the road"));
    }
    let able = Version {
        steps: 150_000,
        ..Version::new(able())
    };
    let slow = try_out(able, &track, &config, 0.0).expect("it laps harbor");
    let pace = 40.0 / slow.lap_time();
    let hurried = |sample: &Sample| Sample {
        t: sample.t * pace,
        ..*sample
    };
    let samples: Vec<Sample> = slow.drive.samples().iter().map(hurried).collect();
    let fast = Generation {
        steps: 400_000,
        drive: Record::from_samples(40.0, &samples, Signature::of(&track)),
        ..slow.clone()
    };
    ladder.offer(slow);
    ladder.offer(fast);
    ladder.complete = true;
    assert_eq!((ladder.beginners.len(), ladder.count()), (2, 3));
    ladder
}

/// The screen stays reachable while the stage owns it.
struct Shared(Rc<RefCell<DriveScreen>>);

impl Activity for Shared {
    fn opened(&mut self, ctx: &mut Context) {
        self.0.borrow_mut().opened(ctx);
    }
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        self.0.borrow_mut().event(event, ctx);
    }
    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        self.0.borrow_mut().frame(canvas, ctx);
    }
}

struct Race {
    stage: Stage,
    screen: Rc<RefCell<DriveScreen>>,
    pilot: Autopilot,
}

impl Race {
    fn new(folder: &Folder, duel: Duel, change: impl FnOnce(&mut DriveOptions)) -> Self {
        let track = resolve_track("harbor").unwrap();
        let pilot = Autopilot::new(&track, &KartParams::default());
        let mut options = DriveOptions::new(track);
        change(&mut options);
        let screen = DriveScreen::with_duel(&folder.paths(), options, duel);
        let screen = Rc::new(RefCell::new(screen));
        Self {
            stage: Stage::new(Box::new(Shared(screen.clone())), false),
            screen,
            pilot,
        }
    }

    fn against(folder: &Folder, change: impl FnOnce(&mut DriveOptions)) -> Self {
        let mark = mark_file(&folder.paths(), &folder.harbor().track);
        Self::new(folder, Duel::against(ladder(), mark), change)
    }

    /// Frames with the keys that the autopilot would press, until `done`.
    fn drive_until(&mut self, done: impl Fn(&DriveScreen) -> bool) {
        for _ in 0..60 * 300 {
            if done(&self.screen.borrow()) {
                return;
            }
            let (steer, throttle) = self.pilot.act(self.screen.borrow().racer());
            let keys = [
                (Key::Left, steer > 0.12),
                (Key::Right, steer < -0.12),
                (Key::Up, throttle > 0.2),
                (Key::Down, throttle < -0.4),
            ];
            for (key, down) in keys {
                if down != self.stage.ctx.input.is_down(key) {
                    self.stage.event(&if down {
                        Event::KeyDown(key)
                    } else {
                        Event::KeyUp(key)
                    });
                }
            }
            self.stage.frames(1);
        }
        panic!("it never happened");
    }

    fn keep(&self, name: &str) {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/pictures");
        fs::create_dir_all(&folder).unwrap();
        let picture = self.stage.canvas.magnified(4);
        picture
            .save_png(&folder.join(format!("{name}.png")))
            .unwrap();
    }

    fn message(&self) -> String {
        let screen = self.screen.borrow();
        screen.message().unwrap_or_default().to_owned()
    }

    /// Generations beaten, lives left.
    fn score(&self) -> (u32, u32) {
        let screen = self.screen.borrow();
        let duel = screen.duel().unwrap();
        (duel.beaten, duel.lives)
    }
}

fn finished(screen: &DriveScreen) -> bool {
    let session = screen.session().unwrap();
    session.state() == State::Finished && session.results_age() > 1.0
}

#[test]
fn a_duel_goes_from_the_beginners_to_the_generation_that_stops_the_player() {
    let folder = Folder::new("whole");
    let mark = mark_file(&folder.paths(), &folder.harbor().track);
    let mut race = Race::against(&folder, |_| {});
    race.stage.frames(100);
    race.keep("duel_countdown");
    race.drive_until(|screen| screen.racer().lap_time() > 8.0);
    race.keep("duel_beginners");
    assert!(race.screen.borrow().rival_ghost().is_none());

    race.drive_until(|screen| screen.racer().laps() == 1);
    assert_eq!(race.score(), (1, LIVES));
    assert!(
        race.message()
            .starts_with("Generación 2: 2,8 h de práctica")
    );
    assert!(mark.exists(), "kept at once, in case the player leaves");
    race.drive_until(|screen| screen.racer().lap_time() > 10.0);
    race.keep("duel_generation");
    let label = |race: &Race| {
        let screen = race.screen.borrow();
        let ghost = screen.rival_ghost().expect("it is on the road");
        ghost.label.clone().unwrap_or_default()
    };
    assert_eq!(label(&race), "Gen 2");

    race.drive_until(|screen| screen.racer().laps() == 2);
    assert_eq!(race.score(), (2, LIVES));
    // The next one is out of reach: three laps, three lives.
    race.drive_until(|screen| screen.racer().laps() == 3);
    assert_eq!(
        (race.score(), race.message().as_str()),
        ((2, LIVES - 1), "2 vidas")
    );
    race.drive_until(finished);
    assert_eq!(race.score(), (2, 0));
    assert_eq!(race.screen.borrow().racer().laps(), 5);
    race.keep("duel_results");
    assert_eq!(fs::read_to_string(&mark).unwrap().trim(), r#"{"beaten":2}"#);
    assert!(!folder.paths().records().exists() && !duel_folder_exists(&folder));

    let heard: Vec<Cue> = race.stage.ctx.sound.heard[4..]
        .iter()
        .copied()
        .filter(|cue| matches!(cue, Cue::Lap | Cue::LastLap | Cue::Record | Cue::Finish))
        .collect();
    let lost = Cue::LastLap;
    assert_eq!(heard, [Cue::Record, Cue::Record, lost, lost, Cue::Finish]);

    // Again, from the first one.
    race.stage.press(Key::Enter);
    race.stage.frames(1);
    assert_eq!(race.score(), (0, LIVES));
    assert_eq!(race.screen.borrow().duel().unwrap().mark, 2);
}

fn duel_folder_exists(folder: &Folder) -> bool {
    duel_folder(&folder.paths(), &folder.harbor().track).exists()
}

#[test]
fn the_beginners_leave_their_mark_on_the_ground() {
    // The start of the second lap, where nobody but the same generation is on the road.
    let folder = Folder::new("marks");
    let pictures = |ladder: Ladder| -> Vec<Vec<u32>> {
        let duel = Duel::against(ladder, folder.0.join("duelo.json"));
        let mut race = Race::new(&folder, duel, |_| {});
        let moment = |race: &mut Race, time: f64| {
            race.drive_until(|screen| {
                screen.racer().laps() == 1 && screen.racer().lap_time() > time
            });
            race.stage.canvas.pixels.clone()
        };
        let times = (0..16).map(|k| f64::from(k) * 0.5);
        times.map(|time| moment(&mut race, time)).collect()
    };
    let with = ladder();
    let mut without = with.clone();
    without.beginners.clear();
    assert_ne!(pictures(with), pictures(without));
}

#[test]
fn what_a_duel_has_no_use_for_does_nothing() {
    let folder = Folder::new("keys");
    let mut race = Race::against(&folder, |options| options.time_trial = true);
    race.stage.frames(1);
    assert!(
        race.screen.borrow().trial().is_none(),
        "no record is at stake"
    );
    let track = race.screen.borrow().racer().track.name.clone();
    for key in ['1', '2', '3', 'e', 'n', 'k', 'f', 'i', 'r'] {
        race.stage.press(Key::Char(key));
        race.stage.frames(1);
        let screen = race.screen.borrow();
        assert_eq!(screen.racer().track.name, track, "{key}");
        assert!(screen.trial().is_none() && screen.duel().is_some(), "{key}");
    }
    race.stage.press(Key::Tab);
    assert!(!race.screen.borrow().autopilot_on());
    let steps = race.screen.borrow().session().unwrap().frame;
    assert!(steps > 9, "R does not start again");
    race.stage.press(Key::Char('h'));
    race.stage.frames(1);
    race.keep("duel_help");
    race.stage.press(Key::Escape);
    race.stage.press(Key::Escape);
    race.keep("duel_pause");
    assert!(race.screen.borrow().paused());
}

#[test]
fn the_autopilot_leaves_no_mark_and_the_view_from_above_has_the_same() {
    let folder = Folder::new("autopilot");
    let mut race = Race::against(&folder, |options| {
        options.autopilot = true;
        options.from_above = true;
    });
    race.drive_until(|screen| screen.racer().lap_time() > 8.0);
    race.keep("duel_above");
    race.drive_until(finished);
    race.keep("duel_above_results");
    assert_eq!(race.score(), (2, 0));
    assert!(!mark_file(&folder.paths(), &folder.harbor().track).exists());
}

#[test]
fn the_ai_learns_for_real_and_the_best_there_was_comes_last() {
    let folder = Folder::new("real");
    let paths = folder.paths();
    let run = RunPaths {
        root: paths.runs().join("2026-01-01_0000_mia"),
    };
    fs::create_dir_all(&run.root).unwrap();
    fs::write(run.config(), "name: mia\n").unwrap();
    able().save(&run.best_model()).unwrap();
    let list = |folder: &Path| {
        let files = fs::read_dir(folder).unwrap();
        let mut names: Vec<_> = files.map(|file| file.unwrap().path()).collect();
        names.sort();
        names
    };
    let before = list(&paths.runs());

    let learn = || {
        let options = DuelOptions {
            veteran: Some(run.clone()),
            ..folder.options(16_000)
        };
        let mut duel = Duel::start(&paths, &options).unwrap();
        assert!(duel.learning() && duel_folder_exists(&folder));
        duel.wait();
        duel
    };
    let duel = learn();
    assert_eq!(duel.problem, None);
    assert!(!duel.learning() && duel.ladder.complete && duel.learned == 16_000);
    // So young it only knows how to leave the road.
    let steps: Vec<u64> = duel.ladder.beginners.iter().map(|g| g.steps).collect();
    assert_eq!(steps, [0, 16_000]);
    let [veteran] = duel.ladder.rungs.as_slice() else {
        panic!("{:?}", duel.ladder.rungs.len())
    };
    assert!(veteran.veteran && (veteran.lap_time() - 66.67).abs() < 0.01);

    // The same circuit gives the same generations.
    let again = learn();
    let wrecks = |duel: &Duel| -> Vec<(f64, f64)> {
        duel.ladder
            .beginners
            .iter()
            .map(Generation::wreck)
            .collect()
    };
    assert_eq!(wrecks(&duel), wrecks(&again));

    // Nothing is left of it, and nothing of the user has been touched.
    assert!(!duel_folder_exists(&folder));
    assert_eq!(list(&paths.runs()), before);
    assert!(!paths.records().exists() && !paths.logs().exists());
}

#[test]
fn with_a_window_the_race_goes_on_while_it_learns() {
    let folder = Folder::new("window");
    let duel = Duel::start(&folder.paths(), &folder.options(250_000)).unwrap();
    let mut race = Race::new(&folder, duel, |options| options.autopilot = true);
    race.stage = Stage::new(Box::new(Shared(race.screen.clone())), true);
    let learned = |race: &Race| {
        let screen = race.screen.borrow();
        let duel = screen.duel().unwrap();
        (duel.learned, duel.learning())
    };
    // What the panel says of it goes up while the kart moves.
    let mut seen = Vec::new();
    let mut last_seen = std::time::Instant::now();
    while learned(&race).1 {
        race.stage.frames(1);
        let (steps, learning) = learned(&race);
        if learning && steps > 0 && seen.last() != Some(&steps) {
            seen.push(steps);
            last_seen = std::time::Instant::now();
            race.keep("duel_learning");
        }
        // However slow the computer is, it goes on.
        assert!(last_seen.elapsed().as_secs() < 100, "stuck: {seen:?}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(seen.len() >= 3 && seen.is_sorted(), "{seen:?}");
    let screen = race.screen.borrow();
    assert!(screen.racer().progress.distance > 20.0);
    let duel = screen.duel().unwrap();
    assert!(duel.ladder.complete && duel.problem.is_none());
    assert!(!duel.ladder.beginners.is_empty());
}

#[test]
fn leaving_ends_the_training_at_once() {
    let folder = Folder::new("leave");
    let duel = Duel::start(&folder.paths(), &folder.options(50_000_000)).unwrap();
    assert!(duel_folder_exists(&folder));
    let start = std::time::Instant::now();
    drop(duel);
    assert!(start.elapsed().as_secs() < 10);
    assert!(!duel_folder_exists(&folder));
}
