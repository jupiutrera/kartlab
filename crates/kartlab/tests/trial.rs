//! Against the clock and against the AI: its ghost, the medals, the map of what is lost and what
//! all of it sounds like.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::kart::KartParams;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::surface::Surface;
use kart_train::policy::SavedPolicy;
use kart_train::run::RunPaths;
use kartlab::app::{Activity, Context, Event, Key, Stage};
use kartlab::paths::Paths;
use kartlab::play::rival::Medal;
use kartlab::play::session::State;
use kartlab::screens::drive::{DriveOptions, DriveScreen};
use kartlab::sound::{Cue, Ride};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("kartlab-trial-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// The files of the records, without the folder of the goals.
    fn record_files(&self) -> Vec<PathBuf> {
        let files = std::fs::read_dir(self.0.join("records"))
            .into_iter()
            .flatten();
        let files = files.map(|file| file.unwrap().path());
        files.filter(|file| file.is_file()).collect()
    }

    fn records(&self) -> usize {
        self.record_files().len()
    }

    fn record(&self) -> Vec<u8> {
        std::fs::read(&self.record_files()[0]).unwrap()
    }

    /// A run whose AI follows the road; `cruise` is how fast (2.4 laps harbor in 66.67 s).
    fn run(&self, cruise: f32) -> RunPaths {
        let root = self
            .0
            .join("runs")
            .join(format!("2026-01-01_0000_{cruise}"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.yaml"), "name: x\n").unwrap();
        let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/policy.json");
        let mut saved = SavedPolicy::load(&golden).unwrap();
        *saved.policy.actor.params.last_mut().unwrap() = cruise;
        saved.save(&root.join("best_model.json")).unwrap();
        RunPaths { root }
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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

struct Trial {
    stage: Stage,
    screen: Rc<RefCell<DriveScreen>>,
    pilot: Autopilot,
}

fn harbor() -> Arc<Track> {
    resolve_track("harbor").unwrap()
}

impl Trial {
    fn new(folder: &Folder, rival: Option<RunPaths>, from_above: bool) -> Self {
        let mut options = DriveOptions::new(harbor());
        options.time_trial = true;
        options.rival = rival;
        options.from_above = from_above;
        let screen = DriveScreen::new(&Paths::new(&folder.0), options);
        let screen = Rc::new(RefCell::new(screen));
        Self {
            stage: Stage::new(Box::new(Shared(screen.clone())), false),
            pilot: Autopilot::new(&harbor(), &KartParams::default()),
            screen,
        }
    }

    /// One frame with the keys that the autopilot would press.
    fn drive(&mut self) {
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

    fn drive_until(&mut self, done: impl Fn(&DriveScreen) -> bool) {
        for _ in 0..60 * 300 {
            if done(&self.screen.borrow()) {
                return;
            }
            self.drive();
        }
        panic!("it never happened");
    }

    fn keep(&self, name: &str) {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/pictures");
        std::fs::create_dir_all(&folder).unwrap();
        let picture = self.stage.canvas.magnified(4);
        picture
            .save_png(&folder.join(format!("{name}.png")))
            .unwrap();
    }

    fn message(&self) -> String {
        self.screen
            .borrow()
            .message()
            .unwrap_or_default()
            .to_owned()
    }
}

/// It drives faster than the autopilot, and drifts.
fn ai_of_the_game() -> RunPaths {
    RunPaths {
        root: Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/ia/de-serie"),
    }
}

fn finished(screen: &DriveScreen) -> bool {
    let session = screen.session().unwrap();
    session.state() == State::Finished && session.results_age() > 1.0
}

#[test]
fn the_ai_sets_the_medals_and_its_ghost_races_beside_the_record() {
    let folder = Folder::new("medals");
    let run = folder.run(2.0);
    let mut trial = Trial::new(&folder, Some(run), false);
    let ai = trial
        .screen
        .borrow()
        .rival()
        .expect("it knows harbor")
        .best()
        .lap_time;
    assert!((ai - 79.0).abs() < 0.01, "{ai}");
    trial.drive_until(|screen| screen.racer().lap_time() > 1.0);
    {
        // It starts from standstill too: a second after the start it is still beside the player.
        let screen = trial.screen.borrow();
        let ghost = screen.rival_ghost().expect("the AI is on the road").kart;
        let mine = screen.racer().kart;
        let gap = (ghost.x - mine.x).hypot(ghost.y - mine.y);
        assert!((1.0..5.0).contains(&gap), "{gap}");
    }
    trial.keep("trial_start");
    trial.drive_until(|screen| screen.racer().lap_time() > 6.0);
    {
        let screen = trial.screen.borrow();
        assert!(screen.ghost().is_none(), "there is no record yet");
        let ghost = screen.rival_ghost().expect("the AI is on the road");
        assert_eq!(ghost.label.as_deref().unwrap_or("IA"), "IA");
    }
    assert_eq!(folder.records(), 0, "the AI never writes a record");
    trial.keep("trial_first_lap");

    trial.drive_until(|screen| screen.racer().laps() == 1);
    trial.stage.frames(30);
    trial.keep("trial_medal");
    // The pilot of these tests keeps to the road, and this AI never drifts.
    assert_eq!(
        trial.message(),
        "Primer récord 0:45,85, sin hierba",
        "a goal is said once"
    );
    let goals = [("Oro", true), ("Sin hierba", true)];
    assert_eq!(trial.screen.borrow().goals(), goals);
    let record = trial
        .screen
        .borrow()
        .trial()
        .unwrap()
        .record
        .as_ref()
        .unwrap()
        .lap_time;
    assert_eq!(Medal::of(record, ai), Some(Medal::Gold), "{record}");
    trial.drive_until(|screen| screen.racer().laps() == 1 && screen.racer().lap_time() > 8.0);
    {
        let screen = trial.screen.borrow();
        let (mine, theirs) = (screen.ghost().unwrap(), screen.rival_ghost().unwrap());
        assert_ne!(mine.ramp, theirs.ramp);
        assert!(mine.ghost && theirs.ghost);
    }
    trial.keep("trial_two_ghosts");
    trial.stage.press(Key::Char('i'));
    assert!(trial.screen.borrow().rival_ghost().is_none());
    assert_eq!(trial.message(), "Fantasma de la IA: No");
    trial.stage.press(Key::Char('i'));
    assert!(trial.screen.borrow().rival_ghost().is_some());
    assert_eq!(trial.message(), "Fantasma de la IA: Sí");

    trial.drive_until(finished);
    trial.keep("trial_results");
    assert_eq!(folder.records(), 1);
    // M opens the map of what is lost on top, and Esc comes back to the table.
    let table = trial.stage.canvas.clone();
    trial.stage.press(Key::Char('m'));
    assert_eq!(trial.stage.depth(), 2);
    trial.stage.frames(1);
    trial.keep("trial_losses");
    trial.stage.press(Key::Escape);
    assert_eq!(trial.stage.depth(), 1);
    trial.stage.frames(1);
    assert_ne!(table.pixels, Surface::new(320, 180).pixels);

    // What it sounded like: three beeps and go, one jingle per lap, the medal first of all.
    let heard = &trial.stage.ctx.sound.heard;
    assert_eq!(heard[..4], [Cue::Count, Cue::Count, Cue::Count, Cue::Go]);
    let laps: Vec<Cue> = heard[4..]
        .iter()
        .copied()
        .filter(|cue| matches!(cue, Cue::Lap | Cue::LastLap | Cue::Record | Cue::Finish))
        .collect();
    assert_eq!(laps, [Cue::Record, Cue::LastLap, Cue::Finish]);
}

/// From the map, the worst stretch again and again. It is never a lap, so it is never a record.
#[test]
fn the_worst_stretch_can_be_gone_over_and_the_record_stays() {
    let folder = Folder::new("practice");
    let mut trial = Trial::new(&folder, Some(ai_of_the_game()), false);
    trial.drive_until(finished);
    trial.keep("trial_worst_results");
    let goals = [("Oro", false), ("Sin hierba", true), ("3 turbos", false)];
    assert_eq!(trial.screen.borrow().goals(), goals);
    let record = folder.record();
    trial.stage.press(Key::Char('m'));
    trial.stage.frames(1);
    trial.keep("trial_worst_map");
    trial.stage.press(Key::Enter);
    assert_eq!(trial.stage.depth(), 3);
    trial.stage.event(&Event::KeyDown(Key::Up));
    for name in ["run_up", "inside", "later", "last"] {
        trial.stage.frames(150);
        trial.keep(&format!("trial_practice_{name}"));
    }
    trial.stage.press(Key::Char('t'));
    trial.stage.frames(20);
    trial.keep("trial_practice_above");
    // The keys that would change the circuit or the mode do nothing.
    for key in "kn1".chars() {
        trial.stage.press(Key::Char(key));
    }
    trial.stage.event(&Event::KeyUp(Key::Up));
    trial.stage.press(Key::Escape);
    trial.stage.frames(1);
    trial.keep("trial_practice_paused");
    trial.stage.press(Key::Up);
    trial.stage.press(Key::Enter);
    assert_eq!(trial.stage.depth(), 2, "out of it is the map");
    assert_eq!(folder.record(), record);
    trial.stage.press(Key::Escape);
    assert_eq!(trial.stage.depth(), 1);
}

/// Three long drifts in one lap are a goal, said as they come. It is kept without a record.
#[test]
fn three_big_turbos_in_a_lap_are_a_goal() {
    let folder = Folder::new("turbos");
    let mut trial = Trial::new(&folder, Some(ai_of_the_game()), false);
    let mut said = Vec::new();
    for frame in 0..60 * 60 {
        // Let go of the button for a moment every two seconds.
        let hold = frame % 120 >= 20;
        if hold != trial.stage.ctx.input.is_down(Key::Shift) {
            trial.stage.event(&if hold {
                Event::KeyDown(Key::Shift)
            } else {
                Event::KeyUp(Key::Shift)
            });
        }
        trial.drive();
        let message = trial.message();
        if said.last() != Some(&message) {
            said.push(message);
        }
        if trial.screen.borrow().goals()[2].1 {
            break;
        }
    }
    trial.stage.frames(20);
    trial.keep("trial_turbos");
    let turbos: Vec<&String> = said.iter().filter(|said| said.contains("urbos")).collect();
    let end = turbos.len() - 3;
    assert_eq!(
        turbos[end..],
        [
            "Turbos amarillos: 1 de 3",
            "Turbos amarillos: 2 de 3",
            "Objetivo: tres turbos en una vuelta"
        ],
        "{said:?}"
    );
    assert!(trial.stage.ctx.sound.heard.contains(&Cue::Record));
    // Opened again, it is still done.
    let again = Trial::new(&folder, Some(ai_of_the_game()), false);
    assert!(again.screen.borrow().goals()[2].1);
    assert_eq!(
        folder.records(),
        again.screen.borrow().racer().laps() as usize
    );
}

#[test]
fn the_view_from_above_has_the_same() {
    let folder = Folder::new("above");
    let run = folder.run(2.4);
    let mut trial = Trial::new(&folder, Some(run), true);
    trial.drive_until(finished);
    trial.keep("trial_results_above");
    trial.stage.press(Key::Enter);
    trial.drive_until(|screen| screen.racer().lap_time() > 9.0);
    trial.keep("trial_above");
    let screen = trial.screen.borrow();
    assert!(screen.ghost().is_some() && screen.rival_ghost().is_some());
}

#[test]
fn without_an_ai_that_knows_the_track_there_are_no_medals() {
    let folder = Folder::new("nobody");
    let mut trial = Trial::new(&folder, None, false);
    trial.stage.frames(1);
    assert!(trial.screen.borrow().rival().is_none());
    assert_eq!(trial.message(), "La IA aún no sabe este circuito");
    trial.keep("trial_nobody");
    trial.drive_until(finished);
    trial.keep("trial_nobody_results");
    trial.stage.press(Key::Char('m'));
    assert_eq!(trial.stage.depth(), 1, "there is nothing to compare with");

    // Driving freely nobody looks for the AI.
    let run = folder.run(2.4);
    let mut options = DriveOptions::new(harbor());
    options.rival = Some(run);
    let screen = DriveScreen::new(&Paths::new(&folder.0), options);
    assert!(screen.rival().is_none() && screen.message().is_none());
}

#[test]
fn the_engine_follows_the_kart_and_stops_with_the_game() {
    let folder = Folder::new("engine");
    let mut trial = Trial::new(&folder, None, false);
    trial.stage.frames(30);
    let ride = |trial: &Trial| trial.stage.ctx.sound.current_ride();
    assert!(ride(&trial).engine && ride(&trial).speed == 0.0);
    trial.drive_until(|screen| screen.racer().speed() > 15.0);
    let fast = ride(&trial);
    assert!(fast.speed > 0.5 && fast.throttle > 0.0 && !fast.grass);
    trial.stage.press(Key::Char('p'));
    assert_eq!(ride(&trial), Ride::default());
}

#[test]
fn the_command_races_against_the_ai_too() {
    let folder = Folder::new("command");
    std::fs::create_dir_all(folder.0.join("configs")).unwrap();
    std::fs::create_dir_all(folder.0.join("tracks")).unwrap();
    let shot = |name: &str| {
        let picture = folder.0.join(name);
        let status = std::process::Command::new(env!("CARGO_BIN_EXE_kartlab"))
            .args(["drive", "--time-trial", "--frames", "40", "--screenshot"])
            .arg(&picture)
            .current_dir(&folder.0)
            .status()
            .unwrap();
        assert!(status.success());
        Surface::load_png(&picture).unwrap().pixels
    };
    let alone = shot("alone.png");
    // With a version to show, it counts as the AI of the races.
    let run = folder.run(2.4);
    let versions = run.root.join("checkpoints");
    std::fs::create_dir_all(&versions).unwrap();
    std::fs::copy(run.best_model(), versions.join("model_000000000000.json")).unwrap();
    assert_ne!(shot("rival.png"), alone, "there is a medal to win");
}
