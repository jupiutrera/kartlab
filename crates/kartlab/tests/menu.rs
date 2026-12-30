//! The main menu and the pages before a game: pixels against the Python version, over the plain
//! backdrop, and what each page promises.
//! `golden/menu.json` has the scenarios: the keys that lead to each picture.

#[allow(dead_code)]
mod sheet;

use std::cell::RefCell;
use std::fs;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kart_core::rng::Rng;
use kart_core::timetrial::{Record, RecordStore, Sample, Signature, record_filename};
use kart_core::trackfile::TrackSpec;
use kart_core::tracksets::showcase_track;
use kart_render::palette::{KART_RAMPS, rgb};
use kart_render::surface::Surface;
use kart_train::policy::{Policy, SavedPolicy};
use kart_train::run::RunPaths;
use kartlab::app::{Activity, Context, Event, Key, MouseButton, Stage, Wish};
use kartlab::editor::new_track;
use kartlab::panels::overlays::run_title;
use kartlab::paths::Paths;
use kartlab::play::keys::{Action, Keys};
use kartlab::play::rival;
use kartlab::play::settings::Settings;
use kartlab::play::tips::Learned;
use kartlab::play::training::hold_lock;
use kartlab::screens::menu::{MenuOptions, MenuScreen};
use kartlab::sound::{Cue, Sound};

const PROGRAM: &str = env!("CARGO_BIN_EXE_kartlab");

// -- folders ---------------------------------------------------------------------------------

/// A folder of its own for one test, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("kartlab-menu-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("configs")).unwrap();
        fs::create_dir_all(path.join("tracks")).unwrap();
        Self(path)
    }

    fn write(&self, file: &str, text: &str) {
        let path = self.0.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.0.join(file)).unwrap_or_default()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// -- the menu under test ----------------------------------------------------------------------

/// Lets the test keep a hand on the menu that the stage owns.
#[derive(Clone)]
struct Shared(Rc<RefCell<MenuScreen>>);

impl Activity for Shared {
    fn opened(&mut self, ctx: &mut Context) {
        self.0.borrow_mut().opened(ctx);
    }

    fn resumed(&mut self, ctx: &mut Context) {
        self.0.borrow_mut().resumed(ctx);
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        self.0.borrow_mut().event(event, ctx);
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        self.0.borrow_mut().frame(canvas, ctx);
    }

    fn can_quit(&mut self, ctx: &mut Context) -> bool {
        self.0.borrow_mut().can_quit(ctx)
    }
}

struct Menu {
    stage: Stage,
    screen: Shared,
    opened: Rc<RefCell<Vec<PathBuf>>>,
}

impl Deref for Menu {
    type Target = Stage;

    fn deref(&self) -> &Stage {
        &self.stage
    }
}

impl DerefMut for Menu {
    fn deref_mut(&mut self) -> &mut Stage {
        &mut self.stage
    }
}

fn menu_with(folder: &Folder, change: impl FnOnce(&mut MenuOptions)) -> Menu {
    let opened = Rc::new(RefCell::new(Vec::new()));
    let record = opened.clone();
    let mut options = MenuOptions {
        backdrop: false,
        trainer: PROGRAM.into(),
        opener: Box::new(move |path: &Path| {
            record.borrow_mut().push(path.to_owned());
            Ok(())
        }),
        ..MenuOptions::default()
    };
    change(&mut options);
    let screen = MenuScreen::new(Paths::new(&folder.0), options);
    let screen = Shared(Rc::new(RefCell::new(screen)));
    Menu {
        stage: Stage::new(Box::new(screen.clone()), false),
        screen,
        opened,
    }
}

fn menu(folder: &Folder) -> Menu {
    menu_with(folder, |_| {})
}

impl Menu {
    fn page(&self) -> &'static str {
        self.screen.0.borrow().page_name()
    }

    fn entry(&self) -> &'static str {
        self.screen.0.borrow().selected_entry()
    }

    fn message(&self) -> Option<(String, String)> {
        let screen = self.screen.0.borrow();
        screen
            .message()
            .map(|(title, text)| (title.to_owned(), text.to_owned()))
    }

    fn keys(&mut self, keys: &[Key]) {
        for &key in keys {
            self.press(key);
        }
    }

    fn move_to(&mut self, pos: (i32, i32)) {
        self.event(&Event::MouseMove(pos));
        self.frames(1);
    }

    fn wheel(&mut self, notches: f64) {
        self.event(&Event::Wheel((0, 0), notches));
        self.frames(1);
    }
}

// -- pictures ----------------------------------------------------------------------------------

#[derive(serde::Deserialize)]
struct Scenario {
    name: String,
    files: std::collections::BTreeMap<String, String>,
    steps: Vec<Vec<serde_json::Value>>,
}

fn key_named(name: &str) -> Key {
    match name {
        "up" => Key::Up,
        "down" => Key::Down,
        "left" => Key::Left,
        "right" => Key::Right,
        "enter" => Key::Enter,
        "escape" => Key::Escape,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "tab" => Key::Tab,
        other => Key::Char(other.chars().next().unwrap()),
    }
}

/// Follow a recorded scenario and compare what is painted at each `snap`.
fn follow(name: &str) {
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/menu.json");
    let every: Vec<Scenario> = serde_json::from_str(&fs::read_to_string(golden).unwrap()).unwrap();
    let scenario = every.into_iter().find(|s| s.name == name).unwrap();
    let folder = Folder::new(&format!("picture-{name}"));
    let root = folder.0.to_string_lossy().replace('\\', "/");
    let since_1970 = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let started = (since_1970.as_millis() - 192_000).to_string();
    for (file, text) in &scenario.files {
        // Python lists only its own models.
        if !file.ends_with(".zip") {
            folder.write(
                file,
                &text.replace("ROOT", &root).replace("NOW-192000", &started),
            );
        }
    }
    // The trainer of an earlier session is alive as long as someone holds its lock.
    let _lock = scenario
        .files
        .contains_key("logs/current-training.json")
        .then(|| hold_lock(&folder.0.join("logs/train-previo.stop")).unwrap());

    let mut menu = menu(&folder);
    let mut pictures = Vec::new();
    for step in &scenario.steps {
        let text = |i: usize| step[i].as_str().unwrap();
        let number = |i: usize| step[i].as_i64().unwrap() as i32;
        match text(0) {
            "frames" => menu.frames(number(1) as usize),
            "snap" => pictures.push(menu.canvas.clone()),
            "key" => {
                let key = key_named(text(1));
                menu.event(&Event::KeyDown(key));
                menu.event(&Event::KeyUp(key));
            }
            "move" => menu.event(&Event::MouseMove((number(1), number(2)))),
            "click" => {
                let pos = (number(1), number(2));
                menu.event(&Event::MouseMove(pos));
                menu.event(&Event::MouseDown(pos, MouseButton::Left));
                menu.event(&Event::MouseUp(pos, MouseButton::Left));
            }
            "wheel" => menu.event(&Event::Wheel((0, 0), f64::from(number(1)))),
            "quit" => menu.request_quit(),
            other => panic!("unknown step {other}"),
        }
    }
    sheet::assert_strip(&pictures, &format!("menu_{name}.png"));
}

macro_rules! pictures {
    ($($name:ident)*) => {
        $(
            #[test]
            fn $name() {
                follow(stringify!($name).strip_prefix("looks_").unwrap());
            }
        )*
    };
}

pictures!(looks_main looks_run looks_live looks_options looks_kart looks_track looks_editor
    looks_race looks_loading looks_train_empty looks_train looks_job);

// -- the main list -----------------------------------------------------------------------------

/// A run with one version that the screens of the AI can load.
fn tiny_run(folder: &Folder, name: &str) -> RunPaths {
    folder.write(
        &format!("runs/{name}/config.yaml"),
        "name: ai\nenv: {track: harbor}\n",
    );
    let run = RunPaths {
        root: folder.0.join("runs").join(name),
    };
    fs::create_dir_all(run.checkpoints()).unwrap();
    let saved = SavedPolicy {
        steps: 0,
        policy: Policy::new(18, 2, &[], 0.0, &mut Rng::new(0)),
        reward_scale: None,
    };
    saved.save(&run.checkpoint(0)).unwrap();
    run
}

fn config(folder: &Folder, name: &str, steps: u64) {
    folder.write(
        &format!("configs/{name}.yaml"),
        &format!(
            "# Una prueba\nname: {name}\ntotal_steps: {steps}\nn_envs: 2\nlow_priority: false\n\
             ppo: {{n_steps: 64, batch_size: 64, n_epochs: 1}}\ncheckpoint_at: [0]\n\
             eval_tracks: []\nenv: {{max_seconds: 5.0, track: harbor}}\n"
        ),
    );
}

/// Frames until the loading notice is over and what it announced is open.
fn load(menu: &mut Menu) {
    assert!(menu.screen.0.borrow().is_loading());
    menu.frames(2);
    assert!(!menu.screen.0.borrow().is_loading());
}

/// Go down the list until this line is chosen. False if it is not there.
fn reach(menu: &mut Menu, line: &str) -> bool {
    (0..8).any(|_| {
        let there = menu.entry() == line;
        if !there {
            menu.press(Key::Down);
        }
        there
    })
}

/// Choose a line of the list, wherever it is.
fn choose(menu: &mut Menu, line: &str) {
    for group in ["", "jugar", "ia"] {
        if !reach(menu, "salir") {
            menu.press(Key::Escape); // from a submenu to the main list
        }
        if !group.is_empty() {
            assert!(reach(menu, group));
            menu.press(Key::Right);
        }
        if reach(menu, line) {
            return;
        }
    }
    panic!("{line} is not in the menu");
}

fn open(menu: &mut Menu, entry: &str) {
    choose(menu, entry);
    menu.press(Key::Enter);
}

/// The lines of the list on screen, from the chosen one down.
fn lines(menu: &mut Menu) -> Vec<&'static str> {
    let mut found = Vec::new();
    while !found.contains(&menu.entry()) {
        found.push(menu.entry());
        menu.press(Key::Down);
    }
    found
}

#[test]
fn the_list_is_short_and_two_of_its_lines_have_a_submenu() {
    let folder = Folder::new("first");
    let mut menu = menu(&folder);
    let main = ["jugar", "ia", "editor", "opciones", "salir"];
    assert_eq!(lines(&mut menu), main);
    menu.press(Key::Right);
    let play = ["duelo", "carrera", "contrarreloj", "conduccion", "kart"];
    assert_eq!(lines(&mut menu), play);
    // Back on the line that led there, with Esc or with the arrow.
    for back in [Key::Escape, Key::Left] {
        menu.press(back);
        assert_eq!((menu.entry(), menu.is_over()), ("jugar", false));
        menu.press(Key::Enter);
    }
    menu.keys(&[Key::Escape, Key::Down, Key::Enter]);
    // Without an AI the first thing to do is to train one.
    let ai = ["entrenar", "ver", "carrera-versiones", "progresion"];
    assert_eq!(lines(&mut menu), ai);
}

#[test]
fn going_right_never_starts_anything() {
    let folder = Folder::new("right");
    let mut menu = menu(&folder);
    for line in [
        "editor",
        "opciones",
        "salir",
        "duelo",
        "contrarreloj",
        "kart",
    ] {
        choose(&mut menu, line);
        for key in [Key::Right, Key::Char('d')] {
            menu.press(key);
            assert_eq!((menu.page(), menu.entry()), ("menu", line));
        }
        assert!(!menu.is_over());
    }
}

#[test]
fn the_last_game_is_one_enter_away() {
    let folder = Folder::new("resume");
    let mut first = menu(&folder);
    assert_eq!(first.entry(), "jugar", "nothing to go on with yet");
    open(&mut first, "contrarreloj");
    first.keys(&[Key::Right, Key::Enter]); // Cañón
    comes_back(&mut first);
    assert_eq!(first.entry(), "contrarreloj", "where it was opened from");
    first.press(Key::Escape);
    let main = ["jugar", "ia", "editor", "opciones", "salir", "seguir"];
    assert_eq!(lines(&mut first), main);

    // The next day it is the first line.
    let mut later = menu(&folder);
    assert_eq!(later.entry(), "seguir");
    later.press(Key::Enter);
    load(&mut later);
    assert_eq!(later.depth(), 2);
    let saved = Settings::load(&folder.0.join("settings.json")).last_game;
    let saved = saved.unwrap();
    assert_eq!((&*saved.mode, &*saved.track), ("contrarreloj", "canyon"));
}

#[test]
fn a_game_that_cannot_be_played_any_more_is_not_offered() {
    let folder = Folder::new("gone");
    let offered = |game: &str| {
        folder.write("settings.json", &format!(r#"{{"last_game": {game}}}"#));
        menu(&folder).entry() == "seguir"
    };
    assert!(offered(r#"{"mode": "duelo", "track": "random:5"}"#));
    for gone in [
        r#"{"mode": "contrarreloj", "track": "file:tracks/borrado.json"}"#,
        r#"{"mode": "carrera", "track": "harbor"}"#, // there is no AI
        r#"{"mode": "salir", "track": "harbor"}"#,
        r#"{"mode": "kart", "track": "harbor"}"#,
        r#"{"mode": "duelo"}"#,
        "7",
    ] {
        assert!(!offered(gone), "{gone}");
    }
}

#[test]
fn the_keys_the_wheel_and_the_mouse_choose_in_the_list() {
    let folder = Folder::new("list");
    let mut menu = menu(&folder);
    menu.keys(&[Key::Down]);
    assert_eq!(menu.entry(), "ia");
    menu.keys(&[Key::Char('w'), Key::Up]);
    assert_eq!(menu.entry(), "salir");
    menu.wheel(-1.0);
    assert_eq!(menu.entry(), "jugar");
    // A touchpad sends each notch in small parts, and a wheel that spins, several at once.
    for _ in 0..10 {
        assert_eq!(menu.entry(), "jugar");
        menu.wheel(-0.1);
    }
    assert_eq!(menu.entry(), "ia");
    menu.wheel(2.0);
    assert_eq!(menu.entry(), "salir");
    menu.keys(&[Key::End]);
    assert_eq!(menu.entry(), "salir");
    menu.move_to((70, 99));
    assert_eq!(menu.entry(), "opciones");
    menu.click((70, 99));
    assert_eq!(menu.page(), "options");
    menu.press(Key::Escape);
    assert_eq!(menu.page(), "menu");
    menu.click((70, 57));
    assert_eq!(menu.entry(), "duelo");
    menu.click((70, 57)); // the title of the submenu leads back
    assert_eq!(menu.entry(), "jugar");
}

#[test]
fn escape_leaves_only_when_pressed_twice_within_two_seconds() {
    let folder = Folder::new("escape");
    let mut menu = menu(&folder);
    menu.press(Key::Escape);
    menu.frames(150);
    menu.press(Key::Escape);
    assert!(!menu.is_over());
    menu.press(Key::Escape);
    assert!(menu.is_over());
}

#[test]
fn the_exit_entry_and_the_close_button_leave_at_once() {
    let folder = Folder::new("exit");
    let mut by_entry = menu(&folder);
    open(&mut by_entry, "salir");
    assert!(by_entry.is_over());
    let mut by_window = menu(&folder);
    by_window.request_quit();
    assert!(by_window.is_over());
}

#[test]
fn an_entry_of_the_ai_without_a_run_says_to_train_first() {
    let folder = Folder::new("no-run");
    let mut menu = menu(&folder);
    for entry in ["carrera", "ver"] {
        open(&mut menu, entry);
        let (_, text) = menu.message().unwrap();
        assert_eq!(text, "Entrena una IA primero.");
        assert_eq!(menu.page(), "menu");
        menu.keys(&[Key::Shift]);
        assert!(menu.message().is_some(), "a modifier is not an answer");
        menu.press(Key::Char('x'));
        assert!(menu.message().is_none());
    }
}

#[test]
fn an_ai_that_only_learned_a_circuit_can_race() {
    let folder = Folder::new("pilot");
    let run = tiny_run(&folder, "2026-01-01_0000_aprende");
    let model = fs::read(run.checkpoint(0)).unwrap();
    let pilot = folder.0.join("pilots/plateau");
    fs::create_dir_all(&pilot).unwrap();
    let learned = pilot.join("2026-01-01_0000_aprende");
    fs::rename(&run.root, &learned).unwrap();
    fs::write(RunPaths { root: learned }.best_model(), model).unwrap();
    let mut menu = menu(&folder);
    // There is still nothing to see of an AI for every circuit.
    open(&mut menu, "ver");
    assert_eq!(menu.message().unwrap().1, "Entrena una IA primero.");
    menu.press(Key::Enter);
    open(&mut menu, "carrera");
    menu.keys(&[Key::Enter, Key::Enter]);
    comes_back(&mut menu);
}

/// Copy the AI of the game to the folder.
fn with_the_ai_of_the_game(folder: &Folder) -> RunPaths {
    let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (from, to) = (Paths::new(shipped).built_in_ai(), Paths::new(&folder.0));
    let run = RunPaths {
        root: to.built_in_ai(),
    };
    fs::create_dir_all(run.checkpoints()).unwrap();
    for part in ["", "checkpoints"] {
        for file in fs::read_dir(from.join(part)).unwrap() {
            let file = file.unwrap().path();
            if file.is_file() {
                let name = file.file_name().unwrap();
                fs::copy(&file, run.root.join(part).join(name)).unwrap();
            }
        }
    }
    run
}

#[test]
fn everything_can_be_played_before_training_any_ai() {
    let folder = Folder::new("fresh");
    let shipped = with_the_ai_of_the_game(&folder);
    let mut menu = menu(&folder);
    open(&mut menu, "carrera");
    menu.keys(&[Key::Enter, Key::Enter]);
    comes_back(&mut menu);
    for entry in ["ver", "progresion"] {
        open(&mut menu, entry);
        menu.press(Key::Enter);
        comes_back_with(&mut menu, &[Key::Escape]);
    }
    // One of the player goes before it once it is as good, unless this is the one chosen.
    let paths = Paths::new(&folder.0);
    assert_eq!(rival::usual(&paths), Some(shipped.clone()));
    let own = tiny_run(&folder, "2026-01-01_0000_ai");
    assert_eq!(rival::usual(&paths), Some(shipped.clone()));
    for file in ["best_model.json", "eval_best_model.yaml"] {
        fs::copy(shipped.root.join(file), own.root.join(file)).unwrap();
    }
    assert_eq!(rival::usual(&paths), Some(own));
    menu.frames(200); // the list of runs is not read at every frame
    open(&mut menu, "opciones");
    menu.keys(&[Key::Left, Key::Down, Key::Left]);
    let chosen = Settings::load(&paths.settings()).last_run;
    assert_eq!(chosen, "de-serie");
    assert_eq!(run_title(Path::new(&chosen)), "IA de serie");
}

#[test]
fn what_a_screen_on_top_saves_is_not_lost() {
    let folder = Folder::new("saved-on-top");
    let mut menu = menu(&folder);
    open(&mut menu, "conduccion");
    menu.press(Key::Enter);
    load(&mut menu);
    assert_eq!(menu.depth(), 2);
    let mut settings = Settings::load(&folder.0.join("settings.json"));
    settings.race_laps = 5;
    settings.save(&folder.0.join("settings.json"));
    menu.keys(&LEAVE);
    open(&mut menu, "opciones");
    menu.keys(&[Key::Down, Key::Right]);
    let settings = Settings::load(&folder.0.join("settings.json"));
    assert_eq!((settings.race_laps, settings.kart_ramp), (5, 1));
}

// -- the pickers -------------------------------------------------------------------------------

#[test]
fn a_race_asks_for_the_circuit_and_its_options_and_escape_steps_back() {
    let folder = Folder::new("steps");
    tiny_run(&folder, "2026-01-01_0000_ai");
    let mut menu = menu(&folder);
    open(&mut menu, "carrera");
    let mut pages = vec![menu.page()];
    for key in [Key::Enter, Key::Escape, Key::Escape] {
        menu.press(key);
        pages.push(menu.page());
    }
    assert_eq!(pages, ["track", "race", "track", "menu"]);
    assert_eq!(menu.entry(), "carrera");
}

#[test]
fn the_kart_is_chosen_with_the_arrows_or_the_mouse_and_remembered() {
    let folder = Folder::new("kart");
    let mut menu = menu(&folder);
    let chosen = |menu: &Menu| menu.screen.0.borrow().chosen().unwrap().to_owned();
    open(&mut menu, "kart");
    for _ in 0..9 {
        menu.press(Key::Right);
    }
    assert_eq!(chosen(&menu), "Azul");
    menu.keys(&[Key::Left, Key::Left]);
    assert_eq!(chosen(&menu), "Rojo");
    // Swatch 3: hovering does nothing, one click shows the colour, a second one takes it.
    let swatch = (90 + 3 * 20 + 7, 140);
    menu.move_to(swatch);
    assert_eq!(chosen(&menu), "Rojo");
    menu.click(swatch);
    assert_eq!((chosen(&menu).as_str(), menu.page()), ("Turquesa", "kart"));
    menu.click((160, 75)); // the big kart
    assert_eq!(menu.page(), "kart");
    menu.click(swatch);
    assert_eq!((menu.page(), menu.entry()), ("menu", "kart"));
    assert!(folder.read("settings.json").contains("\"kart_ramp\": 3"));
    menu.press(Key::Enter);
    menu.click((160, 159)); // the accept button
    assert_eq!(menu.page(), "menu");
}

#[test]
fn every_colour_of_the_kart_is_drawn() {
    let folder = Folder::new("colours");
    let mut menu = menu(&folder);
    open(&mut menu, "kart");
    for [_, main, _] in KART_RAMPS {
        menu.frames(40);
        let colour = rgb(main);
        let count = menu.canvas.pixels.iter().filter(|&&p| p == colour).count();
        assert!(count > 200, "{count} pixels of ink {main}");
        menu.press(Key::Right);
    }
}

/// The keys of the cards of the circuit page, going right until it wraps.
fn cards(menu: &mut Menu) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    loop {
        let key = menu.screen.0.borrow().chosen().unwrap().to_owned();
        if keys.first() == Some(&key) {
            return keys;
        }
        keys.push(key);
        menu.press(Key::Right);
    }
}

#[test]
fn the_circuits_offered_are_the_showcases_the_files_a_random_one_and_an_evaluation_one() {
    let folder = Folder::new("cards");
    tiny_run(&folder, "2026-01-01_0000_ai");
    for name in ["ejemplo", "ocho", "ocho_puente"] {
        let shipped =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../tracks/{name}.json"));
        folder.write(
            &format!("tracks/{name}.json"),
            &fs::read_to_string(shipped).unwrap(),
        );
    }
    let mut menu = menu(&folder);
    open(&mut menu, "contrarreloj");
    assert_eq!(
        cards(&mut menu),
        [
            "harbor",
            "canyon",
            "plateau",
            "file:tracks/ejemplo.json",
            "file:tracks/ocho.json",
            "file:tracks/ocho_puente.json",
            "random",
            "eval:1"
        ]
    );
    // The race against the AI leaves out crossings on one level; a bridge keeps the roads apart.
    menu.press(Key::Escape);
    open(&mut menu, "carrera");
    let offered = cards(&mut menu);
    assert!(!offered.contains(&"file:tracks/ocho.json".to_owned()));
    assert!(offered.contains(&"file:tracks/ocho_puente.json".to_owned()));
}

/// Give the run a best model that follows the road.
fn able(run: &RunPaths) {
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/policy.json");
    let mut saved = SavedPolicy::load(&golden).unwrap();
    *saved.policy.actor.params.last_mut().unwrap() = 2.4;
    saved.save(&run.best_model()).unwrap();
}

/// The circuits with what is known of them: the record, its medal and the lap of the AI.
#[test]
fn a_circuit_shows_the_record_its_medal_and_the_lap_of_the_ai() {
    let folder = Folder::new("known");
    let run = tiny_run(&folder, "2026-01-01_0000_ai");
    able(&run);
    let exam = "assets/ia/de-serie/eval_best_model.yaml";
    let exam = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(exam);
    fs::copy(exam, run.root.join("eval_best_model.yaml")).unwrap(); // it races
    let harbor = showcase_track("harbor").unwrap();
    let laps = rival::find(&Paths::new(&folder.0), &harbor, Some(&run));
    let ai = laps.unwrap().1.best().lap_time;
    let store = RecordStore::new(folder.0.join("records"));
    for (key, lap) in [("harbor", ai * 1.03), ("canyon", ai * 9.0)] {
        let track = showcase_track(key).unwrap();
        let at = |part: f64| Sample {
            t: part * lap,
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            d: part * track.length,
        };
        let samples = [at(0.0), at(0.5), at(1.0)];
        let record = Record::from_samples(lap, &samples, Signature::of(&track));
        store.save(&track, &record).unwrap();
        assert!(store.load(&track).unwrap().is_some());
    }
    // The one of the game drifts, so the turbos are a goal although the rival does not.
    with_the_ai_of_the_game(&folder);
    // And what else has been done: a lap without grass on both, and the turbos on one.
    for (key, done) in [
        ("harbor", r#"{"clean":true,"turbos":true}"#),
        ("canyon", r#"{"clean":true}"#),
    ] {
        let name = record_filename(&showcase_track(key).unwrap());
        folder.write(&format!("records/objetivos/{name}"), done);
    }
    let mut menu = menu(&folder);
    open(&mut menu, "contrarreloj");
    menu.frames(40);
    let mut pictures = Vec::new();
    // Puerto with silver, Cañón with a slow lap, Meseta without a record and an evaluation one.
    for key in [Key::Right, Key::Right, Key::Left, Key::Other] {
        pictures.push(menu.canvas.clone());
        menu.press(key);
    }
    menu.press(Key::Escape);
    // Where it is the AI that learns, the record of the player does not matter.
    open(&mut menu, "duelo");
    menu.frames(40);
    pictures.push(menu.canvas.clone());
    sheet::assert_strip(&pictures, "menu_known.png");
}

/// With a player the page does not wait for the AI to drive.
#[test]
fn the_laps_of_the_ai_come_in_while_the_circuits_are_on_screen() {
    let folder = Folder::new("coming");
    let run = tiny_run(&folder, "2026-01-01_0000_ai");
    able(&run);
    let options = MenuOptions {
        backdrop: false,
        ..MenuOptions::default()
    };
    let menu = MenuScreen::new(Paths::new(&folder.0), options);
    let mut stage = Stage::new(Box::new(menu), true);
    for key in [Key::Enter, Key::Down, Key::Down, Key::Enter] {
        stage.press(key);
    }
    stage.frames(60);
    let first = stage.canvas.pixels.clone();
    wait("the AI", || {
        stage.frames(1);
        stage.canvas.pixels != first
    });
}

#[test]
fn page_keys_change_the_evaluation_circuit_and_r_the_random_one() {
    let folder = Folder::new("dynamic");
    let mut menu = menu(&folder);
    open(&mut menu, "duelo");
    menu.press(Key::Left);
    let chosen = |menu: &Menu| menu.screen.0.borrow().chosen().unwrap().to_owned();
    assert_eq!(chosen(&menu), "eval:1");
    menu.press(Key::PageUp);
    assert_eq!(chosen(&menu), "eval:2");
    menu.keys(&[Key::PageDown, Key::PageDown]);
    assert_eq!(chosen(&menu), "eval:20");
    menu.press(Key::Left);
    assert_eq!(chosen(&menu), "random");
    let before = menu.canvas.clone();
    menu.press(Key::Char('r'));
    assert_eq!(chosen(&menu), "random");
    assert_ne!(menu.canvas.pixels, before.pixels);
}

#[test]
fn a_circuit_file_that_is_not_valid_shows_why() {
    let folder = Folder::new("invalid");
    folder.write(
        "tracks/mal.json",
        r#"{"format": 1, "name": "x", "width": 12}"#,
    );
    let mut menu = menu(&folder);
    open(&mut menu, "duelo");
    menu.keys(&[Key::Right, Key::Right, Key::Right, Key::Enter]);
    let (title, text) = menu.message().unwrap();
    assert_eq!(title, "Circuito no válido");
    assert!(text.contains("mal.json"), "{text}");
    assert_eq!(menu.page(), "track");
}

// -- what the menu opens ------------------------------------------------------------------------

/// The last line of the menu of a paused game.
const LEAVE: [Key; 3] = [Key::Escape, Key::Up, Key::Enter];

/// The last Enter of a flow: a screen opens on top, and these keys come back to the list.
fn comes_back_with(menu: &mut Menu, keys: &[Key]) {
    load(menu);
    leaves(menu, keys);
}

/// The same, with the game already on top.
fn leaves(menu: &mut Menu, keys: &[Key]) {
    assert_eq!((menu.depth(), menu.message()), (2, None));
    menu.keys(keys);
    assert_eq!((menu.depth(), menu.page()), (1, "menu"));
    assert_eq!(menu.ctx.window.title, "KART LAB");
}

fn comes_back(menu: &mut Menu) {
    comes_back_with(menu, &LEAVE);
}

#[test]
fn every_game_opens_on_top_of_the_menu_and_comes_back_to_it() {
    let folder = Folder::new("games");
    tiny_run(&folder, "2026-01-01_0000_ai");
    let mut menu = menu(&folder);
    open(&mut menu, "carrera");
    menu.keys(&[Key::Enter, Key::Enter]);
    comes_back(&mut menu);
    for entry in ["contrarreloj", "conduccion"] {
        open(&mut menu, entry);
        menu.press(Key::Enter);
        comes_back(&mut menu);
    }
    for entry in ["ver", "carrera-versiones", "progresion"] {
        open(&mut menu, entry);
        menu.press(Key::Enter);
        comes_back_with(&mut menu, &[Key::Escape]);
    }
}

/// The circuit that the game on top is being played on, as the menu remembers it.
fn last_track(folder: &Folder) -> String {
    Settings::load(&folder.0.join("settings.json")).last_track
}

#[test]
fn a_paused_game_leads_to_another_circuit() {
    let folder = Folder::new("another");
    let mut menu = menu(&folder);
    open(&mut menu, "contrarreloj");
    menu.press(Key::Enter);
    load(&mut menu);
    assert_eq!(menu.depth(), 2);
    // Seguir, Reiniciar, Opciones, Otro circuito, Salir.
    menu.keys(&[Key::Escape, Key::Up, Key::Up, Key::Enter]);
    assert_eq!((menu.depth(), menu.page()), (1, "track"));
    menu.keys(&[Key::Right, Key::Enter]);
    load(&mut menu);
    assert_eq!(last_track(&folder), "canyon");
    leaves(&mut menu, &LEAVE);
}

#[test]
fn after_a_race_comes_the_next_circuit_or_the_options_of_the_race() {
    let folder = Folder::new("next");
    tiny_run(&folder, "2026-01-01_0000_ai");
    let mut menu = menu(&folder);
    open(&mut menu, "carrera");
    menu.keys(&[Key::Enter, Key::Enter]);
    load(&mut menu);
    // What the buttons under the results ask for.
    let ask = |menu: &mut Menu, wish: Wish| {
        assert_eq!((menu.depth(), menu.message()), (2, None));
        menu.ctx.close_for(wish);
        menu.frames(1);
        assert_eq!(menu.depth(), 1);
    };
    for next in ["canyon", "plateau", "harbor"] {
        ask(&mut menu, Wish::NextTrack);
        load(&mut menu);
        assert_eq!(last_track(&folder), next, "round the ones with a name");
    }
    ask(&mut menu, Wish::Rules);
    assert_eq!(menu.page(), "race");
    menu.press(Key::Enter);
    comes_back(&mut menu);
    assert_eq!(menu.page(), "menu");
}

#[test]
fn the_options_open_over_a_paused_game_and_it_takes_them() {
    let folder = Folder::new("paused-options");
    let mut menu = menu(&folder);
    open(&mut menu, "conduccion");
    menu.press(Key::Enter);
    load(&mut menu);
    menu.frames(30);
    let title = menu.ctx.window.title.clone();
    let day = menu.canvas.pixels.clone();
    menu.keys(&[Key::Escape, Key::Down, Key::Down, Key::Enter]);
    menu.frames(1);
    assert_eq!((menu.depth(), &menu.ctx.window.title), (3, &title));
    // Speed, camera and light, without the kart: that is for the next game.
    menu.keys(&[Key::Down, Key::Down, Key::Down, Key::Right, Key::Escape]);
    menu.frames(1);
    assert_eq!(menu.depth(), 2, "back to the pause");
    menu.press(Key::Escape);
    menu.frames(1);
    let same = day.iter().zip(&menu.canvas.pixels).filter(|(a, b)| a == b);
    assert!(same.count() < day.len() / 2, "the light has changed");
    leaves(&mut menu, &LEAVE);
}

#[test]
fn a_duel_starts_a_trainer_of_its_own_and_takes_it_away_when_it_closes() {
    let folder = Folder::new("duel");
    let learning = || {
        let circuits = fs::read_dir(folder.0.join("pilots")).into_iter().flatten();
        circuits
            .filter(|circuit| circuit.as_ref().unwrap().path().join("duelo").exists())
            .count()
    };
    let mut menu = menu(&folder);
    open(&mut menu, "duelo");
    menu.press(Key::Enter);
    // Only until it is open: its first frame without a window waits for all it has to learn.
    while menu.depth() == 1 {
        menu.frames(1);
        assert_eq!(menu.message(), None);
    }
    assert_eq!(learning(), 1);
    menu.keys(&LEAVE);
    assert_eq!((menu.depth(), menu.page(), learning()), (1, "menu", 0));
    assert!(!folder.0.join("runs").exists() && !folder.0.join("logs").exists());

    // Without a trainer there is no duel, and it says so.
    let mut menu = menu_with(&folder, |options| {
        options.trainer = "no-such-program".into()
    });
    open(&mut menu, "duelo");
    menu.press(Key::Enter);
    menu.frames(2);
    assert_eq!(menu.depth(), 1);
    assert_eq!(menu.message().unwrap().0, "No se puede empezar");
}

#[test]
fn input_waits_while_something_loads() {
    let folder = Folder::new("loading");
    let mut menu = menu(&folder);
    open(&mut menu, "conduccion");
    menu.event(&Event::KeyDown(Key::Enter));
    menu.event(&Event::KeyDown(Key::Escape));
    load(&mut menu);
    assert_eq!(menu.depth(), 2);
}

#[test]
fn closing_the_window_inside_a_game_closes_the_menu_too() {
    let folder = Folder::new("close-inside");
    let mut menu = menu(&folder);
    open(&mut menu, "conduccion");
    menu.press(Key::Enter);
    load(&mut menu);
    menu.request_quit();
    assert!(menu.is_over());
}

#[test]
fn the_editor_opens_a_new_circuit_and_a_broken_file_is_a_message() {
    let folder = Folder::new("editor");
    let mut menu = menu(&folder);
    open(&mut menu, "editor");
    menu.press(Key::Enter); // the only card: a new circuit
    load(&mut menu);
    assert_eq!(menu.depth(), 2);
    assert_ne!(menu.ctx.window.title, "KART LAB");
    // A new circuit is unsaved: the window asks once before it closes.
    menu.request_quit();
    assert_eq!(menu.depth(), 2);
    menu.request_quit();
    assert!(menu.is_over());

    folder.write("tracks/rota.json", "{");
    let mut menu = self::menu(&folder);
    open(&mut menu, "editor");
    menu.press(Key::Enter);
    load(&mut menu);
    let (title, _) = menu.message().unwrap();
    assert_eq!(
        (title.as_str(), menu.depth()),
        ("No se pudo abrir el circuito", 1)
    );
}

/// The key of every circuit on the page, from the first one.
fn circuits(menu: &mut Menu) -> Vec<String> {
    let chosen = |menu: &Menu| menu.screen.0.borrow().chosen().unwrap().to_owned();
    let mut found = vec![chosen(menu)];
    loop {
        menu.press(Key::Right);
        let next = chosen(menu);
        if next == found[0] {
            return found;
        }
        found.push(next);
    }
}

#[test]
fn a_design_left_half_done_is_only_in_the_editor() {
    let folder = Folder::new("drafts");
    let circuit = new_track();
    let mut half_done = TrackSpec {
        name: "A medias".to_owned(),
        ..circuit.clone()
    };
    half_done.corners.swap(1, 2); // it cuts itself
    folder.write("tracks/a.json", &circuit.to_json());
    folder.write("tracks/borradores/a.json", &half_done.to_json());
    half_done.corners[1][2] = 90.0; // nor does a corner fit: there is no road at all
    folder.write("tracks/borradores/b.json", &half_done.to_json());
    folder.write("tracks/c.json", &half_done.to_json());
    folder.write("tracks/d.json", "{");
    let mut menu = menu(&folder);
    open(&mut menu, "editor");
    menu.frames(40);
    sheet::assert_strip(&[menu.canvas.clone()], "menu_drafts.png");
    let drafts = ["a", "b"].map(|name| format!("file:tracks/borradores/{name}.json"));
    let [a, b] = drafts;
    let files = ["file:tracks/c.json", "file:tracks/d.json"].map(str::to_owned);
    let [c, d] = files;
    assert_eq!(circuits(&mut menu), [a, c, d, b, "new".to_owned()]);
    // Its draft is what opens.
    menu.press(Key::Enter);
    load(&mut menu);
    assert_eq!(menu.depth(), 2);
    assert!(menu.ctx.window.title.starts_with("A medias, "));

    let mut menu = self::menu(&folder);
    open(&mut menu, "conduccion");
    let raced = circuits(&mut menu);
    assert!(raced.contains(&"file:tracks/a.json".to_owned()));
    assert!(!raced.iter().any(|key| key.contains("borradores")));
}

#[test]
fn open_goes_straight_to_the_game_or_says_why_not() {
    let folder = Folder::new("open");
    let mut game = menu_with(&folder, |options| {
        options.open = Some("conduccion".into());
        options.track = Some("plateau".into());
    });
    load(&mut game);
    assert_eq!(game.depth(), 2);

    let mut options = menu_with(&folder, |o| o.open = Some("opciones".into()));
    options.frames(2);
    assert_eq!(options.page(), "options");

    let mut wrong = menu_with(&folder, |options| {
        options.open = Some("conduccion".into());
        options.track = Some("no-existe".into());
    });
    load(&mut wrong);
    assert_eq!(wrong.message().unwrap().0, "Circuito no válido");

    let mut without = menu_with(&folder, |o| o.open = Some("ver".into()));
    without.frames(1);
    assert_eq!(without.message().unwrap().1, "Entrena una IA primero.");
}

/// With the same light, camera and kart, and all the rest of the options.
#[test]
fn trying_a_design_is_like_driving_it_from_the_menu() {
    let folder = Folder::new("try-design");
    let design = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks/ejemplo.json");
    fs::copy(design, folder.0.join("tracks/bahia.json")).unwrap();
    folder.write(
        "settings.json",
        r#"{"light": "night", "camera": "broadcast", "kart_ramp": 3}"#,
    );
    let open = |entry: &str| {
        let mut menu = menu_with(&folder, |options| {
            options.open = Some(entry.into());
            options.track = Some("file:tracks/bahia.json".into());
        });
        load(&mut menu);
        menu
    };
    let mut game = open("conduccion");
    game.frames(40);
    let mut editor = open("editor");
    editor.event(&Event::KeyDown(Key::F(5)));
    assert_eq!((game.depth(), editor.depth()), (2, 3));
    editor.frames(40);
    assert!(editor.canvas.pixels == game.canvas.pixels);
}

#[test]
fn the_command_captures_the_menu_or_what_it_opens() {
    let folder = Folder::new("command");
    let run = |arguments: &[&str], picture: &str| {
        let output = std::process::Command::new(PROGRAM)
            .args(arguments)
            .args(["--frames", "3", "--screenshot", picture])
            .current_dir(&folder.0)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        Surface::load_png(&folder.0.join(picture)).unwrap()
    };
    let menu = run(&[], "menu.png");
    assert_eq!(menu.size(), (320, 180));
    assert!(sheet::palette_only(&menu));
    let editor = run(&["--open", "editor"], "editor.png");
    assert_ne!(menu.pixels, editor.pixels);
}

// -- options and the window ------------------------------------------------------------------------

#[test]
fn options_change_the_window_at_once_and_are_saved() {
    let folder = Folder::new("options");
    let mut menu = menu(&folder);
    open(&mut menu, "opciones");
    // Kart, speed, camera and light.
    menu.keys(&[Key::Down; 3]);
    menu.keys(&[Key::Left, Key::Down, Key::Right]);
    menu.keys(&[Key::Tab, Key::Down, Key::Right]);
    assert_eq!(menu.ctx.window.scale, Some(1));
    menu.press(Key::Enter);
    assert_eq!(menu.ctx.window.scale, Some(2));
    menu.keys(&[Key::Down, Key::Right]);
    assert!(menu.ctx.window.fullscreen);
    menu.press(Key::Right);
    assert!(!menu.ctx.window.fullscreen);
    let saved = folder.read("settings.json");
    for wanted in [
        r#""scale": 2"#,
        r#""light": "sunset""#,
        r#""camera": "top""#,
    ] {
        assert!(saved.contains(wanted), "{wanted} in {saved}");
    }
    // The mouse: the first section, and a click on the left third of a line goes back.
    menu.click((65, 39));
    menu.click((40, 85));
    assert!(
        folder
            .read("settings.json")
            .contains(r#""camera": "broadcast""#)
    );
}

#[test]
fn the_player_chooses_the_keys_to_drive_with() {
    let folder = Folder::new("keys");
    let mut menu = menu(&folder);
    let keys = || Settings::load(&folder.0.join("settings.json")).keys;
    open(&mut menu, "opciones");
    // The fourth section: accelerate, brake, left, right, drift and the usual ones.
    menu.keys(&[Key::Right, Key::Right, Key::Right, Key::Down]);
    menu.keys(&[Key::Right, Key::Left]);
    assert_eq!(keys(), Keys::default(), "the arrows change nothing here");
    menu.keys(&[Key::Enter, Key::Char('p'), Key::Up, Key::Char('z')]);
    assert_eq!(keys().of(Action::Accelerate), Key::Char('z'));
    // Esc leaves it as it was, and does not leave the page.
    menu.keys(&[Key::Down, Key::Enter, Key::Escape, Key::Char('x')]);
    assert_eq!(keys().of(Action::Brake), Key::Char('s'));
    assert_eq!(menu.page(), "options");
    menu.keys(&[Key::Up, Key::Up, Key::Up, Key::Enter]);
    assert_eq!(keys(), Keys::default());
}

#[test]
fn a_paused_game_takes_the_new_keys() {
    let folder = Folder::new("paused-keys");
    let mut menu = menu(&folder);
    open(&mut menu, "conduccion");
    menu.press(Key::Enter);
    load(&mut menu);
    // On the move, most of the picture changes.
    let moves = |menu: &mut Menu, key: Key| {
        let before = menu.canvas.pixels.clone();
        menu.event(&Event::KeyDown(key));
        menu.frames(90);
        menu.event(&Event::KeyUp(key));
        let now = &menu.canvas.pixels;
        let same = before.iter().zip(now).filter(|(a, b)| a == b).count();
        same < before.len() * 3 / 4
    };
    menu.frames(30);
    assert!(!moves(&mut menu, Key::Char('z')));
    menu.keys(&[Key::Escape, Key::Down, Key::Down, Key::Enter]);
    menu.keys(&[Key::Right, Key::Right, Key::Right, Key::Down, Key::Enter]);
    menu.keys(&[Key::Char('z'), Key::Escape, Key::Escape]);
    assert_eq!(menu.depth(), 2);
    assert!(moves(&mut menu, Key::Char('z')));
}

#[test]
fn the_tips_can_be_put_away_and_brought_back() {
    let folder = Folder::new("tips");
    let mut menu = menu(&folder);
    let done = || Settings::load(&folder.0.join("settings.json")).tips_done;
    open(&mut menu, "opciones");
    menu.keys(&[Key::Up, Key::Right]); // the last one of the game
    assert_eq!(done(), Learned::ALL);
    menu.press(Key::Right);
    assert_eq!(done(), Learned::default());
}

/// The game's own clock never changes with the speed: only how many steps there are a second.
#[test]
fn the_speed_of_the_game_is_an_option() {
    let folder = Folder::new("tempo");
    let mut menu = menu(&folder);
    open(&mut menu, "opciones");
    menu.keys(&[Key::Down; 2]);
    for wanted in ["fastest", "normal", "fast"] {
        menu.press(Key::Right);
        let saved = folder.read("settings.json");
        assert!(
            saved.contains(&format!(r#""tempo": "{wanted}""#)),
            "{saved}"
        );
    }
}

#[test]
fn the_sound_and_its_two_volumes_are_options_and_so_is_f9() {
    let folder = Folder::new("sound");
    let mut menu = menu(&folder);
    let saved = |wanted: &str| {
        let text = folder.read("settings.json");
        assert!(text.contains(wanted), "{wanted} in {text}");
    };
    open(&mut menu, "opciones");
    // The third section, and its last line.
    menu.keys(&[Key::Right, Key::Right, Key::Up, Key::Left]);
    saved(r#""music_volume": 4"#);
    menu.keys(&[Key::Up, Key::Right]);
    saved(r#""sound_volume": 6"#);
    let sound = &menu.ctx.sound;
    assert_eq!((sound.volume(), sound.music_volume()), (6, 4));
    menu.keys(&[Key::Left; 8]);
    assert_eq!(menu.ctx.sound.volume(), 0);
    menu.keys(&[Key::Right; 12]);
    assert_eq!(menu.ctx.sound.volume(), 10);
    menu.keys(&[Key::Up, Key::Enter]);
    saved(r#""sound": false"#);
    assert!(!menu.ctx.sound.is_on());
    menu.keys(&[Key::F(9)]);
    saved(r#""sound": true"#);
    assert!(menu.ctx.sound.is_on());
}

#[test]
fn a_session_without_sound_is_not_a_setting() {
    let folder = Folder::new("mute");
    folder.write("settings.json", r#"{"sound": true, "sound_volume": 3}"#);
    let mut sound = Sound::silent();
    sound.set(false, 3, 3); // --mute
    let options = MenuOptions {
        backdrop: false,
        ..MenuOptions::default()
    };
    let menu = MenuScreen::new(Paths::new(&folder.0), options);
    let mut stage = Stage::with_sound(Box::new(menu), false, sound);
    let to_the_options = [Key::End, Key::Up, Key::Enter];
    let to_the_light = [Key::Down; 4];
    for key in to_the_options.into_iter().chain(to_the_light) {
        stage.press(key);
    }
    stage.press(Key::Right);
    assert!(!stage.ctx.sound.is_on());
    let saved = folder.read("settings.json");
    assert!(saved.contains(r#""light": "sunset""#), "{saved}");
    assert!(saved.contains(r#""sound": true"#), "{saved}");
}

#[test]
fn the_menu_is_heard() {
    let folder = Folder::new("heard");
    let mut menu = menu(&folder);
    menu.keys(&[
        Key::Enter, // the submenu
        Key::Down,
        Key::Down,
        Key::Enter, // the circuits
        Key::Right,
        Key::Escape,
        Key::Char('z'),
    ]);
    let heard = std::mem::take(&mut menu.ctx.sound.heard);
    let wanted = [
        Cue::Accept,
        Cue::Move,
        Cue::Move,
        Cue::Accept,
        Cue::Move,
        Cue::Back,
    ];
    assert_eq!(heard, wanted);
    // Without a run the AI entries answer with a message, and any key closes it.
    menu.keys(&[Key::Up, Key::Enter]);
    assert!(menu.message().is_some());
    menu.keys(&[Key::Enter, Key::Escape]);
    let wanted = [Cue::Move, Cue::Accept, Cue::Back, Cue::Back];
    assert_eq!(menu.ctx.sound.heard, wanted);
    assert!(!menu.ctx.sound.current_ride().engine);
}

#[test]
fn the_race_options_follow_the_mouse_and_the_wheel() {
    let folder = Folder::new("race-mouse");
    tiny_run(&folder, "2026-01-01_0000_ai");
    let mut menu = menu(&folder);
    open(&mut menu, "carrera");
    menu.press(Key::Enter);
    assert_eq!(menu.page(), "race");
    let laps = |menu: &Menu| menu.screen.0.borrow().settings().race_laps;
    menu.click((280, 73)); // the right of "Vueltas"
    assert_eq!(laps(&menu), 5);
    menu.click((40, 73));
    assert_eq!(laps(&menu), 3);
    menu.wheel(1.0);
    assert_eq!(laps(&menu), 5);
    menu.click((160, 111)); // "Empezar"
    comes_back(&mut menu);
}

#[test]
fn fullscreen_toggled_from_outside_is_remembered_and_the_scale_stays() {
    let folder = Folder::new("fullscreen");
    let mut menu = menu_with(&folder, |options| options.scale = Some(2));
    menu.press(Key::F(11));
    assert!(menu.ctx.window.fullscreen);
    assert!(
        folder
            .read("settings.json")
            .contains(r#""fullscreen": true"#)
    );
    menu.press(Key::F(11));
    assert_eq!(
        (menu.ctx.window.fullscreen, menu.ctx.window.scale),
        (false, Some(2))
    );
    // Inside a game it only lasts as long as the game.
    open(&mut menu, "duelo");
    menu.press(Key::Escape);
    open(&mut menu, "conduccion");
    menu.press(Key::Enter);
    load(&mut menu);
    menu.press(Key::F(11));
    leaves(&mut menu, &LEAVE);
    assert!(!menu.ctx.window.fullscreen);
    assert!(
        folder
            .read("settings.json")
            .contains(r#""fullscreen": false"#)
    );
}

#[test]
fn the_window_chosen_in_the_pause_of_a_game_stays_after_it() {
    let folder = Folder::new("pause-window");
    let mut menu = menu_with(&folder, |options| options.scale = Some(2));
    let window = |menu: &Menu| (menu.ctx.window.scale, menu.ctx.window.fullscreen);
    let game = |menu: &mut Menu, options: &[Key]| {
        open(menu, "conduccion");
        menu.press(Key::Enter);
        load(menu);
        menu.keys(&[Key::Escape, Key::Down, Key::Down, Key::Enter]);
        menu.frames(1);
        assert_eq!(menu.depth(), 3, "the options, over the pause");
        menu.keys(options);
        menu.keys(&[Key::Escape, Key::Escape]);
        leaves(menu, &LEAVE);
        menu.frames(1);
    };
    // Nothing touched: the size of the command line goes on.
    game(&mut menu, &[Key::Right]);
    assert_eq!(window(&menu), (Some(2), false));
    // The second section: the size, automatic until now, and full screen.
    game(&mut menu, &[Key::Right, Key::Down, Key::Right]);
    assert_eq!(window(&menu), (Some(1), false));
    game(&mut menu, &[Key::Right, Key::Down, Key::Down, Key::Right]);
    assert_eq!(window(&menu), (Some(1), true));
    let saved = Settings::load(&folder.0.join("settings.json"));
    assert_eq!((saved.scale, saved.fullscreen), window(&menu));
}

// -- training ------------------------------------------------------------------------------------

/// Open "Avanzado", which has every configuration. The first one is chosen.
fn advanced(menu: &mut Menu) {
    open(menu, "entrenar");
    menu.keys(&[Key::Down, Key::Enter]);
}

fn wait(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "waiting for {what}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Stops whatever the menu launched, however the test ends.
struct Stopped(Menu);

impl Drop for Stopped {
    fn drop(&mut self) {
        let mut screen = self.0.screen.0.borrow_mut();
        if let Some(job) = screen.job() {
            job.request_stop(SystemTime::now());
            let start = Instant::now();
            while job.running() && start.elapsed() < Duration::from_secs(30) {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

fn running(menu: &Menu) -> bool {
    menu.screen
        .0
        .borrow_mut()
        .job()
        .is_some_and(|job| job.running())
}

/// The files of the trainings launched from this folder.
fn launched(folder: &Folder, ending: &str) -> usize {
    fs::read_dir(folder.0.join("logs"))
        .into_iter()
        .flatten()
        .filter(|entry| {
            let path = entry.as_ref().unwrap().path();
            path.extension().is_some_and(|e| e == ending)
        })
        .count()
}

/// A menu with a training that would last for hours, back on the main list.
fn training(folder: &Folder) -> Stopped {
    config(folder, "mini", 200_000_000);
    let mut menu = Stopped(menu(folder));
    advanced(&mut menu.0);
    menu.0.press(Key::Enter);
    assert!(menu.0.message().is_some(), "a long training asks");
    menu.0.press(Key::Enter);
    assert!(running(&menu.0));
    menu.0.keys(&[Key::Escape, Key::Escape]);
    menu
}

#[test]
fn looking_around_the_training_page_never_starts_a_training() {
    let folder = Folder::new("looking");
    config(&folder, "mini", 1000);
    let mut menu = menu(&folder);
    open(&mut menu, "entrenar");
    menu.keys(&[Key::Down, Key::Up, Key::Space, Key::Char('p')]);
    assert_eq!(menu.message().unwrap().0, "Nada que parar");
    menu.press(Key::Enter);
    for key in ['v', 'o'] {
        menu.press(Key::Char(key));
        assert_eq!(menu.message().unwrap().0, "Aún no hay entrenamientos");
        menu.press(Key::Enter);
    }
    menu.press(Key::Escape);
    assert!(menu.opened.borrow().is_empty());
    assert_eq!(launched(&folder, "log"), 0);
}

#[test]
fn the_first_thing_to_train_is_a_circuit_and_those_it_cannot_learn_say_why() {
    let folder = Folder::new("learn");
    let tracks = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
    for name in ["ejemplo", "ocho"] {
        let text = fs::read_to_string(tracks.join(format!("{name}.json"))).unwrap();
        folder.write(&format!("tracks/{name}.json"), &text);
    }
    let mut menu = menu(&folder);
    open(&mut menu, "entrenar");
    menu.press(Key::Enter);
    assert_eq!(menu.page(), "track");
    let offered = cards(&mut menu);
    let files = ["file:tracks/ejemplo.json", "file:tracks/ocho.json"];
    let ours = ["harbor", "canyon", "plateau"];
    assert_eq!(offered[..3], ours);
    assert_eq!(offered[3..], [files[0], files[1], "random", "eval:1"]);
    // The AI is not trained on any of the evaluation ones.
    while menu.screen.0.borrow().chosen() != Some("eval:1") {
        menu.press(Key::Right);
    }
    for chosen in ["eval:1", "eval:2", "eval:3"] {
        assert_eq!(menu.screen.0.borrow().chosen(), Some(chosen));
        menu.press(Key::Enter);
        let (title, text) = menu.message().unwrap();
        assert_eq!(title, "No disponible");
        assert_eq!(text, "La IA no se entrena en los de evaluación.");
        menu.keys(&[Key::Enter, Key::PageUp]);
    }
    while menu.screen.0.borrow().chosen() != Some(files[1]) {
        menu.press(Key::Right);
    }
    menu.press(Key::Enter);
    let (title, text) = menu.message().unwrap();
    assert_eq!(title, "No disponible");
    assert_eq!(text, "La IA no aprende circuitos con cruces.");
    menu.keys(&[Key::Enter, Key::Escape]);
    assert_eq!(menu.page(), "train");
}

#[test]
fn a_long_training_asks_and_escape_cancels() {
    let folder = Folder::new("long");
    config(&folder, "larga", 200_000_000);
    let mut menu = menu(&folder);
    advanced(&mut menu);
    menu.press(Key::Enter);
    let (title, text) = menu.message().unwrap();
    assert_eq!(title, "Entrenamiento largo");
    assert!(text.contains("tarda unos"), "{text}");
    menu.press(Key::Escape);
    assert!(menu.message().is_none() && launched(&folder, "log") == 0);
}

#[test]
fn a_configuration_that_does_not_load_is_listed_and_cannot_be_launched() {
    let folder = Folder::new("broken");
    folder.write(
        "configs/rota.yaml",
        "name: x\ntotal_steps: [1, 2\nn_envs: 1\n",
    );
    let mut menu = menu(&folder);
    advanced(&mut menu);
    menu.press(Key::Enter);
    let (title, text) = menu.message().unwrap();
    assert_eq!(title, "No se puede lanzar");
    assert!(
        text.starts_with("rota.yaml: configuración no válida"),
        "{text}"
    );
    assert!(text.contains("línea"), "{text}");
    assert_eq!(launched(&folder, "log"), 0);
}

#[test]
fn a_training_is_launched_shown_opened_and_stopped() {
    let folder = Folder::new("launch");
    config(&folder, "mini", 100_000_000);
    let mut menu = Stopped(menu(&folder));
    let menu_ = &mut menu.0;
    advanced(menu_);
    menu_.press(Key::Enter);
    assert!(running(menu_) && launched(&folder, "log") == 1);
    // A second launch is refused while it runs.
    menu_.press(Key::Enter);
    assert_eq!(
        menu_.message().unwrap().1,
        "Ya hay un entrenamiento en marcha"
    );
    menu_.press(Key::Enter);
    wait("the run folder", || {
        let mut screen = menu_.screen.0.borrow_mut();
        screen.job().unwrap().run().is_some()
    });
    menu_.press(Key::Char('o'));
    assert_eq!(menu_.opened.borrow().len(), 1);
    // The live view opens on top and leaving it leaves the training running.
    menu_.press(Key::Char('v'));
    load(menu_);
    assert_eq!(menu_.depth(), 2);
    menu_.press(Key::Escape);
    assert_eq!((menu_.depth(), menu_.page()), (1, "train"));
    assert!(running(menu_));
    menu_.press(Key::Char('p'));
    assert_eq!(launched(&folder, "stop"), 1);
    wait("the trainer to stop", || !running(menu_));
}

#[test]
fn leaving_with_a_training_asks_and_can_leave_it_running() {
    let folder = Folder::new("leave");
    let mut menu = training(&folder);
    let menu_ = &mut menu.0;
    open(menu_, "salir");
    let (title, text) = menu_.message().unwrap();
    assert_eq!(title, "Entrenamiento en marcha");
    assert!(text.starts_with("Entrenando: mini"), "{text}");
    menu_.press(Key::Escape);
    assert!(menu_.message().is_none() && !menu_.is_over() && launched(&folder, "stop") == 0);
    menu_.request_quit(); // the close button asks too
    assert!(menu_.message().is_some() && !menu_.is_over());
    menu_.keys(&[Key::Right, Key::Enter]); // "Dejar corriendo"
    assert!(menu_.is_over() && running(menu_) && launched(&folder, "stop") == 0);
}

#[test]
fn stop_and_leave_waits_for_the_trainer_to_save() {
    let folder = Folder::new("stop-and-leave");
    let mut menu = training(&folder);
    let menu_ = &mut menu.0;
    menu_.request_quit();
    menu_.press(Key::Enter); // "Parar y salir", the first button
    assert_eq!(launched(&folder, "stop"), 1);
    assert!(!menu_.is_over(), "not yet: it is saving");
    wait("the menu to close", || {
        menu_.frames(1);
        menu_.is_over()
    });
    assert!(!running(menu_));
}

#[test]
fn the_window_closed_inside_a_game_still_asks_about_the_training() {
    let folder = Folder::new("close-game");
    let mut menu = training(&folder);
    let menu_ = &mut menu.0;
    open(menu_, "conduccion");
    menu_.press(Key::Enter);
    load(menu_);
    menu_.request_quit();
    assert_eq!((menu_.depth(), menu_.is_over()), (1, false));
    assert_eq!(menu_.message().unwrap().0, "Entrenamiento en marcha");
}

#[test]
fn a_training_of_an_earlier_session_is_adopted() {
    let folder = Folder::new("adopt");
    let earlier = training(&folder);
    // The trainer is there to be adopted once it holds its lock, before it names its run.
    wait("the trainer to start", || {
        let mut screen = earlier.0.screen.0.borrow_mut();
        screen.job().and_then(|job| job.run()).is_some()
    });
    let mut later = menu(&folder);
    assert!(running(&later));
    open(&mut later, "entrenar");
    later.press(Key::Enter);
    assert_eq!(
        later.message().unwrap().1,
        "Ya hay un entrenamiento en marcha"
    );
    later.keys(&[Key::Enter, Key::Char('p')]);
    assert_eq!(launched(&folder, "stop"), 1);
    wait("the trainer to stop", || !running(&later));
    drop(earlier);
}
