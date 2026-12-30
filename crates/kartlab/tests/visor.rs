//! The exhibition viewer, driven without a window: one frame is one physics step.

#[path = "../../kart-render/tests/common/mod.rs"]
mod common;

use std::cell::{Ref, RefCell, RefMut};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;

use kart_core::kart::DT;
use kart_core::rng::Rng;
use kart_core::track::Track;
use kart_core::tracksets::{resolve_track, showcase_track};
use kart_render::palette::Variant;
use kart_render::surface::Surface;
use kart_train::policy::{Policy, SavedPolicy};
use kart_train::run::RunPaths;
use kartlab::app::{Activity, Context, Event, Key, Stage};
use kartlab::paths::Paths;
use kartlab::play::drivers::PolicyDriver;
use kartlab::play::keys::{Action, Keys};
use kartlab::play::pilots;
use kartlab::play::sabotage::Trick;
use kartlab::play::settings::Settings;
use kartlab::play::standings::{DIFFICULTIES, HumanRace, RaceOptions};
use kartlab::play::tips::{Learned, Tip};
use kartlab::screens::viewer::{Mode, Show, ViewerOptions, ViewerScreen, bar, help};
use kartlab::sound::{Cue, Music};

const VERSIONS: [u64; 4] = [0, 10_000, 30_000, 100_000];

/// A temporary folder with a run in it, removed when the test ends.
struct Run {
    home: PathBuf,
    paths: RunPaths,
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.home);
    }
}

/// A policy that follows the road at a gentle pace.
fn policy() -> SavedPolicy {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/policy.json");
    SavedPolicy::load(&file).unwrap()
}

fn run(name: &str) -> Run {
    let home = std::env::temp_dir().join(format!("kartlab-viewer-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&home);
    let paths = RunPaths {
        root: home.join("2026-01-01_0000_test"),
    };
    fs::create_dir_all(paths.checkpoints()).unwrap();
    fs::write(paths.config(), "name: test\nenv:\n  track: harbor\n").unwrap();
    for steps in VERSIONS {
        let mut saved = policy();
        saved.steps = steps;
        saved.save(&paths.checkpoint(steps)).unwrap();
    }
    policy().save(&paths.best_model()).unwrap();
    let mut metrics = "steps,ep_rew_mean\n".to_owned();
    for steps in VERSIONS {
        metrics.push_str(&format!("{steps},{}\n", steps / 10));
    }
    fs::write(paths.metrics(), metrics).unwrap();
    Run { home, paths }
}

fn options(run: &Run, mode: Option<Mode>) -> ViewerOptions {
    ViewerOptions {
        mode,
        ..ViewerOptions::new(run.paths.clone(), showcase_track("harbor").unwrap())
    }
}

/// The screen on a stage, still within reach of the test.
struct OnStage(Rc<RefCell<ViewerScreen>>);

impl Activity for OnStage {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        self.0.borrow_mut().event(event, ctx);
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        self.0.borrow_mut().frame(canvas, ctx);
    }
}

struct Viewer {
    stage: Stage,
    screen: Rc<RefCell<ViewerScreen>>,
}

impl Viewer {
    fn open(options: ViewerOptions) -> Self {
        let screen = Rc::new(RefCell::new(ViewerScreen::new(options).unwrap()));
        let stage = Stage::new(Box::new(OnStage(screen.clone())), false);
        Self { stage, screen }
    }

    fn frames(&mut self, count: usize) -> &mut Self {
        self.stage.frames(count);
        self
    }

    fn press(&mut self, key: Key) -> &mut Self {
        self.stage.press(key);
        self
    }

    fn hold(&mut self, key: Key) {
        self.stage.event(&Event::KeyDown(key));
    }

    fn release(&mut self, key: Key) {
        self.stage.event(&Event::KeyUp(key));
    }

    fn get(&self) -> Ref<'_, ViewerScreen> {
        self.screen.borrow()
    }

    fn get_mut(&self) -> RefMut<'_, ViewerScreen> {
        self.screen.borrow_mut()
    }

    fn mode(&self) -> Option<Mode> {
        self.get().show().mode()
    }

    fn colours(&self) -> usize {
        let canvas = &self.stage.canvas;
        let mut seen: Vec<u32> = (0..canvas.height())
            .flat_map(|y| canvas.row(y).to_vec())
            .collect();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    }

    fn with_driver<T>(&self, read: impl FnOnce(&PolicyDriver) -> T) -> T {
        let screen = self.get();
        let driver = match screen.show() {
            Show::Title(scene) => scene.driver.as_ref(),
            Show::Watch(scene) => scene.driver.as_ref(),
            Show::Progression(scene) => scene.driver.as_ref(),
            Show::Race(scene) => scene.race.drivers.get(scene.focus),
            Show::Versus(scene) => scene.race.as_ref().map(|race| &race.drivers[0]),
        };
        read(driver.expect("a kart driven by the AI"))
    }

    fn shown(&self) -> u64 {
        self.with_driver(|driver| driver.version.steps)
    }

    fn time(&self) -> f64 {
        self.with_driver(|driver| driver.racer().time)
    }

    fn chosen(&self) -> usize {
        match self.get().show() {
            Show::Watch(scene) => scene.index,
            _ => panic!("not watching"),
        }
    }

    fn race<T>(&self, change: impl FnOnce(&mut HumanRace) -> T) -> T {
        match self.get_mut().show_mut() {
            Show::Versus(scene) => change(scene.race.as_mut().expect("a race")),
            _ => panic!("not racing"),
        }
    }

    /// The player is told to be going the wrong way round.
    fn wrong_way(&self) -> bool {
        match self.get().show() {
            Show::Versus(scene) => scene.wrong_way.age().is_some(),
            _ => panic!("not racing"),
        }
    }

    fn notice(&self) -> Option<String> {
        self.get().view().hud.notice().map(str::to_owned)
    }

    fn extra(&self) -> Vec<String> {
        self.get().hud_info().expect("a HUD").extra
    }
}

// -- the title screen -----------------------------------------------------------------------------

#[test]
fn the_best_model_drives_behind_the_title() {
    let run = run("title");
    let mut viewer = Viewer::open(options(&run, None));
    viewer.frames(150);
    assert_eq!(viewer.mode(), None);
    assert!(viewer.time() > 1.0);
    assert!(viewer.colours() > 16);
}

#[test]
fn the_title_picks_a_mode_and_any_key_but_a_modifier_starts_it() {
    let run = run("menu");
    let mut viewer = Viewer::open(options(&run, None));
    viewer.frames(5);
    viewer.press(Key::Down);
    assert_eq!(viewer.get().title_entry().name, "Carrera de versiones");
    viewer.press(Key::Down).press(Key::Down);
    assert_eq!(viewer.get().title_entry().name, "Ver a la IA");
    for key in [Key::Shift, Key::Ctrl, Key::Alt, Key::F(5), Key::Other] {
        viewer.press(key);
    }
    viewer.frames(60);
    assert_eq!(viewer.mode(), None);
    viewer.press(Key::Up).press(Key::Enter).frames(60);
    assert_eq!(viewer.mode(), Some(Mode::Progression));
}

#[test]
fn a_click_starts_the_chosen_mode_once_the_help_is_gone() {
    let run = run("click");
    let mut viewer = Viewer::open(options(&run, None));
    viewer.press(Key::Char('h'));
    viewer.stage.click((10, 10));
    viewer.frames(60);
    assert!(!viewer.get().help_open());
    assert_eq!(viewer.mode(), None);
    viewer.stage.click((10, 10));
    viewer.frames(60);
    assert_eq!(viewer.mode(), Some(Mode::Watch));
}

#[test]
fn escape_goes_back_to_the_title_and_from_it_out() {
    let run = run("escape");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(5).press(Key::Escape).frames(60);
    assert_eq!(viewer.mode(), None);
    viewer.press(Key::Escape);
    assert!(viewer.stage.is_over());
}

#[test]
fn escape_returns_to_the_menu_that_opened_the_viewer() {
    let run = run("embedded");
    for mode in [Mode::Watch, Mode::Race, Mode::Progression, Mode::Versus] {
        let mut viewer = Viewer::open(ViewerOptions {
            embedded: true,
            ..options(&run, Some(mode))
        });
        viewer.frames(5).press(Key::Escape);
        if mode == Mode::Versus {
            // In a race it asks first: the last line leaves.
            assert!(viewer.get().paused() && !viewer.stage.is_over());
            viewer.press(Key::Up).press(Key::Enter);
        }
        assert!(viewer.stage.is_over(), "{mode:?}");
    }
}

// -- every mode ------------------------------------------------------------------------------------

#[test]
fn every_mode_drives_and_draws() {
    let run = run("modes");
    for mode in [Mode::Watch, Mode::Race, Mode::Progression, Mode::Versus] {
        let mut viewer = Viewer::open(options(&run, Some(mode)));
        viewer.frames(240);
        assert_eq!(viewer.mode(), Some(mode));
        assert!(viewer.colours() > 16, "{mode:?}");
        assert!(viewer.time() > 0.0, "{mode:?}");
        if let Show::Race(scene) = viewer.get().show() {
            assert_eq!(scene.race.drivers.len(), VERSIONS.len());
        }
    }
}

#[test]
fn m_goes_through_the_modes_of_the_title() {
    let run = run("cycle");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    for wanted in [Mode::Race, Mode::Progression, Mode::Watch] {
        viewer.press(Key::Char('m')).frames(40);
        assert_eq!(viewer.mode(), Some(wanted));
    }
}

// -- watching a version ----------------------------------------------------------------------------

#[test]
fn the_versions_are_changed_with_the_keys_the_wheel_and_the_bar() {
    let run = run("versions");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(120);
    assert_eq!(viewer.shown(), 100_000, "it starts on the last one");
    viewer.press(Key::Left).frames(60);
    assert_eq!(viewer.shown(), 30_000);
    assert!(viewer.time() < 1.5, "the new one starts at the line");
    viewer.press(Key::Home).frames(60);
    assert_eq!(viewer.shown(), 0);
    viewer.press(Key::Left);
    assert_eq!(viewer.chosen(), 0);
    viewer.press(Key::End).frames(60);
    assert_eq!(viewer.shown(), 100_000);
    viewer.stage.event(&Event::Wheel((0, 0), -1.0));
    viewer.frames(60);
    assert_eq!(viewer.shown(), 30_000);
    viewer.press(Key::PageUp);
    assert_eq!(viewer.chosen(), 0);
    viewer.press(Key::PageDown);
    assert_eq!(viewer.chosen(), 3);
    // The bar is narrower beside the brain panel.
    for brain in [true, false] {
        viewer.press(Key::Char('b'));
        let bar = bar(brain);
        for (step, x) in [(0, bar.x), (3, bar.right() - 1), (1, bar.x + bar.w / 3)] {
            viewer.stage.click((x, bar.y + bar.h / 2));
            assert_eq!(viewer.chosen(), step);
        }
    }
    viewer.stage.click((bar(false).x + 5, bar(false).y - 20));
    assert_eq!(viewer.chosen(), 1, "a click elsewhere chooses nothing");
}

#[test]
fn the_version_asked_for_is_the_closest_one() {
    let run = run("closest");
    let viewer = Viewer::open(ViewerOptions {
        version: Some(12_000),
        ..options(&run, Some(Mode::Watch))
    });
    assert_eq!(viewer.chosen(), 1);
}

/// The last version may be a worse one: the best is the first to be seen.
#[test]
fn watching_begins_with_the_best_version_if_it_is_among_them() {
    let run = run("best");
    let last = VERSIONS.len() - 1;
    for (best, chosen) in [(VERSIONS[1], 1), (VERSIONS[1] + 1, last)] {
        let mut model = policy();
        model.steps = best;
        model.save(&run.paths.best_model()).unwrap();
        let viewer = Viewer::open(options(&run, Some(Mode::Watch)));
        assert_eq!(viewer.chosen(), chosen, "{best}");
    }
}

#[test]
fn a_version_that_cannot_be_read_is_skipped_with_a_notice() {
    let run = run("broken");
    fs::write(run.paths.checkpoint(10_000), "not a model").unwrap();
    let mut viewer = Viewer::open(ViewerOptions {
        version: Some(0),
        ..options(&run, Some(Mode::Watch))
    });
    viewer.frames(5).press(Key::Right).frames(30);
    assert_eq!((viewer.shown(), viewer.chosen()), (0, 0));
    assert!(viewer.notice().is_some_and(|text| text.contains("10k")));
    viewer.hold(Key::Right);
    viewer.hold(Key::Right);
    viewer.frames(60);
    assert_eq!(viewer.shown(), 30_000);
}

#[test]
fn new_versions_of_a_training_run_are_announced() {
    let run = run("growing");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(10);
    policy().save(&run.paths.checkpoint(1_000_000)).unwrap();
    viewer.frames(60 * 5);
    assert_eq!(viewer.get().versions().len(), 5);
    assert_eq!(viewer.notice().as_deref(), Some("Hay versiones nuevas"));
}

// -- keys that are the same everywhere -------------------------------------------------------------

#[test]
fn pause_and_slow_motion_change_the_simulated_time_only() {
    let run = run("time");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(60);
    let near = |time: f64, steps: f64| (time - steps * DT).abs() < 2.0 * DT;
    assert!(near(viewer.time(), 60.0));
    viewer.press(Key::Char('p'));
    let stopped = viewer.time();
    viewer.frames(60);
    assert_eq!(viewer.time(), stopped);
    assert!(viewer.extra().contains(&"PAUSA".to_owned()));
    viewer.press(Key::Space);
    assert!(!viewer.get().paused());
    for (speed, steps, label) in [(0.5, 30.0, "0,5×"), (0.25, 15.0, "0,25×")] {
        viewer.press(Key::Char('s'));
        assert_eq!(viewer.get().speed(), speed);
        assert!(viewer.extra().contains(&format!("Cámara lenta: {label}")));
        let base = viewer.time();
        viewer.frames(60);
        assert!(near(viewer.time() - base, steps), "{speed}");
    }
    viewer.press(Key::Char('s'));
    assert_eq!(viewer.get().speed(), 1.0);
    assert_eq!(viewer.notice().as_deref(), Some("Velocidad normal"));
}

/// Every version comes in from black, and with the game paused it stayed there.
#[test]
fn a_version_chosen_with_the_progression_paused_is_seen() {
    let run = run("paused-progression");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Progression)));
    viewer.frames(150).press(Key::Char('p')).frames(1);
    let before = viewer.shown();
    viewer.press(Key::Right).frames(1);
    assert!(viewer.colours() < 4, "from black");
    viewer.frames(60);
    assert_ne!(viewer.shown(), before);
    assert!(viewer.colours() > 10, "{} colours", viewer.colours());
    assert!(viewer.get().paused() && viewer.time() == 0.0);
    // And it goes on from there without coming in again.
    viewer.press(Key::Char('p')).frames(1);
    assert!(viewer.colours() > 10 && viewer.time() > 0.0);
}

#[test]
fn a_mode_begins_running_even_if_the_one_before_was_paused() {
    let run = run("paused-mode");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Race)));
    viewer.frames(30).press(Key::Char('p')).frames(10);
    viewer.press(Key::Char('m')).frames(120);
    assert_eq!(viewer.mode(), Some(Mode::Progression));
    assert!(!viewer.get().paused() && viewer.time() > 0.0);
    assert!(viewer.colours() > 10);
}

#[test]
fn the_view_keys_change_the_camera_the_light_the_rays_and_the_rest() {
    let run = run("view");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(5);
    let camera = viewer.get().view().camera();
    viewer.press(Key::Char('c'));
    assert_eq!(viewer.get().view().camera(), camera.next());
    viewer.press(Key::Char('v'));
    assert_eq!(viewer.get().view().variant(), Variant::Sunset);
    assert_eq!(viewer.notice().as_deref(), Some("Luz: atardecer"));
    viewer.press(Key::Char('g'));
    assert!(viewer.get().view().world.rays.is_some());
    viewer.press(Key::F(3));
    assert!(viewer.get().view().diagnostics);
    let timed = viewer
        .get()
        .view()
        .timings()
        .iter()
        .any(|t| t.0 == "simulación");
    assert!(timed);
    viewer.press(Key::Char('l'));
    assert!(viewer.get().view().world.light_mode());
    assert_eq!(viewer.get().view().target_fps(), 30.0);
    viewer.press(Key::Char('h'));
    assert!(viewer.get().help_open());
    viewer.press(Key::Escape).frames(60);
    assert!(!viewer.get().help_open());
    assert_eq!(viewer.mode(), Some(Mode::Watch), "Esc closed the help only");
}

#[test]
fn the_track_keys_change_the_circuit_and_keep_the_settings() {
    let run = run("tracks");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer
        .press(Key::Char('v'))
        .press(Key::Char('l'))
        .press(Key::F(3));
    for (key, name) in [
        ('2', "Cañón"),
        ('3', "Meseta"),
        ('1', "Puerto"),
        ('e', "Evaluación 1"),
        ('e', "Evaluación 2"),
    ] {
        viewer.frames(30).press(Key::Char(key));
        assert_eq!(viewer.get().track().name, name);
        assert_eq!(viewer.notice().as_deref(), Some(name));
        assert!(viewer.time() < 0.1, "the kart starts again");
    }
    viewer.press(Key::Char('n'));
    assert!(
        viewer
            .get()
            .track()
            .seed
            .is_some_and(|seed| seed < 1_000_000)
    );
    let screen = viewer.get();
    let view = screen.view();
    assert_eq!(view.variant(), Variant::Sunset);
    assert!(view.world.light_mode() && view.diagnostics && !view.auto_light);
}

#[test]
fn with_a_player_a_notice_is_shown_before_a_track_is_built() {
    let run = run("loading");
    let screen = ViewerScreen::new(options(&run, Some(Mode::Watch))).unwrap();
    let screen = Rc::new(RefCell::new(screen));
    let mut stage = Stage::new(Box::new(OnStage(screen.clone())), true);
    stage.frames(5);
    stage.press(Key::Char('2'));
    assert_eq!(screen.borrow().track().name, "Puerto", "the notice first");
    stage.frames(1);
    assert_eq!(screen.borrow().track().name, "Cañón");
}

// -- the race of versions --------------------------------------------------------------------------

#[test]
fn the_race_counts_down_and_the_camera_goes_from_kart_to_kart() {
    let run = run("race");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Race)));
    viewer.frames(30);
    let focus = |viewer: &Viewer| match viewer.get().show() {
        Show::Race(race) => race.focus,
        _ => panic!("not racing"),
    };
    assert_eq!(viewer.time(), 0.0);
    assert!(viewer.get().karts().iter().all(|kart| kart.label.is_none()));
    assert_eq!(focus(&viewer), 0);
    viewer.press(Key::Left);
    assert_eq!(focus(&viewer), 1);
    viewer.press(Key::Right).press(Key::Right);
    assert_eq!(focus(&viewer), VERSIONS.len() - 1);
    viewer.frames(200);
    assert!(viewer.time() > 0.0);
    let karts = viewer.get().karts();
    assert!(karts.iter().all(|kart| kart.label.is_some()));
    assert_eq!(karts.iter().filter(|kart| !kart.ghost).count(), 1);
}

#[test]
fn one_lap_is_not_called_laps() {
    let run = run("onelap");
    for mode in [Mode::Race, Mode::Versus] {
        let mut viewer = Viewer::open(ViewerOptions {
            laps: 1,
            versus: RaceOptions {
                laps: 1,
                ..options(&run, None).versus
            },
            ..options(&run, Some(mode))
        });
        viewer.frames(30);
        let text = viewer.extra().join(" ");
        assert!(
            text.contains("1 vuelta") && !text.contains("1 vueltas"),
            "{text}"
        );
    }
}

// -- the brain panel -------------------------------------------------------------------------------

/// Which karts of the race are computing V(s).
fn tracking(viewer: &Viewer) -> Vec<bool> {
    match viewer.get().show() {
        Show::Race(scene) => {
            let drivers = scene.race.drivers.iter();
            drivers.map(PolicyDriver::tracking).collect()
        }
        _ => panic!("not racing"),
    }
}

#[test]
fn the_value_is_only_computed_while_the_panel_is_open() {
    let run = run("brain");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(30);
    let values = |viewer: &Viewer| viewer.with_driver(|d| (d.tracking(), d.values.len()));
    assert_eq!(values(&viewer), (false, 0));
    viewer.press(Key::Char('b')).frames(120);
    assert!(values(&viewer).0 && values(&viewer).1 > 5);
    let timed = |viewer: &Viewer| {
        viewer
            .get()
            .view()
            .timings()
            .iter()
            .any(|t| t.0 == "cerebro")
    };
    assert!(timed(&viewer));
    viewer.press(Key::Char('b')).frames(5);
    assert_eq!(values(&viewer), (false, 0));
    assert!(!timed(&viewer));
}

#[test]
fn the_panel_follows_the_kart_the_camera_follows() {
    let run = run("brainrace");
    let mut viewer = Viewer::open(ViewerOptions {
        brain: true,
        ..options(&run, Some(Mode::Race))
    });
    viewer.frames(240);
    assert_eq!(tracking(&viewer), [true, false, false, false]);
    viewer.press(Key::Left).frames(5);
    assert_eq!(tracking(&viewer), [false, true, false, false]);
}

#[test]
fn the_title_has_no_panel() {
    let run = run("braintitle");
    let mut viewer = Viewer::open(ViewerOptions {
        brain: true,
        ..options(&run, None)
    });
    viewer.frames(30);
    assert!(!viewer.with_driver(PolicyDriver::tracking));
}

// -- panels never cover each other -----------------------------------------------------------------

#[test]
fn panels_keep_clear_of_each_other_and_notices_of_them_all() {
    let run = run("panels");
    let mut checked = 0;
    for mode in [Mode::Watch, Mode::Race, Mode::Progression, Mode::Versus] {
        let mut viewer = Viewer::open(options(&run, Some(mode)));
        for frames in [60, 40, 120] {
            // A key that makes the viewer say something.
            viewer.press(Key::Char('g')).frames(frames);
            let screen = viewer.get();
            let hud = &screen.view().hud;
            let panels = hud.reserved();
            for (i, a) in panels.iter().enumerate() {
                for b in &panels[i + 1..] {
                    assert!(!a.overlaps(b), "{mode:?} {frames}: {a:?} {b:?}");
                }
            }
            if let Some(notice) = hud.notice_rect() {
                for panel in panels {
                    assert!(!notice.overlaps(panel), "{mode:?} {frames}: {panel:?}");
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 8, "{checked}");
}

#[test]
fn the_help_fits_the_canvas() {
    let mut worst = Keys::default();
    worst.assign(Action::Left, Key::Char('ñ')).unwrap();
    for (race, keys) in [
        (false, Keys::default()),
        (true, Keys::default()),
        (true, worst),
    ] {
        let plate = help::plate(race, &keys);
        assert!(plate.width() <= 320 && plate.height() <= 180);
    }
}

// -- what the Python version did not have ----------------------------------------------------------

fn tricks(viewer: &Viewer) -> Vec<Trick> {
    viewer.with_driver(|driver| driver.sabotage.active().collect())
}

#[test]
fn the_senses_of_the_ai_are_spoilt_only_with_the_brain_panel_open() {
    let run = run("sabotage");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(5).press(Key::Char('4'));
    assert_eq!(tricks(&viewer), []);
    assert_eq!(
        viewer.notice().as_deref(),
        Some("Pulsa B para sabotear a la IA")
    );
    viewer.press(Key::Char('b')).frames(30);
    viewer.press(Key::Char('4')).press(Key::Char('7'));
    let both = [Trick::BlindLeft, Trick::SlowReflexes];
    assert_eq!(tricks(&viewer), both);
    viewer.frames(20).press(Key::Char('7'));
    assert_eq!(tricks(&viewer), [Trick::BlindLeft]);

    // Another version drives with the same trouble, and so does this one from the start.
    viewer.press(Key::Char('7')).press(Key::Left).frames(60);
    assert_eq!(viewer.shown(), 30_000);
    assert_eq!(tricks(&viewer), both);
    viewer.press(Key::Char('r'));
    assert_eq!(tricks(&viewer), both);
    viewer.press(Key::Char('0'));
    assert_eq!(tricks(&viewer), []);

    // Closing the panel, another circuit and another mode give everything back.
    for leave in ['b', '2', 'm'] {
        if !viewer.with_driver(PolicyDriver::tracking) {
            viewer.press(Key::Char('b'));
        }
        viewer.press(Key::Char('5'));
        assert_eq!(tricks(&viewer), [Trick::BlindRight], "{leave}");
        viewer.press(Key::Char(leave)).frames(60);
        assert_eq!(tricks(&viewer), [], "{leave}");
    }
    assert_eq!(viewer.mode(), Some(Mode::Race));
    viewer.press(Key::Char('4'));
    assert_eq!(tricks(&viewer), []);
}

#[test]
fn every_circuit_has_its_rival() {
    let usual = run("rivals");
    let untrained = SavedPolicy {
        steps: 0,
        policy: Policy::new(18, 2, &[], 0.0, &mut Rng::new(0)),
        reward_scale: None,
    };
    untrained.save(&usual.paths.best_model()).unwrap();
    let plateau = showcase_track("plateau").unwrap();
    let paths = Paths::new(&usual.home);
    let learned = RunPaths {
        root: pilots::folder(&paths, &plateau).join("2026-01-01_0000_aprende"),
    };
    fs::create_dir_all(learned.checkpoints()).unwrap();
    fs::write(learned.config(), "name: aprende\n").unwrap();
    policy().save(&learned.checkpoint(8_000)).unwrap();
    policy().save(&learned.best_model()).unwrap();

    let race = |track: &str, pilots: Option<Paths>| {
        Viewer::open(ViewerOptions {
            track: showcase_track(track).unwrap(),
            pilots,
            ..options(&usual, Some(Mode::Versus))
        })
    };
    let specialist = Some("Rival: especialista de este circuito");
    let mut viewer = race("plateau", Some(paths.clone()));
    viewer.frames(5);
    assert_eq!(viewer.get().run(), &learned);
    assert_eq!(viewer.notice().as_deref(), specialist);

    // M does not lead out of this race, nor into it.
    viewer.press(Key::Char('m')).frames(60);
    assert_eq!(viewer.mode(), Some(Mode::Versus));

    let mut viewer = race("harbor", Some(paths));
    viewer.frames(5);
    assert_eq!(viewer.get().run(), &usual.paths);
    let notice = viewer.notice().unwrap();
    assert!(
        notice.starts_with("La IA no sabe este circuito"),
        "{notice}"
    );

    // One asked for by name races everywhere.
    let viewer = race("plateau", None);
    assert_eq!((viewer.get().run(), viewer.notice()), (&usual.paths, None));
}

#[test]
fn j_lets_the_swarm_loose_over_the_progression() {
    let run = run("swarm");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Progression)));
    viewer.frames(30).press(Key::Right).frames(30);
    assert_eq!(viewer.shown(), 10_000);
    let time = viewer.time();
    viewer.press(Key::Char('j'));
    assert_eq!(viewer.stage.depth(), 2);
    viewer.frames(60).press(Key::Char('j'));
    assert_eq!(viewer.stage.depth(), 1);
    assert_eq!(viewer.shown(), 10_000);
    assert!(viewer.time() - time < 1.5 * DT, "it stood still meanwhile");
    viewer.press(Key::Char('m')).frames(60);
    viewer.press(Key::Char('j'));
    assert_eq!(
        (viewer.mode(), viewer.stage.depth()),
        (Some(Mode::Watch), 1)
    );
}

#[test]
fn the_countdown_the_engine_the_bumps_and_the_laps_are_heard() {
    let run = run("sound");
    let mut viewer = Viewer::open(options(&run, None));
    viewer.frames(30);
    assert!(
        !viewer.stage.ctx.sound.current_ride().engine,
        "the title is quiet"
    );

    for mode in [Mode::Race, Mode::Versus] {
        let mut viewer = Viewer::open(options(&run, Some(mode)));
        viewer.frames(200);
        assert!(viewer.stage.ctx.sound.current_ride().engine);
        let beeps = [Cue::Count, Cue::Count, Cue::Count, Cue::Go];
        assert_eq!(viewer.stage.ctx.sound.heard, beeps, "{mode:?}");
        viewer.press(Key::Char('p')).frames(2);
        assert!(!viewer.stage.ctx.sound.current_ride().engine, "paused");
    }

    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(181 + 250);
    viewer.stage.ctx.sound.heard.clear();
    // On top of a rival that comes the other way.
    viewer.race(|race| {
        let mut kart = race.drivers[0].racer().kart;
        (kart.vx, kart.vy) = (-kart.vx, -kart.vy);
        kart.x += 0.5;
        race.human.kart = kart;
    });
    viewer.frames(10);
    let heard = &viewer.stage.ctx.sound.heard;
    assert!(
        matches!(heard[..], [Cue::Bump(how_hard)] if how_hard > 0.5),
        "{heard:?}"
    );

    let mut two_laps = options(&run, Some(Mode::Versus));
    two_laps.versus.laps = 2;
    let mut viewer = Viewer::open(two_laps);
    viewer.frames(1);
    viewer.race(|race| race.autopilot_on = true);
    viewer.frames(182);
    viewer.stage.ctx.sound.heard.clear();
    let mut laps = Vec::new();
    for _ in 0..10_000 {
        viewer.frames(1);
        let heard = std::mem::take(&mut viewer.stage.ctx.sound.heard);
        laps.extend(heard.into_iter().filter(|cue| !matches!(cue, Cue::Bump(_))));
        if laps.last() == Some(&Cue::Finish) {
            break;
        }
    }
    assert_eq!(laps, [Cue::LastLap, Cue::Finish]);
}

// -- the race against the AI -----------------------------------------------------------------------

#[test]
fn the_mode_panel_shows_for_the_countdown_and_the_help_but_not_under_the_pause() {
    let run = run("vspanels");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(5);
    assert_eq!(viewer.notice(), None, "the panel already says what this is");
    viewer.frames(95);
    let panel = |viewer: &Viewer| {
        let info = viewer.get().hud_info().unwrap();
        assert!(!info.lap_panel);
        info.label_panel
    };
    assert!(panel(&viewer));
    viewer.frames(100);
    assert!(!panel(&viewer));
    viewer.press(Key::Char('h'));
    assert!(panel(&viewer));
    viewer.press(Key::Char('h'));
    assert!(!panel(&viewer));
    viewer.press(Key::Char('p'));
    assert!(!panel(&viewer));
}

/// How far the others are, where they are and where the player is.
#[test]
fn the_panels_of_a_race_look_as_recorded() {
    let run = run("vspicture");
    let mut night = options(&run, Some(Mode::Versus));
    night.variant = Variant::Night;
    for (name, options, frames) in [
        ("vsai_race.png", options(&run, Some(Mode::Versus)), 700),
        ("vsai_race_night.png", night, 480),
    ] {
        let mut viewer = Viewer::open(options);
        viewer.frames(1);
        viewer.race(|race| race.autopilot_on = true);
        viewer.frames(frames);
        common::assert_picture(&viewer.stage.canvas, name, 0);
    }
}

#[test]
fn going_the_wrong_way_is_said_in_a_race_too() {
    let run = run("vswrongway");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(200);
    viewer.race(|race| race.human.kart.heading += std::f64::consts::PI);
    viewer.hold(Key::Up);
    viewer.frames(60);
    assert!(!viewer.wrong_way());
    viewer.frames(60);
    assert!(viewer.wrong_way());
    viewer.race(|race| race.human.kart.heading += std::f64::consts::PI);
    viewer.frames(1);
    assert!(!viewer.wrong_way());
}

/// The race has its own, and looking at the AI that of the menu.
#[test]
fn the_music_goes_with_what_is_on_screen() {
    let run = run("music");
    let playing = |viewer: &Viewer| viewer.stage.ctx.sound.current_music();
    let mut watch = Viewer::open(options(&run, Some(Mode::Watch)));
    watch.frames(2);
    assert_eq!(playing(&watch), Music::Calm);
    let mut race = options(&run, Some(Mode::Versus));
    race.versus.laps = 1;
    let mut race = Viewer::open(race);
    race.frames(100);
    assert_eq!(playing(&race), Music::Silence);
    race.frames(100);
    assert_eq!(playing(&race), Music::Race, "one lap is not a last lap");
    race.press(Key::Char('p'));
    assert_eq!(playing(&race), Music::Silence);
}

/// Only the player steps on it by hand: the autopilot leaves when it is told to.
#[test]
fn a_race_starts_with_a_turbo_too() {
    let run = run("vslaunch");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(170);
    viewer.stage.ctx.sound.heard.clear();
    viewer.hold(Key::Up);
    viewer.frames(4);
    assert_eq!(viewer.stage.ctx.sound.heard, [Cue::Charge(3)]);
    let sparks = viewer.get().karts()[0].drift.unwrap();
    assert!(sparks.active && !viewer.race(|race| race.drift.active));
    viewer.frames(10);
    assert!(viewer.race(|race| race.drift.pushing()));
    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(1);
    viewer.race(|race| race.autopilot_on = true);
    viewer.frames(170);
    viewer.hold(Key::Up);
    viewer.frames(20);
    assert_eq!(viewer.race(|race| race.drift.push_id), 0);
}

/// The race says it too, and writes down what the player has done.
#[test]
fn a_beginner_is_told_how_to_go_during_the_countdown() {
    let run = run("vstips");
    let paths = Paths::new(&run.home);
    let mut beginner = options(&run, Some(Mode::Versus));
    beginner.home = Some(paths.clone());
    beginner.tips_done = Learned::default();
    let mut viewer = Viewer::open(beginner);
    viewer.frames(60);
    common::assert_picture(&viewer.stage.canvas, "vsai_tip.png", 0);
    let known = || {
        Settings::load(&paths.settings())
            .tips_done
            .has(Tip::Throttle)
    };
    assert!(!known());
    viewer.hold(Key::Up);
    viewer.frames(200);
    assert!(known());
}

#[test]
fn the_player_drives_with_the_arrows_or_wasd_and_s_brakes() {
    let run = run("vsdrive");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(5);
    viewer.hold(Key::Char('w'));
    viewer.frames(60);
    assert_eq!(viewer.race(|race| race.human.speed()), 0.0, "counting down");
    viewer.frames(180);
    assert!(viewer.race(|race| race.human.speed()) > 5.0);
    viewer.hold(Key::Left);
    viewer.hold(Key::Shift);
    viewer.frames(30);
    assert_eq!(viewer.race(|race| race.controls), (1.0, 1.0));
    assert!(viewer.race(|race| race.drift.hold));
    viewer.release(Key::Char('w'));
    viewer.release(Key::Left);
    viewer.hold(Key::Right);
    viewer.hold(Key::Char('s'));
    viewer.frames(1);
    assert_eq!(viewer.race(|race| race.controls), (-1.0, -1.0));
    assert_eq!(viewer.get().speed(), 1.0, "no slow motion here");
    viewer.release(Key::Shift);
    viewer.frames(1);
    assert!(!viewer.race(|race| race.drift.hold));
    viewer.hold(Key::Space);
    viewer.frames(1);
    assert!(viewer.race(|race| race.drift.hold) && !viewer.get().paused());
    viewer.race(|race| race.autopilot_on = true);
    let label = viewer.get().hud_info().unwrap().label;
    assert_eq!(label, "Piloto automático");
}

#[test]
fn a_race_pauses_and_the_keys_beside_the_wheel_do_nothing() {
    let run = run("vspause");
    let mut viewer = Viewer::open(options(&run, Some(Mode::Versus)));
    viewer.frames(240);
    let steps = |viewer: &Viewer| viewer.race(|race| race.steps);
    let before = steps(&viewer);
    for key in [Key::Tab, Key::Space] {
        viewer.press(key);
    }
    for key in ['r', 'e', 'n', '1', '2', '3'] {
        viewer.press(Key::Char(key));
    }
    assert_eq!(steps(&viewer), before + 8, "one step a key");
    assert_eq!(viewer.get().track().name, "Puerto");
    assert!(viewer.race(|race| !race.autopilot_on));

    for pause in [Key::Escape, Key::Char('p')] {
        let before = steps(&viewer);
        viewer.press(pause).frames(20);
        assert!(viewer.get().paused() && steps(&viewer) == before);
        viewer.press(pause).frames(20);
        assert!(!viewer.get().paused() && steps(&viewer) > before);
    }
    viewer.stage.focus(false);
    assert!(viewer.get().paused());
    viewer.press(Key::Down).press(Key::Enter);
    assert!(!viewer.get().paused() && steps(&viewer) == 0, "it restarts");

    // The help stops it too, in every mode.
    for mode in [Mode::Versus, Mode::Watch] {
        let mut viewer = Viewer::open(options(&run, Some(mode)));
        viewer.frames(240).press(Key::Char('h'));
        let places = |viewer: &Viewer| -> Vec<(f64, f64)> {
            let karts = viewer.get().karts();
            karts.iter().map(|k| (k.kart.x, k.kart.y)).collect()
        };
        let before = places(&viewer);
        viewer.frames(20);
        assert_eq!(places(&viewer), before, "{mode:?}");
    }
    // Looking away does not stop the AI when nobody else drives.
    let mut viewer = Viewer::open(options(&run, Some(Mode::Watch)));
    viewer.frames(20);
    viewer.stage.focus(false);
    assert!(!viewer.get().paused());
}

#[test]
fn enter_races_again_once_the_results_are_out() {
    let run = run("vsresults");
    let mut viewer = Viewer::open(ViewerOptions {
        versus: RaceOptions {
            laps: 1,
            difficulty: DIFFICULTIES[0],
            ..options(&run, None).versus
        },
        ..options(&run, Some(Mode::Versus))
    });
    viewer.frames(30).press(Key::Enter);
    assert!(
        viewer.race(|race| race.frame) > 25,
        "Enter does nothing before"
    );
    viewer.race(|race| race.autopilot_on = true);
    for _ in 0..150 {
        viewer.frames(60);
        if viewer.race(|race| race.ended_at.is_some()) {
            break;
        }
    }
    assert!(viewer.race(|race| race.me().finished()));
    viewer.frames(240);
    viewer.press(Key::Enter);
    assert!(viewer.race(|race| race.steps == 0 && race.ended_at.is_none()));
}

fn track_file(name: &str) -> Arc<Track> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tracks")
        .join(name);
    resolve_track(&file.to_string_lossy()).unwrap()
}

#[test]
fn a_race_needs_a_circuit_without_level_crossings() {
    let run = run("crossings");
    let flat = ViewerOptions {
        track: track_file("ocho.json"),
        ..options(&run, Some(Mode::Versus))
    };
    assert!(ViewerScreen::new(flat).is_err_and(|error| error.contains("cruces")));
    let mut viewer = Viewer::open(ViewerOptions {
        track: track_file("ocho_puente.json"),
        ..options(&run, Some(Mode::Versus))
    });
    viewer.frames(30);
    assert_eq!(viewer.get().karts().len(), 3);
}

#[test]
fn every_kart_is_drawn_at_the_height_of_its_road() {
    let run = run("bridge");
    let track = track_file("ocho_puente.json");
    let levels = track.levels.clone().expect("a bridge");
    let mut viewer = Viewer::open(ViewerOptions {
        track,
        ..options(&run, Some(Mode::Versus))
    });
    viewer.frames(5);
    let start = |s| kart_core::race::Start {
        s,
        ..kart_core::race::Start::default()
    };
    viewer.race(|race| {
        race.human.reset(start(levels.s_over));
        for driver in &mut race.drivers {
            driver.env.racer.reset(start(levels.s_over));
        }
    });
    let grounds: Vec<f64> = viewer.get().karts().iter().map(|k| k.ground).collect();
    assert_eq!(grounds, [levels.deck_height; 3]);
    // One on the deck and one in the tunnel under it never touch.
    viewer.race(|race| {
        for driver in &mut race.drivers {
            driver.env.racer.reset(start(levels.s_under));
        }
        let before = race.human.kart;
        race.bump(500.0);
        assert_eq!(race.human.kart, before);
    });
    viewer.race(|race| race.human.reset(start(levels.s_under)));
    assert_eq!(viewer.get().karts()[0].ground, 0.0);
}

#[test]
fn the_standings_work_all_the_way_round_a_circuit_with_a_bridge() {
    let run = run("lap");
    let mut viewer = Viewer::open(ViewerOptions {
        track: track_file("ocho_puente.json"),
        versus: RaceOptions {
            laps: 1,
            rivals: 3,
            difficulty: DIFFICULTIES[0],
            ..options(&run, None).versus
        },
        ..options(&run, Some(Mode::Versus))
    });
    viewer.frames(5);
    viewer.race(|race| race.autopilot_on = true);
    let distances =
        |race: &mut HumanRace| -> Vec<f64> { race.entrants.iter().map(|e| e.distance).collect() };
    let mut before = viewer.race(distances);
    let mut over = false;
    for _ in 0..900 {
        viewer.frames(10);
        over |= viewer.race(|race| race.human.level_z()) > 3.0;
        let now = viewer.race(distances);
        for (ai, (now, before)) in now.iter().zip(&before).enumerate().skip(1) {
            assert!(*now >= before - 1.0, "IA {ai} went back");
        }
        before = now;
        assert!(viewer.race(|race| (1..=4).contains(&race.place)));
        if viewer.race(|race| race.ended_at.is_some()) {
            break;
        }
    }
    assert!(over && viewer.race(|race| race.ended_at.is_some()));
    assert_eq!(viewer.race(|race| race.results.len()), 4);
}

// -- errors and the command line -------------------------------------------------------------------

#[test]
fn a_run_without_versions_is_refused_in_plain_words() {
    let run = run("empty");
    fs::remove_dir_all(run.paths.checkpoints()).unwrap();
    let error = ViewerScreen::new(options(&run, None)).err().unwrap();
    assert!(error.contains("no tiene versiones guardadas"), "{error}");
}

#[test]
fn without_a_best_model_the_latest_version_drives() {
    let run = run("nobest");
    fs::remove_file(run.paths.best_model()).unwrap();
    let mut viewer = Viewer::open(options(&run, None));
    viewer.frames(30);
    assert_eq!(viewer.shown(), 100_000);
}

/// `kartlab viewer` with these arguments: whether it ran and what it said.
fn command(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_kartlab"))
        .arg("viewer")
        .args(args)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stderr).into_owned();
    (output.status.success(), said)
}

#[test]
fn the_command_takes_its_options_and_saves_a_screenshot() {
    let run = run("command");
    let root = run.paths.root.to_string_lossy().into_owned();
    let shot = run.home.join("shots.png");
    let png = shot.to_string_lossy().into_owned();
    let (done, said) = command(&[
        "--run",
        &root,
        "--mode",
        "vsai",
        "--frames",
        "40",
        "--screenshot",
        &png,
        "--rivals",
        "1",
        "--laps",
        "1",
        "--difficulty",
        "dificil",
        "--no-collisions",
        "--color",
        "2",
        "--camera",
        "top",
        "--variant",
        "night",
        "--rays",
        "--brain",
        "--diagnostics",
        "--scale",
        "2",
    ]);
    assert!(done, "{said}");
    assert_eq!(Surface::load_png(&shot).unwrap().size(), (320, 180));
}

#[test]
fn the_command_says_what_is_wrong() {
    let run = run("wrong");
    let root = run.paths.root.to_string_lossy().into_owned();
    let missing = run.home.join("no-existe").to_string_lossy().into_owned();
    for (args, wanted) in [
        (vec!["--run", &missing], "no existe"),
        (
            vec!["--run", &root, "--track", "bogus"],
            "Circuito no válido",
        ),
        (vec!["--run", &root, "--track-file", "no.json"], "no existe"),
        (vec!["--run", &root, "--rivals", "9"], "--rivals"),
    ] {
        let (done, said) = command(&args);
        assert!(!done && said.contains(wanted), "{args:?}: {said}");
    }
}

/// Times of what could stall a frame. `cargo test --release -p kartlab --test visor speed --
/// --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn speed() {
    use std::time::Instant;
    let run = run("speed");
    let timed = |what: &str, work: &mut dyn FnMut()| {
        let start = Instant::now();
        work();
        println!("{what}: {:.1} ms", start.elapsed().as_secs_f64() * 1000.0);
    };
    let mut viewer = None;
    timed("open", &mut || {
        viewer = Some(Viewer::open(options(&run, Some(Mode::Watch))));
    });
    let mut viewer = viewer.unwrap();
    timed("first frame", &mut || {
        viewer.frames(1);
    });
    for key in ['2', '3', 'e', 'n', '1'] {
        timed(&format!("track {key}"), &mut || {
            viewer.press(Key::Char(key));
        });
    }
    viewer.press(Key::Char('m'));
    timed("to the race", &mut || {
        viewer.frames(20);
    });
    timed("600 frames of race", &mut || {
        viewer.frames(600);
    });
}
