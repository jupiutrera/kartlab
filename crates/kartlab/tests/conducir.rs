//! Driving by hand and watching a training, without a window: pixels against the Python
//! version and the rules of both screens.

#[path = "../../kart-render/tests/common/mod.rs"]
mod common;

use std::cell::{Ref, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{assert_picture, golden, golden_json};
use kart_core::autopilot::Autopilot;
use kart_core::kart::KartParams;
use kart_core::race::{Racer, Start};
use kart_core::timetrial::{Record, RecordStore, Sample, TimeTrial, record_filename};
use kart_core::track::Track;
use kart_core::trackfile::load_track_file;
use kart_core::tracksets::resolve_track;
use kart_render::camera::CameraKind;
use kart_render::font::wrap_clip;
use kart_render::palette::{Variant, rgb};
use kart_render::rect::Rect;
use kart_render::sparks::level_ink;
use kart_render::surface::Surface;
use kart_train::run::RunPaths;
use kartlab::app::{Activity, Context, Event, Key, Stage};
use kartlab::panels::choices::Choice;
use kartlab::paths::Paths;
use kartlab::play::keys::{Action, Keys};
use kartlab::play::practice::{BestLap, Practice};
use kartlab::play::rival::{LapRecorder, compare, losses};
use kartlab::play::session::{COUNTDOWN_FRAMES, State};
use kartlab::play::settings::Settings;
use kartlab::play::tips::{Learned, Tip};
use kartlab::screens::drive::{DriveOptions, DriveScreen};
use kartlab::screens::live::{LiveOptions, LiveScreen, place_label};
use kartlab::screens::losses::LossesScreen;
use kartlab::sound::{Cue, Music};

// -- harness ------------------------------------------------------------------------------------

/// A folder that is removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let name = format!("kartlab-conducir-{}-{number}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("a test folder");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn files(&self) -> usize {
        std::fs::read_dir(&self.0).expect("the folder").count()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The screen stays reachable while the stage owns it.
struct Shared<T>(Rc<RefCell<T>>);

impl<T: Activity> Activity for Shared<T> {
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

struct Session<T> {
    stage: Stage,
    screen: Rc<RefCell<T>>,
}

impl<T: Activity + 'static> Session<T> {
    fn new(screen: T) -> Self {
        let screen = Rc::new(RefCell::new(screen));
        let stage = Stage::new(Box::new(Shared(screen.clone())), false);
        Self { stage, screen }
    }

    fn get(&self) -> Ref<'_, T> {
        self.screen.borrow()
    }

    fn frames(&mut self, count: usize) {
        self.stage.frames(count);
    }

    /// Press and release a key without painting.
    fn tap(&mut self, key: Key) {
        self.stage.event(&Event::KeyDown(key));
        self.stage.event(&Event::KeyUp(key));
    }

    fn hold(&mut self, keys: &[Key]) {
        let letters = "adwszq".chars().map(Key::Char);
        for key in [
            Key::Left,
            Key::Right,
            Key::Up,
            Key::Down,
            Key::Shift,
            Key::Space,
            Key::Ctrl,
        ]
        .into_iter()
        .chain(letters)
        {
            let down = self.stage.ctx.input.is_down(key);
            match (keys.contains(&key), down) {
                (true, false) => self.stage.event(&Event::KeyDown(key)),
                (false, true) => self.stage.event(&Event::KeyUp(key)),
                _ => {}
            }
        }
    }
}

fn track(name: &str) -> Arc<Track> {
    resolve_track(name).expect("a track")
}

fn repo_track(name: &str) -> Arc<Track> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../tracks/{name}.json"));
    load_track_file(&path).expect("a shipped track")
}

fn drive_on(folder: &Folder, options: DriveOptions) -> Session<DriveScreen> {
    Session::new(DriveScreen::with_records(
        RecordStore::new(folder.path()),
        options,
    ))
}

fn harbor_drive(folder: &Folder, change: impl FnOnce(&mut DriveOptions)) -> Session<DriveScreen> {
    let mut options = DriveOptions::new(track("harbor"));
    change(&mut options);
    drive_on(folder, options)
}

/// A folder with the golden record of harbor (a slow lap of the autopilot).
fn with_record(file: &str) -> Folder {
    let folder = Folder::new();
    let name = record_filename(&track("harbor"));
    std::fs::copy(golden(file), folder.path().join(name)).expect("the golden record");
    folder
}

impl Session<DriveScreen> {
    /// Drive by hand what the autopilot would do, with keys that are either down or up, until
    /// `done`.
    fn drive_by_keys(&mut self, done: impl Fn(&DriveScreen) -> bool) {
        let pilot = Autopilot::new(self.get().track(), &KartParams::default());
        for _ in 0..60 * 400 {
            if done(&self.get()) {
                self.hold(&[]);
                return;
            }
            let (steer, throttle) = pilot.act(self.get().racer());
            let mut keys = Vec::new();
            if steer.abs() > 0.12 {
                keys.push(if steer > 0.0 { Key::Left } else { Key::Right });
            }
            if throttle > 0.2 {
                keys.push(Key::Up);
            } else if throttle < -0.4 {
                keys.push(Key::Down);
            }
            self.hold(&keys);
            self.frames(1);
        }
        panic!("it never happened");
    }
}

// -- pictures of driving ------------------------------------------------------------------------

/// What `drive_shot` of the generator does: the autopilot, some frames and some keys at the end.
fn drive_shot(
    name: &str,
    frames: usize,
    records: &Folder,
    keys: &[Key],
    change: impl FnOnce(&mut DriveOptions),
) {
    let mut s = harbor_drive(records, |options| {
        options.autopilot = true;
        change(options);
    });
    s.frames(frames);
    for &key in keys {
        s.tap(key);
    }
    if !keys.is_empty() {
        s.frames(1);
    }
    assert_picture(&s.stage.canvas, &format!("{name}.png"), 0);
}

#[test]
fn free_driving_looks_as_in_python() {
    let empty = Folder::new();
    drive_shot("drive_free", 200, &empty, &[], |_| {});
    drive_shot("drive_above", 500, &empty, &[], |o| o.from_above = true);
    // The help stops the game and takes the keys, so it is the last thing.
    let help = [Key::Char('g'), Key::Char('h')];
    drive_shot("drive_help", 100, &empty, &help, |_| {});
    let whole = [Key::Char('c'), Key::Char('h')];
    drive_shot("drive_above_help", 100, &empty, &whole, |o| {
        o.from_above = true;
    });
    assert_eq!(empty.files(), 0, "free driving writes no record");
}

#[test]
fn a_time_trial_with_its_ghost_looks_as_in_python() {
    let records = with_record("conducir_record.json");
    let trial = |o: &mut DriveOptions| o.time_trial = true;
    drive_shot("drive_countdown", 100, &records, &[], trial);
    drive_shot("drive_ghost", 600, &records, &[], trial);
    drive_shot("drive_above_ghost", 600, &records, &[], |o| {
        o.time_trial = true;
        o.from_above = true;
    });
}

#[test]
fn the_results_of_three_laps_look_as_in_python() {
    #[derive(serde::Deserialize)]
    struct Recorded {
        results_frames: usize,
    }
    let frames = golden_json::<Recorded>("conducir.json").results_frames;
    let records = with_record("conducir_record.json");
    drive_shot("drive_results", frames, &records, &[], |o| {
        o.time_trial = true;
        o.from_above = true;
    });
    drive_shot("drive_results_3d", frames, &Folder::new(), &[], |o| {
        o.time_trial = true;
    });
}

#[test]
fn a_bridge_and_a_start_place_look_as_in_python() {
    let bridge = repo_track("ocho_puente");
    let over = bridge.levels.as_ref().expect("a bridge").s_over;
    let folder = Folder::new();
    let mut options = DriveOptions::new(bridge);
    options.autopilot = true;
    options.start = (over, 1.5);
    let mut s = drive_on(&folder, options);
    assert!((s.get().racer().position.s - over).abs() < 0.5);
    assert!((s.get().racer().position.lateral - 1.5).abs() < 0.1);
    s.frames(200);
    assert_picture(&s.stage.canvas, "drive_bridge.png", 0);
    s.tap(Key::Char('r'));
    assert!((s.get().racer().position.s - over).abs() < 0.5);
    s.tap(Key::Char('2')); // another track starts on its line
    assert!(s.get().racer().position.s.abs() < 1e-6);
}

// -- rules of driving ---------------------------------------------------------------------------

#[test]
fn arrows_and_wasd_drive_and_opposite_keys_cancel() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |_| {});
    let cases: [(&[Key], (f64, f64)); 5] = [
        (&[], (0.0, 0.0)),
        (&[Key::Left, Key::Up], (1.0, 1.0)),
        (&[Key::Char('d'), Key::Char('s')], (-1.0, -1.0)),
        (&[Key::Left, Key::Right], (0.0, 0.0)),
        (&[Key::Char('w'), Key::Down], (0.0, 0.0)),
    ];
    for (keys, controls) in cases {
        s.hold(keys);
        s.frames(1);
        assert_eq!(s.get().controls(), controls, "{keys:?}");
    }
}

#[test]
fn the_keys_of_the_player_drive_and_the_arrows_and_space_always_do() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |options| {
        let mut keys = Keys::default();
        for (action, key) in [
            (Action::Accelerate, Key::Char('z')),
            (Action::Left, Key::Char('q')),
            (Action::Drift, Key::Ctrl),
        ] {
            keys.assign(action, key).unwrap();
        }
        options.keys = keys;
    });
    let cases: [(&[Key], (f64, f64), bool); 5] = [
        (&[Key::Char('q'), Key::Char('z')], (1.0, 1.0), false),
        (
            &[Key::Char('a'), Key::Char('w'), Key::Shift],
            (0.0, 0.0),
            false,
        ),
        (&[Key::Left, Key::Up, Key::Space], (1.0, 1.0), true),
        (
            &[Key::Char('d'), Key::Char('s'), Key::Ctrl],
            (-1.0, -1.0),
            true,
        ),
        (&[], (0.0, 0.0), false),
    ];
    for (keys, controls, drifts) in cases {
        s.hold(keys);
        s.frames(1);
        let now = (s.get().controls(), s.get().drift().hold);
        assert_eq!(now, (controls, drifts), "{keys:?}");
    }
}

#[test]
fn keys_switch_tracks_cameras_views_and_modes() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.autopilot = true);
    s.frames(1);
    s.tap(Key::Char('c'));
    s.tap(Key::Char('v'));
    s.tap(Key::Char('g'));
    s.tap(Key::F(3));
    s.frames(10);
    {
        let screen = s.get();
        let game = screen.game().expect("the 3D view");
        assert_eq!(game.camera(), CameraKind::Broadcast);
        assert_eq!(game.variant(), Variant::Sunset);
        assert!(game.world.rays.is_some() && game.diagnostics);
    }
    s.tap(Key::Char('l'));
    {
        let screen = s.get();
        let game = screen.game().expect("the 3D view");
        assert!(game.world.light_mode() && !game.auto_light);
        assert_eq!(screen.target_fps(), 30.0);
    }
    s.tap(Key::Char('t'));
    assert!(s.get().from_above());
    assert_eq!(s.get().target_fps(), 60.0);
    s.frames(5);
    s.tap(Key::Char('c'));
    assert!(!s.get().follows(), "from above C changes what is shown");
    for (key, name) in [('2', "Cañón"), ('3', "Meseta"), ('1', "Puerto")] {
        s.tap(Key::Char(key));
        assert_eq!(s.get().track().name, name);
    }
    s.tap(Key::Char('e'));
    assert_eq!(s.get().track().name, "Evaluación 1");
    s.tap(Key::Char('e'));
    assert_eq!(s.get().track().name, "Evaluación 2");
    s.tap(Key::Char('n'));
    assert!(s.get().track().name.starts_with("Aleatorio"));
    s.tap(Key::Tab);
    assert!(!s.get().autopilot_on());
    s.tap(Key::Char('p'));
    assert!(s.get().paused());
    s.tap(Key::Tab);
    s.frames(30);
    assert!(!s.get().autopilot_on(), "paused, no key plays");
    assert_eq!(s.get().racer().time, 0.0, "nothing moves while paused");
}

#[test]
fn escape_p_and_losing_the_keyboard_pause_and_the_menu_says_what_next() {
    let folder = Folder::new();
    for trial in [false, true] {
        let mut s = harbor_drive(&folder, |o| {
            o.autopilot = true;
            o.time_trial = trial;
        });
        s.frames(COUNTDOWN_FRAMES as usize + 60);
        let time = |s: &Session<DriveScreen>| s.get().racer().time;
        for pause in [Key::Escape, Key::Char('p')] {
            let before = time(&s);
            s.tap(pause);
            assert!(s.get().paused() && !s.stage.is_over());
            s.frames(20);
            assert_eq!(time(&s), before);
            // The same key goes on.
            s.tap(pause);
            s.frames(20);
            assert!(!s.get().paused() && time(&s) > before);
        }
        s.stage.focus(false);
        s.frames(5);
        assert!(s.get().paused(), "the kart does not go on without anybody");
        s.stage.focus(true);
        assert!(s.get().paused(), "nor before the player says so");
        s.tap(Key::Enter);
        assert!(!s.get().paused(), "the first line goes on");
        s.tap(Key::Escape);
        s.tap(Key::Down);
        s.tap(Key::Enter);
        assert!(!s.get().paused() && time(&s) == 0.0, "the second restarts");
        s.tap(Key::Escape);
        s.tap(Key::Up);
        s.tap(Key::Enter);
        assert!(s.stage.is_over(), "the last one leaves");
    }
}

#[test]
fn the_help_stops_the_game_and_escape_only_closes_it() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.autopilot = true);
    s.frames(60);
    let time = s.get().racer().time;
    s.tap(Key::Char('h'));
    s.frames(30);
    assert!(s.get().help_open() && s.get().racer().time == time);
    s.tap(Key::Escape);
    s.frames(30);
    assert!(!s.get().help_open() && !s.get().paused() && !s.stage.is_over());
    assert!(s.get().racer().time > time);
    // Over the pause it goes back to the pause.
    s.tap(Key::Escape);
    s.tap(Key::Char('h'));
    s.tap(Key::Char('h'));
    assert!(!s.get().help_open() && s.get().paused());
}

#[test]
fn with_a_record_at_stake_the_keys_beside_the_wheel_do_nothing() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.time_trial = true);
    s.hold(&[Key::Up]);
    s.frames(COUNTDOWN_FRAMES as usize + 60);
    let time = s.get().racer().time;
    for key in [
        Key::Tab,
        Key::Char('e'),
        Key::Char('n'),
        Key::Char('k'),
        Key::Char('1'),
        Key::Char('2'),
        Key::Char('3'),
    ] {
        s.tap(key);
    }
    s.frames(1);
    let screen = s.get();
    assert_eq!(screen.track().name, "Puerto");
    assert!(!screen.autopilot_on() && screen.trial().is_some());
    assert!(screen.racer().time > time);
}

#[test]
fn with_a_player_the_3d_view_says_it_is_loading_and_nothing_moves_meanwhile() {
    let folder = Folder::new();
    let mut options = DriveOptions::new(track("harbor"));
    options.autopilot = true;
    let screen = DriveScreen::with_records(RecordStore::new(folder.path()), options);
    let screen = Rc::new(RefCell::new(screen));
    let mut stage = Stage::new(Box::new(Shared(screen.clone())), true);
    stage.frames(1);
    assert!(screen.borrow().game().is_none());
    assert_eq!(screen.borrow().racer().time, 0.0);
    stage.frames(2);
    assert!(screen.borrow().game().is_some());
    assert!(screen.borrow().racer().time > 0.0);
}

#[test]
fn restarting_goes_back_to_the_line_and_the_pause_leaves() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.autopilot = true);
    s.frames(60);
    assert!(s.get().racer().progress.distance > 0.0);
    assert_eq!(s.stage.ctx.window.title, "KART LAB: conducción libre");
    s.tap(Key::Char('r'));
    assert_eq!(s.get().racer().progress.distance, 0.0);
    assert!(s.get().racer().position.s.abs() < 1e-6);
    s.tap(Key::Escape);
    s.tap(Key::Up); // round to the last line
    s.tap(Key::Enter);
    assert!(s.stage.is_over());
    assert_eq!(s.stage.ctx.window.title, "KART LAB");
}

#[test]
fn shift_and_space_drift_in_both_views_and_the_autopilot_never_does() {
    for (from_above, button) in [(false, Key::Shift), (true, Key::Shift), (false, Key::Space)] {
        let folder = Folder::new();
        let mut s = harbor_drive(&folder, |o| o.from_above = from_above);
        s.hold(&[Key::Up]);
        s.frames(150);
        assert!(s.get().racer().speed() > 12.0 && !s.get().drift().active);
        s.hold(&[Key::Up, Key::Left, button]);
        s.frames(60);
        assert!(s.get().drift().active && s.get().drift().charge() > 0.15);
        s.hold(&[Key::Up]);
        s.frames(30);
        assert!(!s.get().drift().active);
        assert_eq!(s.get().drift().push_id, 1);
    }
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.autopilot = true);
    s.hold(&[Key::Shift, Key::Left]);
    s.frames(200);
    assert!(!s.get().drift().active && s.get().drift().push_id == 0);
}

#[test]
fn a_drift_is_heard_and_its_push_colours_the_speed() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |_| {});
    s.hold(&[Key::Up]);
    s.frames(150);
    s.hold(&[Key::Up, Key::Left, Key::Shift]);
    s.frames(60);
    let coloured = |s: &Session<DriveScreen>| {
        let corner = (158..177).flat_map(|y| (245..317).map(move |x| (x, y)));
        let cyan = rgb(level_ink(1));
        corner
            .filter(|&(x, y)| s.stage.canvas.get(x, y) == cyan)
            .count()
    };
    assert_eq!(coloured(&s), 0);
    s.hold(&[Key::Up]);
    s.frames(3);
    assert!(coloured(&s) > 20, "{}", coloured(&s));
    assert!(matches!(
        s.stage.ctx.sound.heard[..],
        [Cue::Charge(1), Cue::Boost(_)]
    ));
    s.frames(120);
    assert_eq!(coloured(&s), 0, "the push is over");
}

#[test]
fn a_drift_that_ends_on_the_grass_is_heard_as_lost() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |_| {});
    s.hold(&[Key::Up]);
    s.frames(150);
    s.hold(&[Key::Up, Key::Left, Key::Shift]);
    s.frames(240);
    assert!(!s.get().drift().active && s.get().drift().push_id == 0);
    assert_eq!(s.stage.ctx.sound.heard.last(), Some(&Cue::Lost));
}

/// The panel of the data, at the top right.
fn data_panel(s: &Session<DriveScreen>) -> Option<Rect> {
    let screen = s.get();
    let panels = screen.game().expect("the 3D view").hud.reserved();
    let mut there = panels.iter().filter(|panel| panel.x > 160 && panel.y < 40);
    there.next().copied()
}

#[test]
fn the_data_of_the_mode_leave_and_come_back_when_they_change() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |_| {});
    s.frames(200);
    let place = data_panel(&s).expect("the data at first");
    s.frames(35);
    let leaving = data_panel(&s).expect("on its way out");
    assert!(leaving.x > place.x, "{leaving:?}");
    s.frames(10);
    assert_eq!(data_panel(&s), None);
    for (key, why) in [('c', "another camera"), ('v', "another light")] {
        s.tap(Key::Char(key));
        s.frames(1);
        assert!(data_panel(&s).is_some(), "{why}");
        s.frames(245);
        assert_eq!(data_panel(&s), None);
    }
    s.tap(Key::Char('h'));
    s.frames(300);
    assert!(data_panel(&s).is_some(), "as long as the help is open");
    s.tap(Key::Char('h'));
    s.frames(230);
    assert!(data_panel(&s).is_some(), "and a while after it");
    s.frames(20);
    assert_eq!(data_panel(&s), None);
}

#[test]
fn going_the_wrong_way_is_said_in_both_views_until_the_kart_turns_round() {
    let folder = Folder::new();
    for from_above in [false, true] {
        let mut s = harbor_drive(&folder, |o| o.from_above = from_above);
        s.hold(&[Key::Up, Key::Left]);
        let mut frames = 0;
        while s.get().racer().heading_error().cos() > -0.95 {
            s.frames(1);
            frames += 1;
            assert!(frames < 600, "it turns round");
        }
        assert!(!s.get().wrong_way(), "turning round is not going back");
        s.hold(&[Key::Up]);
        s.frames(90);
        assert!(s.get().wrong_way(), "from above: {from_above}");
        let name = if from_above { "above" } else { "3d" };
        assert_picture(&s.stage.canvas, &format!("drive_wrong_way_{name}.png"), 0);
        s.tap(Key::Tab); // the autopilot knows the way
        s.frames(1);
        assert!(!s.get().wrong_way());
    }
}

/// Above the messages from above, and between the minimap and the speed in the 3D view.
#[test]
fn a_beginner_is_told_what_to_press_until_it_is_done() {
    for (name, from_above) in [("3d", false), ("above", true)] {
        let folder = Folder::new();
        let options = DriveOptions {
            from_above,
            tips_done: Learned::default(),
            ..DriveOptions::new(track("harbor"))
        };
        let paths = Paths::new(folder.path());
        let mut s = Session::new(DriveScreen::new(&paths, options));
        let shown = |s: &DriveScreen| s.tips().shown();
        s.frames(100);
        assert_eq!(shown(&s.get()).unwrap().0, Tip::Throttle);
        s.drive_by_keys(|s| shown(s).is_some_and(|(tip, age)| tip == Tip::Drift && age > 0.5));
        assert_picture(&s.stage.canvas, &format!("drive_tip_{name}.png"), 0);
        let known = Settings::load(&paths.settings()).tips_done;
        assert!(known.has(Tip::Throttle) && !known.has(Tip::Drift));
        s.tap(Key::Tab); // the autopilot needs no advice
        s.frames(1);
        assert_eq!(shown(&s.get()), None);
    }
}

// -- rules of the time trial ----------------------------------------------------------------------

#[test]
fn the_countdown_freezes_the_controls_and_a_held_shift_starts_no_drift() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.time_trial = true);
    s.hold(&[Key::Shift, Key::Up]);
    s.frames(COUNTDOWN_FRAMES as usize - 2);
    assert_eq!(s.get().session().unwrap().state(), State::Countdown);
    assert_eq!(s.get().racer().time, 0.0);
    assert_eq!(s.get().controls(), (0.0, 0.0));
    s.frames(90);
    assert!(s.get().racer().speed() > s.get().drift().params.entry_speed);
    s.hold(&[Key::Shift, Key::Up, Key::Left]); // Shift was never released
    s.frames(10);
    assert!(!s.get().drift().active);
    s.hold(&[Key::Up, Key::Left]);
    s.frames(3);
    s.hold(&[Key::Shift, Key::Up, Key::Left]);
    s.frames(2);
    assert!(s.get().drift().active, "pressed again: it starts at once");
}

/// The sparks say what has been won before the start, and the flame after it.
#[test]
fn stepping_on_it_just_before_the_start_gives_a_turbo() {
    let folder = Folder::new();
    let frames = COUNTDOWN_FRAMES as usize;
    let trial = |from_above| {
        harbor_drive(&folder, |o| {
            o.time_trial = true;
            o.from_above = from_above;
        })
    };
    let mut plain = trial(false);
    plain.hold(&[Key::Up]);
    plain.frames(frames + 60);
    assert_eq!(plain.get().drift().push_id, 0, "too soon");
    for from_above in [false, true] {
        let mut s = trial(from_above);
        s.frames(frames - 20);
        s.stage.ctx.sound.heard.clear();
        s.hold(&[Key::Up]);
        s.frames(1);
        assert_eq!(s.stage.ctx.sound.heard, [Cue::Charge(2)]);
        assert!(!s.get().drift().active, "nothing slides yet");
        s.frames(9);
        let view = if from_above { "above" } else { "3d" };
        assert_picture(&s.stage.canvas, &format!("drive_launch_{view}.png"), 0);
        s.frames(11);
        let heard = &s.stage.ctx.sound.heard;
        assert!(
            matches!(heard[1..], [Cue::Go, Cue::Boost(charge)] if charge > 0.45),
            "{heard:?}"
        );
        assert_eq!(s.get().drift().push_id, 1);
        s.frames(59);
        let speed = |s: &Session<DriveScreen>| s.get().racer().speed();
        assert!(speed(&s) > speed(&plain) + 3.0);
        // Starting again leaves nothing of it.
        s.tap(Key::Char('r'));
        s.hold(&[]);
        s.frames(frames + 5);
        assert!(!s.get().drift().pushing());
    }
}

/// The second lap of the autopilot on harbor and an AI that takes `share` of its time.
fn flying_lap(share: f64) -> (BestLap, Record) {
    let mut racer = Racer::new(track("harbor"), Start::default());
    let pilot = Autopilot::new(&racer.track, &racer.params);
    let mut recorder = LapRecorder::default();
    recorder.begin(&racer);
    let mut laps = Vec::new();
    while laps.len() < 2 {
        let (steer, throttle) = pilot.act(&racer);
        racer.step(steer, throttle);
        laps.extend(recorder.update(&racer));
    }
    let lap = laps.pop().expect("two laps");
    let faster = |sample: &Sample| Sample {
        t: sample.t * share,
        ..*sample
    };
    let samples: Vec<Sample> = lap.samples().iter().map(faster).collect();
    let ai = Record::from_samples(lap.lap_time * share, &samples, lap.signature.clone());
    (
        BestLap {
            lap,
            before: laps.pop(),
        },
        ai,
    )
}

/// The worst stretch of a lap, over and over, with what is `lost` there.
fn practice(folder: &Folder, lost: Option<f64>) -> Session<DriveScreen> {
    let track = track("harbor");
    let (mine, ai) = flying_lap(0.9);
    let mut zone = losses(&compare(&mine.lap, &ai, track.length))[0];
    zone.lost = lost.unwrap_or(zone.lost);
    let practice = Practice::new(&track, zone, 1, mine, ai);
    let paths = Paths::new(folder.path());
    let options = DriveOptions::new(track);
    Session::new(DriveScreen::with_practice(&paths, options, practice))
}

#[test]
fn a_stretch_to_go_over_looks_right() {
    let folder = Folder::new();
    let (mine, ai) = flying_lap(0.9);
    let (track, paths) = (track("harbor"), Paths::new(folder.path()));
    let map = LossesScreen::new(&track, &mine.lap, &ai);
    let map = map.with_practice(&paths, DriveOptions::new(track.clone()), mine, ai);
    let mut stage = Stage::new(Box::new(map), false);
    stage.frames(1);
    assert_picture(&stage.canvas, "losses.png", 0);

    let mut s = practice(&folder, None);
    s.frames(1); // the camera is already behind the kart
    assert_picture(&s.stage.canvas, "drive_practice_start.png", 0);
    s.drive_by_keys(|s| s.practice().unwrap().age().is_some_and(|age| age > 0.5));
    assert_picture(&s.stage.canvas, "drive_practice_done.png", 0);
    s.drive_by_keys(|s| s.practice().unwrap().attempt == 2 && s.racer().time > 2.4);
    s.tap(Key::Char('t'));
    s.frames(1);
    assert_picture(&s.stage.canvas, "drive_practice_above.png", 0);
}

#[test]
fn the_attempts_at_a_stretch_go_on_until_the_player_leaves() {
    let folder = Folder::new();
    let mut s = practice(&folder, None);
    let attempt = |s: &Session<DriveScreen>| s.get().practice().unwrap().attempt;
    let start = s.get().racer().kart;
    s.drive_by_keys(|s| s.practice().unwrap().attempt == 3);
    assert!(s.get().practice().unwrap().best.is_some());
    let gap = (s.get().racer().kart.x - start.x).hypot(s.get().racer().kart.y - start.y);
    assert!(gap < 1.0, "from the same place: {gap}");
    let heard = std::mem::take(&mut s.stage.ctx.sound.heard);
    let beeps = heard.iter().filter(|&&cue| cue == Cue::Count).count();
    assert_eq!(beeps, 2, "one for each time into the stretch");
    // R starts it again without counting it, and nothing changes the circuit or the mode.
    s.frames(60);
    s.tap(Key::Char('r'));
    s.frames(1);
    assert!(s.get().racer().time < 0.1);
    assert_eq!(attempt(&s), 3);
    for key in [Key::Tab, Key::Char('k'), Key::Char('n'), Key::Char('1')] {
        s.tap(key);
    }
    s.frames(1);
    assert!(s.get().practice().is_some() && !s.get().autopilot_on());
    assert!(s.get().trial().is_none() && s.get().racer().time > 0.0);
    // Both ghosts can be put away.
    assert!(s.get().ghost().is_some() && s.get().rival_ghost().is_some());
    s.tap(Key::Char('f'));
    s.tap(Key::Char('i'));
    s.frames(1);
    assert!(s.get().ghost().is_none() && s.get().rival_ghost().is_none());
    // Paused nothing moves, and leaving closes it.
    s.tap(Key::Escape);
    let time = s.get().racer().time;
    s.frames(30);
    assert_eq!(s.get().racer().time, time);
    s.tap(Key::Up);
    s.tap(Key::Enter);
    assert!(s.stage.is_over());
    assert_eq!(folder.files(), 0, "no record");
}

/// What is chosen in the options of a stretch is for the next one too.
#[test]
fn the_options_changed_in_a_stretch_go_on_to_the_next_one() {
    let folder = Folder::new();
    let paths = Paths::new(folder.path());
    let (mine, ai) = flying_lap(0.9);
    let track = track("harbor");
    let map = LossesScreen::new(&track, &mine.lap, &ai);
    // The camera is not the one of the settings: it was chosen in the time trial.
    let options = DriveOptions {
        camera: CameraKind::Top,
        ..DriveOptions::new(track)
    };
    let map = map.with_practice(&paths, options, mine, ai);
    let mut stage = Stage::new(Box::new(map), false);
    let stretch = |stage: &mut Stage| {
        stage.press(Key::Enter);
        stage.frames(2);
        assert_eq!(stage.depth(), 2);
        stage.canvas.clone()
    };
    let day = stretch(&mut stage);
    // Pause, options, light: sunset.
    stage.press(Key::Escape);
    for key in [Key::Down, Key::Down, Key::Enter] {
        stage.press(key);
    }
    stage.frames(1);
    assert_eq!(stage.depth(), 3);
    for key in [Key::Down, Key::Down, Key::Down, Key::Right] {
        stage.press(key);
    }
    assert_eq!(Settings::load(&paths.settings()).light, Variant::Sunset);
    // Back in the pause, and from there out of the stretch.
    for key in [Key::Escape, Key::Down, Key::Enter] {
        stage.press(key);
    }
    stage.frames(1);
    assert_eq!(stage.depth(), 1);
    let sunset = stretch(&mut stage);
    let alike = day.pixels.iter().zip(&sunset.pixels);
    let alike = alike.filter(|(day, sunset)| day == sunset).count();
    assert!(alike < day.pixels.len() / 2, "{alike} pixels as by day");
}

/// As fast as the AI, once: it is told apart from a better attempt.
#[test]
fn matching_the_ai_in_a_stretch_is_heard() {
    let folder = Folder::new();
    let mut s = practice(&folder, Some(0.3));
    s.drive_by_keys(|s| s.practice().unwrap().attempt == 3);
    let heard = &s.stage.ctx.sound.heard;
    let of = |wanted: Cue| heard.iter().filter(|&&cue| cue == wanted).count();
    assert_eq!(of(Cue::Record), 1, "{heard:?}");
}

/// Nothing in the countdown, in a pause or over the results, and the last lap goes faster.
#[test]
fn the_music_goes_with_the_race() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.time_trial = true);
    let playing = |s: &Session<DriveScreen>| s.stage.ctx.sound.current_music();
    s.frames(60);
    assert_eq!(playing(&s), Music::Silence);
    s.frames(COUNTDOWN_FRAMES as usize);
    assert_eq!(playing(&s), Music::Race);
    s.tap(Key::Escape);
    s.frames(1);
    assert_eq!(playing(&s), Music::Silence);
    s.tap(Key::Escape);
    let laps = |n: u32| move |s: &DriveScreen| s.racer().laps() >= n;
    s.drive_by_keys(laps(1));
    s.frames(1);
    assert_eq!(playing(&s), Music::Race);
    s.drive_by_keys(laps(2));
    s.frames(1);
    assert_eq!(playing(&s), Music::LastLap);
    s.drive_by_keys(laps(3));
    s.frames(1);
    assert_eq!(playing(&s), Music::Silence);

    let mut free = harbor_drive(&folder, |_| {});
    free.frames(1);
    assert_eq!(playing(&free), Music::Race);
}

#[test]
fn only_the_time_trial_with_the_race_format_has_a_countdown() {
    let folder = Folder::new();
    let mut free = harbor_drive(&folder, |_| {});
    free.frames(5);
    assert!(free.get().session().is_none() && free.get().racer().time > 0.0);
    assert!(free.get().trial().is_none() && free.get().ghost().is_none());
    let mut plain = harbor_drive(&folder, |o| {
        o.time_trial = true;
        o.race_format = false;
    });
    plain.frames(5);
    assert!(plain.get().session().is_none() && plain.get().racer().time > 0.0);
    free.tap(Key::Char('k'));
    assert!(free.get().session().is_some());
    free.tap(Key::Char('k'));
    assert!(free.get().session().is_none() && free.get().trial().is_none());
    assert_eq!(free.get().message(), Some("Contrarreloj: No"));
}

#[test]
fn laps_by_hand_set_the_record_and_say_so() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| {
        o.time_trial = true;
        o.race_format = false;
    });
    s.frames(1);
    assert_eq!(s.get().message(), Some("Sin récord en este circuito"));
    s.drive_by_keys(|screen| screen.racer().laps() >= 1);
    let message = s.get().message().unwrap().to_owned();
    assert!(message.starts_with("Primer récord 0:"), "{message}");
    assert_eq!(folder.files(), 1);
    let record = s.get().trial().unwrap().record.as_ref().unwrap().lap_time;
    let lap = s.get().racer().lap_times[0];
    assert!((record - lap).abs() < 1e-3, "{record} {lap}"); // records keep 4 decimals
    // The second lap starts at speed: it is faster.
    s.drive_by_keys(|screen| screen.racer().laps() >= 2);
    let message = s.get().message().unwrap().to_owned();
    assert!(message.starts_with("Nuevo récord 0:"), "{message}");
    assert!(message.contains("(−"), "{message}");
    // A lap the autopilot drove part of does not count.
    s.screen.borrow_mut().set_autopilot(true);
    s.drive_by_keys(|screen| screen.racer().laps() >= 3);
    let message = s.get().message().unwrap().to_owned();
    assert!(message.ends_with("(no cuenta)"), "{message}");
    // The record is announced the next time.
    let s = harbor_drive(&folder, |o| o.time_trial = true);
    assert!(s.get().message().unwrap().starts_with("Récord 0:"));
}

#[test]
fn three_laps_end_with_results_and_enter_repeats() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |o| o.time_trial = true);
    s.drive_by_keys(|screen| {
        screen
            .session()
            .is_some_and(|session| session.state() == State::Finished)
    });
    {
        let screen = s.get();
        let session = screen.session().unwrap();
        assert_eq!(session.laps_done(), 3);
        assert!(session.new_record && session.valid);
        assert!(screen.trial().unwrap().record.is_some());
    }
    let laps = s.get().racer().laps();
    assert!(s.get().ending().is_none(), "the banner first");
    s.frames(60 * 4);
    assert!(s.get().session().unwrap().results_age() > 0.0);
    let next = s.get().ending().unwrap().items().to_vec();
    assert_eq!(next, [Choice::Repeat, Choice::Quit], "without a menu");
    // Space may still be the drift; there is nothing left to pause either.
    s.tap(Key::Space);
    s.tap(Key::Char('p'));
    s.stage.focus(false);
    assert!(s.get().session().unwrap().state() == State::Finished && !s.get().paused());
    assert_eq!(s.get().controls(), (0.0, 0.0), "frozen at the end");
    assert_eq!(s.get().racer().laps(), laps);
    s.tap(Key::Enter);
    let screen = s.get();
    let session = screen.session().unwrap();
    assert!(session.state() == State::Countdown && session.laps_done() == 0);
    assert_eq!(screen.racer().time, 0.0);
    assert!(screen.trial().unwrap().record.is_some());
}

/// K takes the results away, and their buttons with them.
#[test]
fn driving_freely_after_the_results_leaves_no_buttons_behind() {
    let folder = Folder::new();
    let mut s = harbor_drive(&folder, |_| {});
    s.tap(Key::Char('k'));
    s.drive_by_keys(|screen| {
        screen
            .session()
            .is_some_and(|session| session.state() == State::Finished)
    });
    s.frames(60 * 4);
    assert!(s.get().ending().is_some());
    s.tap(Key::Char('k'));
    assert!(s.get().session().is_none() && s.get().ending().is_none());
    s.hold(&[Key::Up]);
    s.frames(60);
    s.hold(&[]);
    let time = s.get().racer().time;
    // It would be "Salir", and then "Repetir".
    s.tap(Key::Up);
    s.tap(Key::Enter);
    s.frames(1);
    assert!(!s.stage.is_over() && s.get().racer().time > time);
}

#[test]
fn a_record_that_cannot_be_saved_is_said() {
    let folder = Folder::new();
    let blocked = folder.path().join("records");
    std::fs::write(&blocked, "a file where the folder should be").unwrap();
    let mut options = DriveOptions::new(track("harbor"));
    options.time_trial = true;
    options.race_format = false;
    let mut s = Session::new(DriveScreen::with_records(
        RecordStore::new(blocked),
        options,
    ));
    s.drive_by_keys(|screen| screen.racer().laps() >= 1);
    assert!(s.get().message().unwrap().ends_with(", sin guardar"));
}

#[test]
fn restarting_another_track_and_the_autopilot_start_or_spoil_the_lap() {
    let records = with_record("conducir_record.json");
    let mut s = harbor_drive(&records, |o| {
        o.time_trial = true;
        o.autopilot = true;
    });
    s.frames(COUNTDOWN_FRAMES as usize + 60);
    assert!(s.get().ghost().is_some(), "the ghost runs with the session");
    s.tap(Key::Char('f'));
    s.frames(1);
    assert!(s.get().ghost().is_none());
    assert_eq!(s.get().message(), Some("Fantasma: No"));
    s.tap(Key::Char('r'));
    assert_eq!(s.get().session().unwrap().frame, 0);
    // From driving freely, on the circuit there is then.
    let mut s = harbor_drive(&records, |_| {});
    s.tap(Key::Char('2'));
    s.tap(Key::Char('k'));
    assert!(s.get().trial().unwrap().record.is_none());
    assert_eq!(s.get().track().name, "Cañón");
    s.tap(Key::Char('k'));
    s.tap(Key::Char('1'));
    s.tap(Key::Char('k'));
    assert!(s.get().trial().unwrap().record.is_some());
}

#[test]
fn the_ghost_has_no_tag_on_top_of_the_player_and_another_colour_than_it() {
    let records = with_record("conducir_record.json");
    let mut s = harbor_drive(&records, |o| o.time_trial = true);
    s.frames(2); // both stand on the line
    assert_eq!(s.get().ghost().unwrap().label, None);
    assert_eq!(s.get().ghost().unwrap().ramp, 1);
    let mut s = harbor_drive(&records, |o| {
        o.time_trial = true;
        o.kart_ramp = 1;
        o.start = (100.0, 0.0);
    });
    s.frames(2);
    let ghost = s.get().ghost().unwrap().clone();
    assert_eq!(ghost.label.as_deref(), Some("Fantasma"));
    assert_eq!(ghost.ramp, 0, "not the player's blue");
}

#[test]
fn a_record_of_the_first_version_loads_and_stays_as_it_was_if_not_beaten() {
    let records = with_record("conducir_record_python.json");
    let file = records.path().join(record_filename(&track("harbor")));
    let before = std::fs::read(&file).unwrap();
    let mut s = harbor_drive(&records, |o| o.time_trial = true);
    s.frames(1);
    assert!(s.get().message().unwrap().starts_with("Récord 0:"));
    assert!(s.get().ghost().is_some());
    // Python put the line of this track elsewhere, and the game follows its record.
    assert_ne!(s.get().track().points[0], track("harbor").points[0]);
    s.frames(COUNTDOWN_FRAMES as usize + 300);
    // And after changing tracks too.
    let mut s = harbor_drive(&records, |_| {});
    s.tap(Key::Char('3'));
    s.tap(Key::Char('1'));
    s.tap(Key::Char('k'));
    assert!(s.get().trial().unwrap().record.is_some());
    s.frames(5);
    assert_eq!(std::fs::read(&file).unwrap(), before);
    assert_eq!(records.files(), 1);
}

#[test]
fn the_ghost_reads_the_height_of_its_own_road_on_a_bridge() {
    let bridge = repo_track("ocho_puente");
    let levels = bridge.levels.clone().expect("a bridge");
    let folder = Folder::new();
    // A lap of the autopilot, saved as a record.
    let mut racer = Racer::new(bridge.clone(), Start::default());
    let pilot = Autopilot::new(&bridge, &racer.params);
    let mut trial = TimeTrial::new(bridge.clone(), RecordStore::new(folder.path()));
    trial.begin(&racer, true);
    let done = (0..60 * 300).any(|_| {
        let (steer, throttle) = pilot.act(&racer);
        racer.step(steer, throttle);
        trial.update(&racer, true).is_some()
    });
    assert!(done);
    let mut options = DriveOptions::new(bridge.clone());
    options.time_trial = true;
    options.race_format = false;
    options.autopilot = true;
    let mut s = drive_on(&folder, options);
    let (mut over, mut under) = (false, false);
    for _ in 0..60 * 120 {
        s.frames(1);
        let screen = s.get();
        let Some(ghost) = screen.ghost() else {
            continue;
        };
        let near = |at: f64| {
            let (x, y, _) = bridge.pose_at(at, 0.0);
            (ghost.kart.x - x).hypot(ghost.kart.y - y) < 2.0
        };
        // Both places are the same point of the map.
        if near(levels.s_over) {
            over |= ghost.ground > 2.0;
            under |= ghost.ground == 0.0;
        }
        if over && under {
            break;
        }
    }
    assert!(over && under);
}

// -- live ---------------------------------------------------------------------------------------

/// The versions of the generator: their steps and the bias of their throttle.
const VERSIONS: [(u64, f64); 4] = [
    (30_000, 0.8),
    (100_000, 1.2),
    (300_000, 1.7),
    (1_000_000, 2.5),
];
const METRICS: &str = "steps,time_s,steps_per_s,reward_mean\n\
    0,0.0,0.0,-2.0\n100000,1.5,66000.0,40.5\n300000,44.5,68000.4,90.0\n\
    1000000,75.2,70123.6,160.25\n";

fn save_version(run: &RunPaths, steps: u64, bias: f64) {
    let text = std::fs::read_to_string(golden("policy.json")).unwrap();
    let mut policy: serde_json::Value = serde_json::from_str(&text).unwrap();
    policy["steps"] = steps.into();
    policy["actor"][0]["biases"][1] = bias.into();
    std::fs::write(run.checkpoint(steps), policy.to_string()).unwrap();
}

/// A run folder like the generator's, with these versions.
fn make_run(folder: &Folder, versions: &[(u64, f64)]) -> RunPaths {
    let run = RunPaths {
        root: folder.path().join("2026-11-04_2159_prueba"),
    };
    std::fs::create_dir_all(run.checkpoints()).unwrap();
    let config = "name: prueba\ntotal_steps: 1000000\nenv:\n  track: harbor\n";
    std::fs::write(run.config(), config).unwrap();
    std::fs::write(run.metrics(), METRICS).unwrap();
    for &(steps, bias) in versions {
        save_version(&run, steps, bias);
    }
    if let Some(&(last, _)) = versions.last() {
        run.announce(last, 75.2).unwrap();
    }
    run
}

fn live(run: &RunPaths, change: impl FnOnce(&mut LiveOptions)) -> Session<LiveScreen> {
    let mut options = LiveOptions::new(run.clone());
    change(&mut options);
    Session::new(LiveScreen::new(options).expect("a run that can be shown"))
}

fn live_shot(name: &str, run: &RunPaths, frames: usize, change: impl FnOnce(&mut LiveOptions)) {
    let mut s = live(run, change);
    s.frames(frames);
    assert_picture(&s.stage.canvas, &format!("{name}.png"), 0);
}

#[test]
fn a_training_seen_live_looks_as_in_python() {
    let folder = Folder::new();
    let run = make_run(&folder, &VERSIONS);
    live_shot("live_3d", &run, 400, |_| {});
    live_shot("live_3d_brain", &run, 420, |o| {
        o.brain = true;
        o.rays = true;
    });
    live_shot("live_above", &run, 400, |o| o.from_above = true);
    live_shot("live_above_brain", &run, 100, |o| {
        o.from_above = true;
        o.brain = true;
    });
    let new = Folder::new();
    live_shot("live_waiting", &make_run(&new, &[]), 3, |_| {});
}

#[test]
fn the_ghosts_are_earlier_versions_on_a_log_scale() {
    let folder = Folder::new();
    let run = make_run(&folder, &VERSIONS);
    let s = live(&run, |_| {});
    let steps: Vec<u64> = s.get().ghosts().map(|g| g.version.steps).collect();
    assert_eq!(steps, [100_000, 300_000]);
    assert_eq!(s.get().current().unwrap().version.steps, 1_000_000);
    let ramps: Vec<usize> = s.get().ghosts().map(|g| g.ramp).collect();
    assert_eq!(ramps, [1, 2]);
    assert_eq!(live(&run, |o| o.ghosts = 0).get().ghosts().count(), 0);
    assert_eq!(live(&run, |o| o.ghosts = 3).get().ghosts().count(), 3);
}

#[test]
fn a_new_version_enters_at_the_end_of_the_lap_and_the_old_one_stays_as_a_ghost() {
    let folder = Folder::new();
    let run = make_run(&folder, &[(512, 2.5)]);
    let mut s = live(&run, |_| {});
    s.frames(5);
    assert_eq!(s.get().current().unwrap().version.steps, 512);
    let hud_notice = |s: &Session<LiveScreen>| {
        let screen = s.get();
        screen.game().unwrap().hud.notice().map(str::to_owned)
    };
    assert_eq!(hud_notice(&s).as_deref(), Some("Nueva versión: 512 pasos"));

    // A half written file waits.
    std::fs::write(run.checkpoint(900_000), "{\"format\":").unwrap();
    run.announce(900_000, 80.0).unwrap();
    s.frames(1);
    assert!(s.get().pending().is_none());

    save_version(&run, 1_000_000, 2.5);
    run.announce(1_000_000, 90.0).unwrap();
    s.frames(1);
    assert_eq!(s.get().pending().unwrap().steps, 1_000_000);
    assert_eq!(s.get().current().unwrap().version.steps, 512);
    for _ in 0..60 * 120 {
        s.frames(1);
        if s.get().pending().is_none() {
            break;
        }
    }
    assert_eq!(s.get().current().unwrap().version.steps, 1_000_000);
    let ghosts: Vec<u64> = s.get().ghosts().map(|g| g.version.steps).collect();
    assert_eq!(ghosts, [512]);
}

#[test]
fn the_brain_follows_only_the_current_version_and_only_while_open() {
    let folder = Folder::new();
    let run = make_run(&folder, &VERSIONS);
    let mut s = live(&run, |o| o.brain = true);
    s.frames(90);
    {
        let screen = s.get();
        assert!(screen.current().unwrap().values.len() > 5);
        assert!(
            screen
                .ghosts()
                .all(|g| !g.tracking() && g.values.is_empty())
        );
    }
    s.tap(Key::Char('t'));
    s.frames(30);
    assert!(s.get().from_above() && s.get().current().unwrap().tracking());
    s.tap(Key::Char('b'));
    s.frames(5);
    assert!(!s.get().brain_open() && !s.get().current().unwrap().tracking());
}

#[test]
fn keys_change_the_view_of_a_training_and_escape_leaves() {
    let folder = Folder::new();
    let run = make_run(&folder, &VERSIONS);
    let mut s = live(&run, |_| {});
    s.frames(5);
    assert_eq!(
        s.stage.ctx.window.title,
        "KART LAB: entrenamiento en directo"
    );
    s.tap(Key::Char('c'));
    s.tap(Key::Char('v'));
    s.tap(Key::Char('g'));
    s.frames(2);
    {
        let screen = s.get();
        let game = screen.game().unwrap();
        assert_eq!(game.camera(), CameraKind::Top);
        assert_eq!(game.variant(), Variant::Sunset);
        assert!(game.world.rays.is_some());
    }
    s.tap(Key::Escape);
    assert!(s.stage.is_over());
}

#[test]
fn the_notice_of_a_new_version_covers_no_panel() {
    let folder = Folder::new();
    let run = make_run(&folder, &[(1_000_000, 2.5)]);
    let mut s = live(&run, |o| o.brain = true);
    s.frames(40);
    let screen = s.get();
    let hud = &screen.game().unwrap().hud;
    let notice = hud.notice_rect().expect("the notice is up");
    assert!(hud.reserved().len() >= 5);
    assert!(hud.reserved().iter().all(|panel| !panel.overlaps(&notice)));
}

#[test]
fn the_map_and_its_panel_fill_the_canvas_with_palette_inks_on_a_bridge_too() {
    let folder = Folder::new();
    let run = make_run(&folder, &VERSIONS);
    let bridge = repo_track("ocho_puente");
    // The long name takes lines of its own instead of being cut.
    let lines = wrap_clip(&bridge.name, 88, 3, 1);
    assert!(lines.len() > 1 && lines.iter().all(|line| !line.ends_with('…')));
    let inks: Vec<u32> = (0..64).map(rgb).collect();
    let mut s = live(&run, |o| {
        o.from_above = true;
        o.brain = true;
        o.track = Some(bridge);
    });
    s.frames(200);
    assert!(s.stage.canvas.pixels.iter().all(|p| inks.contains(p)));
}

#[test]
fn a_run_without_a_configuration_is_refused() {
    let folder = Folder::new();
    let run = RunPaths {
        root: folder.path().to_owned(),
    };
    assert!(LiveScreen::new(LiveOptions::new(run)).is_err());
}

#[test]
fn labels_stay_whole_inside_the_map_and_apart() {
    let bounds = Rect::new(0, 0, 224, 180);
    let inside = |rect: Rect| rect.clip(&bounds) == rect;
    let widths = [72, 78, 66, 84];
    let spots = [(222.0, 90.0), (221.0, 92.0), (220.0, 91.0), (219.0, 93.0)];
    let corners = [
        (2.0, 90.0),
        (110.0, 1.0),
        (110.0, 178.0),
        (1.0, 1.0),
        (223.0, 179.0),
    ];
    for kart in spots.into_iter().chain(corners) {
        let mut placed = Vec::new();
        for width in widths {
            let rect = place_label(width, kart, bounds, &placed);
            assert!(inside(rect), "{kart:?} {width} {rect:?}");
            assert!(
                placed.iter().all(|p| !rect.overlaps(p)),
                "{kart:?} {rect:?}"
            );
            placed.push(rect);
        }
    }
    let bunched = [
        (110.0, 12.0),
        (110.0, 20.0),
        (110.0, 168.0),
        (5.0, 14.0),
        (219.0, 166.0),
    ];
    for kart in bunched {
        let mut placed = Vec::new();
        for width in widths {
            let rect = place_label(width, kart, bounds, &placed);
            assert!(inside(rect), "{kart:?} {width} {rect:?}");
            placed.push(rect);
        }
    }
    let rect = place_label(60, (100.0, 90.0), bounds, &[]);
    assert_eq!((rect.center_x(), rect.bottom()), (100, 85));
}

// -- the command line ---------------------------------------------------------------------------

fn kartlab(args: &[&str]) -> (bool, String) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_kartlab"))
        .args(args)
        .current_dir(repo)
        .output()
        .expect("the program runs");
    let errors = String::from_utf8_lossy(&output.stderr).into_owned();
    (output.status.success(), errors)
}

fn text(path: &Path) -> &str {
    path.to_str().expect("a readable path")
}

#[test]
fn the_commands_drive_and_live_save_captures_and_refuse_bad_tracks() {
    let folder = Folder::new();
    let run = make_run(&folder, &VERSIONS);
    let records = folder.path().join("records");
    let shot = folder.path().join("shot.png");
    let (done, errors) = kartlab(&[
        "drive",
        "--track",
        "canyon",
        "--time-trial",
        "--autopilot",
        "--records-dir",
        text(&records),
        "--at",
        "-12",
        "--lateral",
        "-1.5",
        "--frames",
        "90",
        "--screenshot",
        text(&shot),
    ]);
    assert!(done, "{errors}");
    assert_eq!(Surface::load_png(&shot).unwrap().size(), (320, 180));
    let drive_cases: [&[&str]; 2] = [
        &["--view", "topdown", "--camera", "track", "--color", "azul"],
        &[
            "--track-file",
            "tracks/ejemplo.json",
            "--rays",
            "--diagnostics",
        ],
    ];
    for extra in drive_cases {
        let mut args = vec!["drive", "--frames", "10", "--records-dir", text(&records)];
        args.extend_from_slice(extra);
        let (done, errors) = kartlab(&args);
        assert!(done, "{errors}");
    }
    let live_cases: [&[&str]; 2] = [
        &["--view", "topdown", "--brain", "--ghosts", "3"],
        &[
            "--track-file",
            "tracks/ejemplo.json",
            "--rays",
            "--camera",
            "chase",
        ],
    ];
    for extra in live_cases {
        let mut args = vec!["live", "--run", text(&run.root), "--frames", "10"];
        args.extend_from_slice(extra);
        let (done, errors) = kartlab(&args);
        assert!(done, "{errors}");
    }
    let bad = folder.path().join("mal.json");
    let design = r#"{"format": 1, "name": "x", "width": 12, "corners": []}"#;
    std::fs::write(&bad, design).unwrap();
    for command in ["drive", "live"] {
        let mut args = vec![command, "--track-file", text(&bad), "--frames", "1"];
        if command == "live" {
            args.extend(["--run", text(&run.root)]);
        }
        let (done, errors) = kartlab(&args);
        assert!(!done && errors.contains("Circuito no válido"), "{errors}");
    }
}
