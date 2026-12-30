//! The AI tries every design: its lap, or the place where it leaves the road.

use std::sync::Arc;
use std::time::{Duration, Instant};

use kart_core::track::Track;
use kart_core::trackfile::{TrackSpec, build_track};
use kart_train::run::RunPaths;
use kartlab::app::{Key, MouseButton};
use kartlab::editor::{EditorOptions, TestDriver};
use kartlab::paths::Paths;
use kartlab::play::aitimes::Answer;
use kartlab::play::drivers::PolicyDriver;
use kartlab::play::rival::{self, Stop};
use kartlab::play::runs::env_config;
use kartlab::play::versions::load_best_version;

use crate::common::assert_picture;
use crate::harness::{Folder, Session, repo, shipped_spec};

fn ai_of_the_game() -> RunPaths {
    RunPaths {
        root: Paths::new(repo()).built_in_ai(),
    }
}

/// An editor whose designs are tried by the AI of the game.
fn session(spec: &TrackSpec) -> Session {
    let options = EditorOptions {
        driver: Some(TestDriver {
            paths: Paths::new(Folder::new().project()),
            usual: Some(ai_of_the_game()),
        }),
        learn: Some(Box::new(|_, _| unreachable!("F6 is not pressed"))),
        ..EditorOptions::default()
    };
    Session::file("design", &spec.to_json(), options)
}

/// A narrow circuit that is valid, with a hairpin the AI does not manage.
fn hard() -> TrackSpec {
    TrackSpec {
        name: "Horquilla".to_owned(),
        width: 9.0,
        corners: vec![
            [18.0, 6.0, 15.0],
            [263.0, 53.0, 18.0],
            [312.0, 117.0, 20.0],
            [232.0, 244.0, 16.0],
            [20.0, 227.0, 17.0],
            [-95.0, 162.0, 15.0],
        ],
        ..shipped_spec("ejemplo")
    }
}

fn answer(session: &mut Session) -> Option<Answer> {
    session.frame();
    session.app().ai()
}

/// What the AI of the game does on a design, asked elsewhere.
fn expected(spec: &TrackSpec) -> Answer {
    let track = build_track(spec).unwrap();
    let nowhere = Paths::new(Folder::new().project());
    match rival::find(&nowhere, &track, Some(&ai_of_the_game())) {
        Some((_, laps)) => Answer::Lap {
            time: laps.best().lap_time,
            turbos: laps.turbos >= 3,
        },
        None => Answer::Lost(rival::stop(&ai_of_the_game(), &track)),
    }
}

#[test]
fn a_design_says_how_long_the_ai_takes_as_the_menu_does() {
    let spec = shipped_spec("ejemplo");
    let mut s = session(&spec);
    let found = answer(&mut s);
    assert!(matches!(found, Some(Answer::Lap { time, .. }) if time > 20.0));
    assert_eq!(found, Some(expected(&spec)));
    assert_picture(&s.stage.canvas, "editor/ai_lap.png", 0);
    // Also with a crossing, although it cannot learn those.
    let mut eight = session(&shipped_spec("ocho"));
    assert!(matches!(answer(&mut eight), Some(Answer::Lap { .. })));
    // With its start line held further back on the same straight nobody drives, until it is let go.
    let [x, y] = eight.spec().start.unwrap();
    let (line, further) = (eight.px(x, y), eight.px(x - 8.0, y - 14.0));
    eight.move_to(line);
    eight.down(line, MouseButton::Left);
    eight.move_to(further);
    assert_eq!(answer(&mut eight), Some(Answer::Pending));
    eight.up(further, MouseButton::Left);
    assert!(matches!(answer(&mut eight), Some(Answer::Lap { .. })));
}

/// The last place of a kart that drives until it leaves the road.
fn last_place(track: &Arc<Track>) -> [f64; 2] {
    let run = ai_of_the_game();
    let (version, config) = (load_best_version(&run).unwrap(), env_config(&run).unwrap());
    let mut driver = PolicyDriver::new(version, Arc::clone(track), &config).unwrap();
    driver.place(0.0, 2.0);
    let edge = track.half_width + config.off_track_tolerance;
    for _ in 0..60 * 600 {
        driver.step();
        let racer = driver.racer();
        if racer.position.lateral.abs() > edge {
            return [racer.kart.x, racer.kart.y];
        }
    }
    panic!("it never leaves the road");
}

#[test]
fn the_x_is_where_the_ai_leaves_the_road() {
    let spec = hard();
    let mut s = session(&spec);
    let at = last_place(&build_track(&spec).unwrap());
    let stop = Stop { at, off: true };
    assert_eq!(answer(&mut s), Some(Answer::Lost(Some(stop))));
    assert_picture(&s.stage.canvas, "editor/ai_stops.png", 0);
    // It moves with the map.
    s.key(Key::Char('-'));
    s.frame();
    let (x, y) = s.px(at[0], at[1]);
    let cyan = kart_render::ui::rgb(kart_render::ui::CYAN);
    assert_eq!(s.stage.canvas.get(x, y), cyan);
}

#[test]
fn only_a_valid_design_that_nobody_is_moving_is_tried() {
    let spec = shipped_spec("ejemplo");
    let mut s = session(&spec);
    let first = answer(&mut s);
    // A click that moves nothing changes nothing.
    let corner = s.corner(2);
    s.move_to(corner);
    s.down(corner, MouseButton::Left);
    assert_eq!(answer(&mut s), first);
    s.move_to((corner.0 - 6, corner.1 + 4));
    assert_eq!(answer(&mut s), Some(Answer::Pending));
    s.up((corner.0 - 6, corner.1 + 4), MouseButton::Left);
    let second = answer(&mut s);
    assert_eq!(second, Some(expected(&s.spec())));
    assert_ne!(second, first);
    // The scenery is not the road, and undoing brings back the first answer.
    s.key(Key::Char('d'));
    assert_eq!(answer(&mut s), second);
    s.ctrl('z');
    s.ctrl('z');
    assert_eq!(answer(&mut s), first);
    // With problems nobody drives it.
    let (from, to) = (s.corner(0), s.px(330.0, 250.0));
    s.drag(from, to);
    assert!(!s.valid());
    assert_eq!(s.app().ai(), None);
}

#[test]
fn an_answer_that_arrives_late_is_not_shown_on_another_design() {
    let mut s = session(&shipped_spec("ejemplo"));
    s.stage.ctx.interactive = true;
    let began = Instant::now();
    s.stage.frame(0.01); // it is asked about the first design,
    s.key(Key::PageUp); // which changes before the answer
    let mut design = s.spec();
    let mut waited = 0.0;
    let found = loop {
        s.stage.frame(0.01);
        waited += 0.01;
        match s.app().ai() {
            Some(Answer::Pending) => {}
            found => break found,
        }
        if waited > 0.5 && design.width < 14.0 {
            // And once more, now that it has been asked about the second one.
            s.key(Key::PageUp);
            design = s.spec();
            waited = 0.0;
        }
        std::thread::sleep(Duration::from_millis(2));
        assert!(began.elapsed() < Duration::from_secs(60), "no answer");
    };
    assert!(waited >= 0.3, "tried before it was left alone");
    assert_eq!(found, Some(expected(&design)));
}

#[test]
fn without_an_ai_the_panel_is_the_one_of_always() {
    let options = EditorOptions {
        driver: Some(TestDriver {
            paths: Paths::new(Folder::new().project()),
            usual: None,
        }),
        ..EditorOptions::default()
    };
    let design = shipped_spec("ejemplo").to_json();
    let mut alone = Session::file("ejemplo", &design, options);
    let mut plain = Session::file("ejemplo", &design, EditorOptions::default());
    assert_eq!((answer(&mut alone), answer(&mut plain)), (None, None));
    assert!(alone.stage.canvas.pixels == plain.stage.canvas.pixels);
}
