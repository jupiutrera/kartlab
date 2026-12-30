//! Mouse and keyboard on the map, and the verdict that follows.

use std::cell::RefCell;
use std::rc::Rc;

use kart_core::rng::Rng;
use kart_core::trackcheck::{MIN_CORNERS, analyze};
use kart_core::trackfile::{TrackSpec, build_track};
use kart_render::palette::rgb;
use kart_render::surface::Surface;
use kart_render::ui;
use kartlab::app::{Activity, Context, Event, Key, MouseButton, Pointer};
use kartlab::editor::EditorOptions;

use crate::harness::{Folder, Session, shipped, shipped_spec};

/// The colour of the verdict banner, at a pixel away from its border and its text.
fn banner(session: &mut Session) -> u32 {
    session.frame();
    session.stage.canvas.get(225, 35)
}

fn on_map((x, y): (i32, i32)) -> bool {
    (0..220).contains(&x) && (0..180).contains(&y)
}

#[test]
fn dragging_a_corner_moves_it_and_nothing_else() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    let start = s.corner(3);
    s.drag(start, (start.0 + 30, start.1 - 20));
    let zoom = s.app().view().zoom;
    let (old, new) = (before.corners[3], s.spec().corners[3]);
    assert!((new[0] - (old[0] + 30.0 / zoom)).abs() < 0.2);
    assert!((new[1] - (old[1] + 20.0 / zoom)).abs() < 0.2);
    assert_eq!(new[2], old[2]);
    assert_eq!(s.spec().corners[..3], before.corners[..3]);
    assert_eq!(s.spec().corners[4..], before.corners[4..]);
    assert!(s.app().model().dirty());
    assert_eq!(s.app().model().undo_depth(), 1);
    assert_eq!(s.app().selected(), Some(3));
    s.ctrl('z');
    assert_eq!(s.spec(), before);
    assert!(!s.app().model().dirty());
}

#[test]
fn with_ctrl_a_dragged_corner_snaps_to_five_metres() {
    let mut s = Session::shipped("ejemplo");
    let start = s.corner(1);
    s.event(Event::KeyDown(Key::Ctrl));
    s.drag(start, (start.0 + 9, start.1 + 13));
    s.event(Event::KeyUp(Key::Ctrl));
    let corner = s.spec().corners[1];
    assert_eq!((corner[0] % 5.0, corner[1] % 5.0), (0.0, 0.0));
}

#[test]
fn a_click_on_a_side_inserts_a_corner_there() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    let middle = s.midpoint(0);
    s.click(middle);
    let after = s.spec();
    assert_eq!(after.corners.len(), before.corners.len() + 1);
    let [x, y, radius] = after.corners[1];
    let ([ax, ay, ar], [bx, by, br]) = (before.corners[0], before.corners[1]);
    assert!(((x - ax) * (by - ay) - (y - ay) * (bx - ax)).abs() < 33.0);
    assert_eq!(after.corners[0], before.corners[0]);
    assert_eq!(after.corners[2..], before.corners[1..]);
    assert_eq!(radius, ((ar + br) / 2.0).round_ties_even());
    assert_eq!(s.app().selected(), Some(1));
    assert!(s.valid(), "a corner on a straight side changes nothing");
    s.ctrl('z');
    assert_eq!(s.spec(), before);
}

#[test]
fn dragging_from_a_side_inserts_and_places_in_one_undo_step() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    let middle = s.midpoint(1);
    s.drag(middle, (middle.0 + 25, middle.1 + 25));
    assert_eq!(s.spec().corners.len(), before.corners.len() + 1);
    assert_eq!(s.app().model().undo_depth(), 1);
    s.ctrl('z');
    assert_eq!(s.spec(), before);
}

#[test]
fn a_right_click_or_del_removes_a_corner() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    let corner = s.corner(2);
    s.click_with(corner, MouseButton::Right);
    let mut expected = before.corners.clone();
    expected.remove(2);
    assert_eq!(s.spec().corners, expected);
    s.ctrl('z');
    assert_eq!(s.spec(), before);
    let corner = s.corner(5);
    s.click(corner);
    s.key(Key::Delete);
    let mut expected = before.corners.clone();
    expected.remove(5);
    assert_eq!(s.spec().corners, expected);
    assert_eq!(s.app().selected(), None);
}

#[test]
fn a_circuit_never_has_fewer_than_three_corners() {
    let mut spec = shipped_spec("ejemplo");
    spec.corners.truncate(MIN_CORNERS);
    let mut s = Session::design(&spec);
    let corner = s.corner(0);
    s.click_with(corner, MouseButton::Right);
    assert_eq!(s.spec().corners.len(), MIN_CORNERS);
    assert!(s.message().contains("al menos"));
}

#[test]
fn the_wheel_changes_the_radius_over_a_corner_and_zooms_elsewhere() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    let corner = s.corner(4);
    let zoom = s.app().view().zoom;
    s.wheel(corner, 1.0);
    s.wheel(corner, 1.0);
    assert_eq!(s.spec().corners[4][2], before.corners[4][2] + 4.0);
    assert_eq!(s.app().view().zoom, zoom);
    s.event(Event::KeyDown(Key::Shift));
    s.wheel(corner, -1.0);
    s.event(Event::KeyUp(Key::Shift));
    assert_eq!(s.spec().corners[4][2], before.corners[4][2] - 6.0);
    assert_eq!(s.app().model().undo_depth(), 1);
    s.ctrl('z');
    assert_eq!(s.spec(), before);

    let empty = (110, 95);
    let world = s.app().view().to_world((110.0, 95.0));
    s.wheel(empty, 2.0);
    assert!(s.app().view().zoom > zoom);
    let now = s.app().view().to_world((110.0, 95.0));
    assert!((now[0] - world[0]).abs() < 1e-9 && (now[1] - world[1]).abs() < 1e-9);
    assert_eq!(s.spec(), before);
}

/// A touchpad sends each notch in small parts, and each of them used to count as a whole one.
#[test]
fn a_touchpad_changes_the_radius_as_much_as_a_wheel() {
    let mut s = Session::shipped("ejemplo");
    let corner = s.corner(4);
    let radius = |s: &Session| s.spec().corners[4][2];
    let before = radius(&s);
    for _ in 0..9 {
        s.wheel(corner, 0.1);
    }
    assert_eq!(radius(&s), before);
    s.wheel(corner, 0.1);
    assert_eq!(radius(&s), before + 2.0);
    // The other way starts from zero, whatever was left.
    for _ in 0..9 {
        s.wheel(corner, 0.1);
    }
    for _ in 0..10 {
        s.wheel(corner, -0.1);
    }
    assert_eq!(radius(&s), before);
    // Elsewhere every part counts: the zoom is smooth.
    let zoom = s.app().view().zoom;
    s.wheel((110, 95), 0.1);
    assert!(s.app().view().zoom > zoom);
}

#[test]
fn the_view_moves_with_the_middle_button_or_space_and_never_edits() {
    let mut s = Session::shipped("ejemplo");
    let spec = s.spec();
    let view = *s.app().view();
    s.drag_with((100, 100), (115, 95), MouseButton::Middle);
    let moved = *s.app().view();
    assert!((moved.cx - (view.cx - 15.0 / view.zoom)).abs() < 1e-9);
    assert!((moved.cy - (view.cy - 5.0 / view.zoom)).abs() < 1e-9);
    s.event(Event::KeyDown(Key::Space));
    let corner = s.corner(0);
    s.drag(corner, (corner.0 - 10, corner.1)); // even over a corner
    s.event(Event::KeyUp(Key::Space));
    assert!((s.app().view().cx - (moved.cx + 10.0 / view.zoom)).abs() < 1e-9);
    assert_eq!(s.spec(), spec);
}

#[test]
fn keys_zoom_and_f_fits_the_circuit_again() {
    let mut s = Session::shipped("ejemplo");
    let zoom = s.app().view().zoom;
    s.key(Key::Char('+'));
    assert!((s.app().view().zoom - zoom * 1.25).abs() < 1e-9);
    s.key(Key::Char('-'));
    s.key(Key::Char('-'));
    assert!(s.app().view().zoom < zoom);
    s.drag_with((10, 10), (200, 170), MouseButton::Middle);
    s.key(Key::Char('f'));
    assert!((s.app().view().zoom - zoom).abs() < 1e-9);
    assert!((0..s.spec().corners.len()).all(|i| on_map(s.corner(i))));
}

#[test]
fn arrows_nudge_the_chosen_corner() {
    let mut s = Session::shipped("ejemplo");
    let corner = s.corner(1);
    s.click(corner);
    let [x, y, _] = s.spec().corners[1];
    s.key(Key::Right);
    s.key_with(&[Key::Shift], Key::Up);
    assert_eq!(s.spec().corners[1][..2], [x + 1.0, y + 10.0]);
    assert_eq!(s.app().model().undo_depth(), 1);
    s.event(Event::KeyRepeat(Key::Right));
    assert_eq!(s.spec().corners[1][0], x + 2.0, "a held arrow repeats");
}

#[test]
fn width_and_scenery_change_with_keys_and_panel_buttons() {
    let mut s = Session::shipped("ejemplo");
    let (width, seed) = (s.spec().width, s.spec().decoration_seed);
    s.key(Key::PageUp);
    assert_eq!(s.spec().width, width + 1.0);
    s.key(Key::Char('d'));
    s.key_with(&[Key::Shift], Key::Char('d'));
    s.key_with(&[Key::Shift], Key::Char('d'));
    assert_eq!(s.spec().decoration_seed, seed - 1);
    s.click(kartlab::editor::PanelButton::Narrower.rect().center());
    s.click(kartlab::editor::PanelButton::NextScenery.rect().center());
    assert_eq!((s.spec().width, s.spec().decoration_seed), (width, seed));
    s.key(Key::PageDown);
    s.key(Key::PageDown);
    assert_eq!(s.spec().width, width - 2.0);
}

#[test]
fn a_cut_turns_the_verdict_red_at_once_and_undo_turns_it_green() {
    let mut s = Session::shipped("ejemplo");
    assert_eq!(banner(&mut s), rgb(ui::GREEN));
    let start = s.corner(0);
    let target = s.px(330.0, 250.0);
    s.move_to(start);
    s.down(start, MouseButton::Left);
    s.move_to(target);
    assert_eq!(banner(&mut s), rgb(ui::RED), "while still dragging");
    s.up(target, MouseButton::Left);
    assert_eq!(s.codes(), ["polygon_cross"]);
    assert_eq!(s.app().analysis().problems[0].corners.len(), 4);
    s.ctrl('z');
    assert_eq!(banner(&mut s), rgb(ui::GREEN));
    assert!(s.valid());
}

#[test]
fn the_panel_lists_the_problems_and_a_click_focuses_one() {
    let mut s = Session::shipped("ejemplo");
    let (moved, onto) = (s.corner(1), s.corner(0));
    s.drag(moved, onto);
    s.frame();
    let problems = s.app().analysis().problems.clone();
    let listed: Vec<usize> = s.app().issue_rows().iter().map(|&(_, i)| i).collect();
    assert_eq!(listed, (0..problems.len()).collect::<Vec<_>>());
    let row = s.app().issue_rows()[0].0;
    s.click(row.center());
    assert!(
        problems[0]
            .corners
            .contains(&s.app().selected().expect("a corner"))
    );
    assert_eq!(s.message(), problems[0].message);
}

#[test]
fn the_road_on_screen_is_the_one_the_game_builds() {
    let s = Session::shipped("ejemplo");
    let track = build_track(&s.spec()).expect("valid");
    assert_eq!(s.app().analysis().points.as_ref(), Some(&track.points));
}

#[test]
fn a_second_button_or_a_key_during_a_drag_changes_nothing_else() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    let (start, other) = (s.corner(2), s.corner(5));
    s.move_to(start);
    s.down(start, MouseButton::Left);
    s.down(other, MouseButton::Right);
    s.up(other, MouseButton::Right);
    s.key(Key::Delete);
    s.key(Key::PageUp);
    s.move_to((start.0 + 10, start.1));
    s.up((start.0 + 10, start.1), MouseButton::Left);
    assert_eq!(s.spec().corners.len(), before.corners.len());
    assert_eq!(s.spec().width, before.width);
    assert_ne!(s.spec().corners[2], before.corners[2]);
    assert_eq!(s.app().model().undo_depth(), 1);
}

#[test]
fn losing_the_keyboard_ends_the_drag() {
    let mut s = Session::shipped("ejemplo");
    let start = s.corner(2);
    s.down(start, MouseButton::Left);
    s.move_to((start.0 + 10, start.1));
    s.event(Event::FocusLost);
    assert!(!s.app().model().dragging());
    assert_eq!(s.app().model().undo_depth(), 1);
}

#[test]
fn the_pointer_and_the_title_say_what_is_going_on() {
    let mut s = Session::shipped("ejemplo");
    s.frame();
    assert_eq!(
        s.stage.ctx.window.title,
        "Bahía del Faro, KART LAB: editor de circuitos"
    );
    let (corner, side) = (s.corner(2), s.midpoint(0));
    s.move_to(corner);
    s.frame();
    assert_eq!(s.stage.ctx.window.pointer, Pointer::Hand);
    s.move_to(side);
    s.frame();
    assert_eq!(s.stage.ctx.window.pointer, Pointer::Cross);
    s.down(corner, MouseButton::Left);
    s.frame();
    assert_eq!(s.stage.ctx.window.pointer, Pointer::Move);
    s.up(corner, MouseButton::Left);
    s.key(Key::PageUp);
    s.frame();
    assert!(s.stage.ctx.window.title.starts_with("Bahía del Faro*,"));
}

#[test]
fn hard_work_with_the_mouse_can_all_be_undone() {
    let mut s = Session::shipped("ejemplo");
    let moves = [
        (40, 30),
        (-80, 10),
        (15, -90),
        (200, 120),
        (-150, -60),
        (5, 5),
    ];
    for (i, (dx, dy)) in moves.into_iter().enumerate() {
        let start = s.corner(i);
        s.drag(start, (start.0 + dx, start.1 + dy));
        s.frame();
    }
    for _ in 0..20 {
        s.ctrl('z');
    }
    assert_eq!(s.spec(), shipped_spec("ejemplo"));
    assert!(s.valid());
}

#[test]
fn after_any_order_of_edits_the_verdict_is_the_validators() {
    let mut rng = Rng::new(5);
    let mut s = Session::shipped("ejemplo");
    for _ in 0..40 {
        match rng.integers(5) {
            0 => {
                let corner = rng.integers(9) as usize;
                let start = s.corner(corner);
                let to = (rng.integers(220) as i32, rng.integers(180) as i32);
                s.drag(start, to);
            }
            1 => s.ctrl('z'),
            2 => s.ctrl('y'),
            3 => s.key(Key::PageUp),
            _ => s.key(Key::PageDown),
        }
        if rng.integers(2) == 0 {
            s.frame();
        }
    }
    s.frame();
    let messages = |a: &kart_core::trackcheck::Analysis| {
        a.problems
            .iter()
            .map(|p| p.message.clone())
            .collect::<Vec<_>>()
    };
    let expected = analyze(&s.spec(), true);
    assert_eq!(messages(s.app().analysis()), messages(&expected));
}

#[test]
fn the_help_closes_with_esc_before_the_editor_does() {
    let mut s = Session::shipped("ejemplo");
    s.key(Key::Char('h'));
    assert!(s.app().help_shown());
    s.frame();
    s.key(Key::Escape);
    assert!(!s.app().help_shown() && !s.stage.is_over());
    s.key(Key::Escape);
    assert!(s.stage.is_over());
}

/// It covers the map: nothing done with it open is meant for what is under it.
#[test]
fn with_the_help_open_nothing_changes_the_design() {
    let mut s = Session::shipped("ejemplo");
    s.key(Key::PageUp); // something to undo and to save
    let (before, saved) = (s.spec(), std::fs::read(s.path()).unwrap());
    let (corner, edge) = (s.corner(4), s.midpoint(0));
    s.key(Key::Char('h'));
    s.click_with(corner, MouseButton::Right);
    s.wheel(corner, 1.0);
    for key in [Key::Delete, Key::PageDown, Key::Char('d'), Key::F(2)] {
        s.key(key);
    }
    s.ctrl('z');
    s.ctrl('s');
    s.frame();
    assert!(s.app().help_shown() && s.app().prompt().is_none());
    assert_eq!(s.spec(), before);
    assert_eq!(std::fs::read(s.path()).unwrap(), saved);

    s.click(edge);
    assert!(!s.app().help_shown(), "a click closes it");
    assert_eq!(s.spec(), before, "and does nothing else");
    s.click(edge);
    assert_eq!(s.spec().corners.len(), before.corners.len() + 1);
}

#[test]
fn the_warning_of_unsaved_changes_is_not_left_under_the_help() {
    let mut s = Session::blank();
    s.key(Key::Char('h'));
    s.stage.request_quit();
    assert!(!s.stage.is_over() && s.message().contains("Sin guardar"));
    assert!(!s.app().help_shown());
    s.stage.request_quit();
    assert!(s.stage.is_over());
}

#[test]
fn leaving_with_unsaved_changes_asks_twice() {
    let mut s = Session::shipped("ejemplo");
    s.key(Key::PageUp);
    s.key(Key::Escape);
    assert!(!s.stage.is_over() && s.message().contains("Sin guardar"));
    s.stage.frame(5.0); // the warning has gone: it asks again
    s.key(Key::Escape);
    assert!(!s.stage.is_over());
    s.key(Key::Escape);
    assert!(s.stage.is_over());
}

#[test]
fn closing_the_window_with_unsaved_changes_asks_twice() {
    let mut s = Session::blank();
    s.stage.request_quit();
    assert!(!s.stage.is_over() && s.message().contains("Sin guardar"));
    s.stage.request_quit();
    assert!(s.stage.is_over());
}

// -- F5 --------------------------------------------------------------------------------------

/// The screen that would drive the circuit.
struct Driving;

impl Activity for Driving {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if *event == Event::KeyDown(Key::Escape) {
            ctx.close();
        }
    }
    fn frame(&mut self, _: &mut Surface, _: &mut Context) {}
}

/// The designs given to drive, each with the length of its track in samples.
type Driven = Rc<RefCell<Vec<(TrackSpec, usize)>>>;

/// An editor whose F5 keeps note of what it was given to drive.
fn with_try_out(name: &str) -> (Session, Driven) {
    let driven = Rc::new(RefCell::new(Vec::new()));
    let seen = driven.clone();
    let options = EditorOptions {
        try_out: Some(Box::new(move |spec, track| {
            seen.borrow_mut().push((spec, track.points.len()));
            Box::new(Driving)
        })),
        ..EditorOptions::default()
    };
    (Session::file(name, &shipped(name), options), driven)
}

#[test]
fn f5_drives_the_design_on_top_without_writing_anything() {
    let (mut s, driven) = with_try_out("ejemplo");
    s.key(Key::PageUp);
    let design = s.spec();
    s.key(Key::F(5));
    assert_eq!(s.stage.depth(), 2);
    assert_eq!(driven.borrow()[0].0, design);
    assert!(driven.borrow()[0].1 > 100);
    s.key(Key::Escape); // back from driving
    assert_eq!(s.stage.depth(), 1);
    assert_eq!(s.spec(), design);
    assert!(s.app().model().dirty());
    let files = std::fs::read_dir(s.folder.project().join("tracks")).unwrap();
    assert_eq!(files.count(), 1);
    assert_eq!(
        std::fs::read_to_string(s.path()).unwrap(),
        shipped("ejemplo")
    );
    s.key(Key::Char('t'));
    assert_eq!(driven.borrow().len(), 2);
}

#[test]
fn closing_the_window_while_driving_shows_the_warning_of_the_editor() {
    let (mut s, _) = with_try_out("ejemplo");
    s.key(Key::PageUp);
    s.key(Key::F(5));
    s.stage.request_quit();
    assert_eq!(s.stage.depth(), 1);
    assert!(s.message().contains("Sin guardar"));
    s.stage.request_quit();
    assert!(s.stage.is_over());
}

#[test]
fn only_a_valid_design_can_be_driven() {
    let (mut s, driven) = with_try_out("ejemplo");
    let (start, target) = (s.corner(0), s.px(330.0, 250.0));
    s.drag(start, target);
    s.key(Key::F(5));
    assert!(driven.borrow().is_empty() && s.stage.depth() == 1);
    assert!(s.message().contains("problemas"));
}

#[test]
fn f6_has_the_ai_learn_a_valid_design_without_crossings() {
    let editor = |name: &str| {
        let learned = Rc::new(RefCell::new(Vec::new()));
        let seen = learned.clone();
        let options = EditorOptions {
            learn: Some(Box::new(move |spec, _| {
                seen.borrow_mut().push(spec);
                Box::new(Driving)
            })),
            ..EditorOptions::default()
        };
        (Session::file(name, &shipped(name), options), learned)
    };
    let (mut s, learned) = editor("ejemplo");
    s.key(Key::PageUp);
    let design = s.spec();
    s.key(Key::F(6));
    assert_eq!((s.stage.depth(), learned.borrow().len()), (2, 1));
    assert_eq!(learned.borrow()[0], design);
    s.key(Key::Escape); // back, with the design as it was
    assert!(s.spec() == design && s.app().model().dirty());
    // With problems, not.
    let (start, target) = (s.corner(0), s.px(330.0, 250.0));
    s.drag(start, target);
    s.key(Key::F(6));
    assert_eq!((s.stage.depth(), learned.borrow().len()), (1, 1));
    assert!(s.message().contains("problemas"));

    let (mut s, learned) = editor("ocho");
    s.key(Key::F(6));
    assert!(learned.borrow().is_empty());
    assert_eq!(s.message(), "La IA no aprende circuitos con cruces");
}

#[test]
fn a_new_circuit_in_an_empty_project_opens_unsaved() {
    let s = Session::start(Folder::new(), kartlab::editor::new_track(), None, {
        EditorOptions {
            new: true,
            ..EditorOptions::default()
        }
    });
    assert!(s.app().model().dirty());
    assert_eq!(s.message(), "Clic en un borde para añadir esquinas");
}
