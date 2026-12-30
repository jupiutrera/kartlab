//! Crossings and bridges.

use kart_core::geometry::dist;
use kart_core::levels::Over;
use kart_core::rng::Rng;
use kart_core::trackcheck::{analyze, probe_centerline};
use kart_core::trackfile::{TrackSpec, build_track, load_track_file};
use kart_render::ui::LINE;
use kartlab::app::{Key, MouseButton, Pointer};
use kartlab::editor::{EditorModel, PanelButton};

use crate::common::assert_picture;
use crate::harness::{Session, shipped, shipped_spec};

/// A figure eight drawn from the template for a new circuit: one corner out, five dragged.
fn drawn_eight() -> Session {
    let mut s = Session::blank();
    let corner = s.corner(5);
    s.click_with(corner, MouseButton::Right);
    s.key(Key::Char('-'));
    s.key(Key::Char('-'));
    for (i, [x, y, _]) in shipped_spec("ocho_puente").corners.into_iter().enumerate() {
        let (from, to) = (s.corner(i), s.px(x, y));
        s.drag(from, to);
    }
    s.move_to((5, 90));
    s.frame();
    s
}

fn key(s: &mut Session, letter: char) {
    s.key(Key::Char(letter));
    s.frame();
}

fn cross(s: &Session) -> (i32, i32) {
    let [x, y] = s.spec().crossings[0];
    s.px(x, y)
}

#[test]
fn a_drawn_figure_eight_offers_to_make_the_crossing() {
    let mut s = drawn_eight();
    assert_eq!(s.codes(), ["polygon_cross"]);
    assert!(s.app().analysis().problems[0].is_cut());
    assert!(s.app().hints()[0].starts_with("C "));
}

#[test]
fn c_declares_the_cut_in_one_undo_step() {
    let mut s = drawn_eight();
    let before = s.spec();
    key(&mut s, 'c');
    assert_eq!(s.spec().crossings.len(), 1);
    assert!(s.spec().start.is_some());
    assert_eq!(s.app().selected_crossing(), Some(0));
    assert!(s.valid());
    assert_eq!(s.app().analysis().crossings, 1);
    s.ctrl('z');
    assert_eq!(s.spec(), before);
    s.ctrl('y');
    assert_eq!(s.spec().crossings.len(), 1);
}

#[test]
fn a_click_on_the_notice_makes_the_crossing_too() {
    let mut s = drawn_eight();
    let row = s.app().issue_rows()[0].0;
    s.click(row.center());
    assert_eq!(s.spec().crossings.len(), 1);
    assert!(s.valid());
}

#[test]
fn c_says_why_there_is_nothing_to_declare() {
    let mut s = Session::shipped("ejemplo");
    key(&mut s, 'c');
    assert_eq!(s.message(), "El circuito no se corta consigo mismo");
    assert_eq!(s.spec(), shipped_spec("ejemplo"));

    let mut done = Session::shipped("ocho");
    key(&mut done, 'c');
    assert_eq!(done.message(), "Todos los cortes ya son cruces");

    // It cuts itself, but no road can be built to say where.
    let mut broken = drawn_eight();
    let (from, to) = (broken.corner(1), broken.corner(0));
    broken.drag(from, to);
    broken.frame();
    assert!(broken.app().analysis().points.is_none());
    key(&mut broken, 'c');
    assert_eq!(broken.message(), "Corrige antes los otros problemas");
}

#[test]
fn a_made_crossing_saves_and_loads() {
    let mut s = drawn_eight();
    key(&mut s, 'c');
    let target = s.track_file("mi-ocho.json");
    assert!(s.app_mut().save(Some(target.clone())));
    let text = std::fs::read_to_string(&target).unwrap();
    assert!(text.contains("\"format\": 2") && text.contains("\"start\""));
    assert!(!text.contains("\"bridge\""));
    let track = load_track_file(&target).unwrap();
    assert_eq!(track.crossings.len(), 1);
    assert!(track.levels.is_none());
    assert_eq!(text, s.spec().to_json());
}

#[test]
fn a_click_on_the_x_chooses_the_crossing_and_elsewhere_clears_it() {
    let mut s = Session::shipped("ocho");
    let x = cross(&s);
    s.click(x);
    assert_eq!(
        (s.app().selected_crossing(), s.app().selected()),
        (Some(0), None)
    );
    let corner = s.corner(0);
    s.click(corner);
    assert_eq!(
        (s.app().selected_crossing(), s.app().selected()),
        (None, Some(0))
    );
    s.click(x);
    s.click((10, 10));
    assert_eq!(
        (s.app().selected_crossing(), s.app().selected()),
        (None, None)
    );
}

#[test]
fn b_makes_the_bridge_and_o_swaps_the_branch_over() {
    let mut s = drawn_eight();
    key(&mut s, 'c');
    key(&mut s, 'b');
    assert_eq!(
        s.spec().bridge.map(|b| (b.crossing, b.over.key())),
        Some((0, "second"))
    );
    assert_eq!(
        s.app().crossing_note(),
        ["CRUCE 1: PUENTE", "ARRIBA: RAMA 2"]
    );
    key(&mut s, 'o');
    assert_eq!(s.spec().bridge.map(|b| b.over.key()), Some("first"));
    assert_eq!(s.app().crossing_note()[1], "ARRIBA: RAMA 1");
    assert!(s.valid());
    let target = s.track_file("mi-puente.json");
    assert!(s.app_mut().save(Some(target.clone())));
    assert!(load_track_file(&target).unwrap().levels.is_some());
    key(&mut s, 'b');
    assert!(s.spec().bridge.is_none());
    assert_eq!(s.app().crossing_note(), ["CRUCE 1: A NIVEL"]);
}

#[test]
fn b_and_o_need_a_crossing_and_o_a_bridge() {
    let mut s = Session::shipped("ocho");
    key(&mut s, 'b');
    assert_eq!(s.message(), "Elige un cruce con un clic en su X");
    let x = cross(&s);
    s.click(x);
    key(&mut s, 'o');
    assert!(s.message().contains("a nivel"));
    assert_eq!(s.spec(), shipped_spec("ocho"));
}

#[test]
fn there_is_at_most_one_bridge() {
    let two = TrackSpec {
        crossings: vec![[0.0, 0.0], [400.0, 0.0]],
        start: None,
        ..shipped_spec("ocho")
    };
    let mut s = Session::design(&two);
    let x = s.px(0.0, 0.0);
    s.click(x);
    key(&mut s, 'b');
    // The crossing that does not exist is out of the view until it is shrunk.
    for _ in 0..3 {
        key(&mut s, '-');
    }
    let other = s.px(400.0, 0.0);
    s.click(other);
    assert_eq!(s.app().selected_crossing(), Some(1));
    key(&mut s, 'b');
    assert_eq!(s.spec().bridge.map(|b| b.crossing), Some(0));
    assert_eq!(s.message(), "Ya hay un puente en el cruce 1");
}

#[test]
fn del_removes_the_chosen_crossing_and_the_file_is_plain_again() {
    let mut s = drawn_eight();
    key(&mut s, 'c');
    key(&mut s, 'b');
    s.key(Key::Delete);
    let spec = s.spec();
    assert!(spec.crossings.is_empty() && spec.start.is_none() && spec.bridge.is_none());
    let text = spec.to_json();
    assert!(text.contains("\"format\": 1") && !text.contains("\"crossings\""));
    assert_eq!(s.codes(), ["polygon_cross"], "it still cuts itself");
    assert_eq!(s.app().selected_crossing(), None);
}

#[test]
fn del_and_right_click_remove_what_is_under_the_pointer() {
    let corners = shipped_spec("ocho").corners.len();
    let mut s = Session::shipped("ocho");
    let x = cross(&s);
    s.click(x);
    let corner = s.corner(1);
    s.move_to(corner);
    s.key(Key::Delete);
    assert_eq!(
        s.spec().corners.len(),
        corners - 1,
        "the corner, not the chosen X"
    );
    assert_eq!(s.spec().crossings.len(), 1);

    let mut s = Session::shipped("ocho");
    let corner = s.corner(1);
    s.click(corner);
    let x = cross(&s);
    s.move_to(x);
    s.key(Key::Delete);
    assert_eq!(
        (s.spec().crossings.len(), s.spec().corners.len()),
        (0, corners)
    );

    let mut s = Session::shipped("ocho");
    let x = cross(&s);
    s.click_with(x, MouseButton::Right);
    assert_eq!(
        (s.spec().crossings.len(), s.spec().corners.len()),
        (0, corners)
    );
}

#[test]
fn a_dragged_corner_takes_the_crossing_with_the_real_cut() {
    let mut s = drawn_eight();
    key(&mut s, 'c');
    let before = s.spec();
    let [x, y, _] = before.corners[1];
    let (from, to) = (s.corner(1), s.px(x + 25.0, y + 15.0));
    s.drag(from, to);
    assert_ne!(s.spec().crossings, before.crossings);
    assert!(s.valid());
    let real = build_track(&s.spec()).unwrap().crossings[0];
    let [cx, cy] = s.spec().crossings[0];
    assert!((real.x - cx).abs() < 0.6 && (real.y - cy).abs() < 0.6);
    s.ctrl('z');
    assert_eq!(s.spec(), before, "one step, crossing included");
}

#[test]
fn when_the_cut_goes_the_crossing_stays_and_says_why() {
    let mut s = Session::shipped("ocho");
    let (from, to) = (s.corner(0), s.px(40.0, 60.0));
    s.drag(from, to);
    s.frame();
    assert!(!s.spec().crossings.is_empty());
    let problems = s.app().analysis().problems.clone();
    let missing = problems
        .iter()
        .find(|p| p.code == "crossing_missing")
        .unwrap();
    assert_eq!(missing.crossing, Some(0));
    assert!(!missing.points.is_empty());
    let target = s.track_file("x.json");
    assert!(s.app_mut().save(Some(target.clone())));
    assert!(s.app().is_draft() && !target.exists());
}

/// The start line on the screen.
fn start_line(s: &Session) -> (i32, i32) {
    let [x, y] = s.spec().start.expect("a design with crossings");
    s.px(x, y)
}

/// In the eight, the middle of the straight from the first corner to the second one: the only
/// place of that side with 30 m of straight road before the line and after it.
const OTHER_STRAIGHT: [f64; 2] = [-160.7, -10.6];

#[test]
fn the_start_line_is_dragged_along_the_road() {
    let mut s = Session::shipped("ocho");
    let before = s.spec();
    let line = start_line(&s);
    s.move_to(line);
    s.frame();
    assert_eq!(s.stage.ctx.window.pointer, Pointer::Hand);
    // To the other straight, with the pointer on the grass beside it.
    let [x, y] = OTHER_STRAIGHT;
    let beside = s.px(x - 14.0, y - 3.6);
    s.drag(line, beside);
    let [x, y] = s.spec().start.unwrap();
    assert!(dist([x, y], OTHER_STRAIGHT) < 4.0, "{x} {y}");
    assert!(s.valid());
    let track = build_track(&s.spec()).unwrap();
    let place = track.locate_following(x, y, Some(0));
    assert!(place.lateral.abs() < 0.1, "in the middle of the road");
    assert!(dist(track.points[0], [x, y]) < 1.0, "the lap starts there");
    let moved_back = TrackSpec {
        start: before.start,
        ..s.spec()
    };
    assert_eq!(moved_back, before, "nothing else has moved");
    assert_eq!(s.app().model().undo_depth(), 1);
    s.ctrl('z');
    assert_eq!(s.spec(), before);
}

#[test]
fn the_same_road_goes_over_wherever_the_start_line_is() {
    let mut s = Session::shipped("ocho_puente");
    // The heading of the road on top at the bridge.
    let on_top = |s: &Session| {
        let track = build_track(&s.spec()).unwrap();
        let cut = track.crossings[0];
        let at = match s.spec().bridge.unwrap().over {
            Over::First => cut.index_a,
            Over::Second => cut.index_b,
        };
        let ([ax, ay], [bx, by]) = (track.points[at], track.points[at + 1]);
        (by - ay).atan2(bx - ax)
    };
    let (before, over) = (on_top(&s), s.spec().bridge.unwrap().over);
    // Past one of its two branches: the first one is now the other.
    let [x, y] = OTHER_STRAIGHT;
    let (line, side) = (start_line(&s), s.px(x, y));
    s.drag(line, side);
    assert_ne!(s.spec().bridge.unwrap().over, over);
    assert!((on_top(&s) - before).abs() < 0.05);
    // And back, past the other one.
    let (line, side) = (start_line(&s), s.px(206.6, -54.3));
    s.drag(line, side);
    assert_eq!(s.spec().bridge.unwrap().over, over);
    assert!((on_top(&s) - before).abs() < 0.05 && s.valid());
}

#[test]
fn a_start_line_in_a_bend_is_in_sight_and_can_be_dragged_out() {
    let eight = shipped_spec("ocho");
    let [x, y, _] = eight.corners[3];
    let away = |p: &[f64; 2]| dist(*p, [x, y]);
    let road = probe_centerline(&eight).unwrap();
    let bend = road
        .into_iter()
        .min_by(|a, b| away(a).total_cmp(&away(b)))
        .unwrap();
    let mut s = Session::design(&TrackSpec {
        start: Some(bend),
        ..eight
    });
    assert_eq!(s.codes(), ["start_in_curve"]);
    let line = start_line(&s);
    s.move_to(line);
    s.frame();
    assert_picture(&s.stage.canvas, "editor/start_in_curve.png", 0);
    let straight = s.px(206.6, -54.3);
    s.drag(line, straight);
    assert!(s.valid());
}

#[test]
fn without_crossings_the_start_line_is_not_a_handle() {
    let mut s = Session::shipped("ejemplo");
    let corners = s.spec().corners.len();
    let [x, y] = build_track(&s.spec()).unwrap().points[0];
    let line = s.px(x, y);
    s.drag(line, (line.0, line.1 + 9));
    assert_eq!(s.spec().start, None);
    assert_eq!(s.spec().corners.len(), corners + 1, "a corner, as always");
}

#[test]
fn an_oblique_crossing_blames_the_x_and_a_click_on_the_reason_chooses_it() {
    let oblique = TrackSpec {
        corners: vec![
            [-300.0, -150.0, 40.0],
            [-300.0, 150.0, 40.0],
            [300.0, -150.0, 40.0],
            [300.0, 150.0, 40.0],
        ],
        crossings: vec![[0.0, 0.0]],
        start: None,
        ..shipped_spec("ocho")
    };
    let mut s = Session::design(&oblique);
    assert_eq!(s.codes(), ["crossing_oblique"]);
    let problem = s.app().analysis().problems[0].clone();
    assert!(problem.message.contains("60°") && problem.corners.is_empty());
    let row = s.app().issue_rows()[0].0;
    s.click(row.center());
    assert_eq!(s.app().selected_crossing(), Some(0));
}

#[test]
fn an_invalid_design_with_a_bridge_shows_why_above_the_hints() {
    // The start line right beside the crossing.
    let tight = TrackSpec {
        start: Some([30.0, 30.0]),
        ..shipped_spec("ocho_puente")
    };
    for choose in [false, true] {
        let mut s = Session::design(&tight);
        if choose {
            let x = cross(&s);
            s.click(x);
        }
        s.frame();
        let problems = s.app().analysis().problems.clone();
        assert!(
            problems.iter().any(|p| p.crossing == Some(0)),
            "{problems:?}"
        );
        let rows = s.app().issue_rows().to_vec();
        let hints_top = 180 - 3 * 8 - 3;
        assert!(!rows.is_empty() && rows.iter().all(|(r, _)| r.bottom() <= hints_top));
        assert!(rows[0].0.h >= 3 * LINE, "enough to read what it is about");
        let (row, index) = rows[0];
        s.click(row.center());
        assert_eq!(
            s.message(),
            problems[index].message,
            "the click shows it whole"
        );
    }
}

#[test]
fn the_shipped_eights_save_back_byte_for_byte() {
    for name in ["ocho", "ocho_puente"] {
        let mut s = Session::shipped(name);
        assert!(s.valid(), "{name}");
        let copy = s.track_file("copia.json");
        assert!(s.app_mut().save(Some(copy.clone())));
        assert_eq!(std::fs::read_to_string(copy).unwrap(), shipped(name));
    }
}

#[test]
fn an_invalid_file_opens_so_that_it_can_be_fixed() {
    let mut broken = shipped_spec("ejemplo");
    broken.corners[0] = [330.0, 250.0, broken.corners[0][2]];
    let mut s = Session::design(&broken);
    assert!(!s.valid());
    s.click(PanelButton::Wider.rect().center());
    let (from, to) = (s.corner(0), s.px(0.0, 0.0));
    s.drag(from, to);
    assert!(s.valid());
    assert!(s.app_mut().save(None));
}

#[test]
fn designs_made_with_the_editors_operations_are_judged_like_the_loader() {
    let mut rng = Rng::new(77);
    let plain = TrackSpec {
        crossings: Vec::new(),
        start: None,
        bridge: None,
        ..shipped_spec("ocho_puente")
    };
    let mut model = EditorModel::new(plain, true);
    let (mut valid, mut bridges) = (0, 0);
    for _ in 0..70 {
        let corner = rng.integers(model.spec().corners.len() as u32) as usize;
        let [x, y, _] = model.spec().corners[corner];
        match rng.integers(7) {
            0 => {
                model.declare_crossing(None);
            }
            1 if !model.spec().crossings.is_empty() => {
                model.toggle_bridge(0);
            }
            2 => {
                model.flip_over(0);
            }
            3 if !model.spec().crossings.is_empty() && rng.integers(3) == 0 => {
                model.remove_crossing(0);
            }
            4 => {
                let (dx, dy) = (rng.uniform(-30.0, 30.0), rng.uniform(-30.0, 30.0));
                model.move_corner(corner, x + dx, y + dy);
            }
            5 => {
                model.move_start(rng.uniform(-200.0, 200.0), rng.uniform(-200.0, 200.0));
            }
            _ => {
                model.set_radius(corner, [20.0, 45.0, 70.0][rng.integers(3) as usize], 0.0);
            }
        }
        let spec = model.spec();
        let analysis = analyze(spec, true);
        assert_eq!(analysis.is_valid(), build_track(spec).is_ok());
        assert_eq!(
            spec.crossings.is_empty(),
            spec.to_json().contains("\"format\": 1")
        );
        if let Some(bridge) = spec.bridge {
            assert!(bridge.crossing < spec.crossings.len());
        }
        // A draft is read back as it was, too.
        assert_eq!(&TrackSpec::from_json(&spec.to_json()).unwrap(), spec);
        if analysis.is_valid() {
            valid += 1;
            bridges += u32::from(spec.bridge.is_some());
        }
    }
    assert!(
        valid > 5 && bridges > 0,
        "{valid} valid, {bridges} with a bridge"
    );
}
