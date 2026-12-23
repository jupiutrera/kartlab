//! The design and its history, the camera and the file names.

use std::collections::HashSet;
use std::path::Path;

use kart_core::trackcheck::{
    MAX_COORDINATE, MAX_RADIUS, MAX_WIDTH, MIN_RADIUS, MIN_WIDTH, analyze,
};
use kartlab::editor::files::{resolve_save_path, slugify};
use kartlab::editor::model::HISTORY_LIMIT;
use kartlab::editor::{EditorModel, Viewport, new_track};

use crate::harness::shipped_spec;

fn example() -> EditorModel {
    EditorModel::new(shipped_spec("ejemplo"), true)
}

#[test]
fn the_template_for_a_new_circuit_is_valid() {
    assert!(analyze(&new_track(), true).is_valid());
}

#[test]
fn undo_and_redo_restore_every_design_exactly() {
    let mut model = example();
    let mut states = vec![model.spec().clone()];
    model.move_corner(2, 410.0, 95.0);
    states.push(model.spec().clone());
    model.insert_corner(0, 150.0, -5.0);
    model.end_drag();
    states.push(model.spec().clone());
    model.set_width(15.0, 0.0);
    states.push(model.spec().clone());
    model.delete_corner(4);
    states.push(model.spec().clone());
    let different: HashSet<String> = states.iter().map(|s| s.to_json()).collect();
    assert_eq!(different.len(), states.len());

    for expected in states.iter().rev().skip(1) {
        assert!(model.undo());
        assert_eq!(model.spec(), expected);
    }
    assert!(!model.undo() && !model.dirty());
    for expected in &states[1..] {
        assert!(model.redo());
        assert_eq!(model.spec(), expected);
    }
    assert!(!model.redo());
}

#[test]
fn a_new_edit_forgets_what_could_be_redone() {
    let mut model = example();
    model.set_width(14.0, 0.0);
    model.undo();
    assert!(model.can_redo());
    model.move_corner(0, 1.0, 1.0);
    assert!(!model.can_redo());
}

#[test]
fn the_history_is_bounded() {
    let mut model = example();
    for i in 0..HISTORY_LIMIT + 50 {
        model.set_name(&format!("Circuito {i}"));
    }
    assert_eq!(model.undo_depth(), HISTORY_LIMIT);
    for _ in 0..HISTORY_LIMIT {
        assert!(model.undo());
    }
    assert!(!model.undo());
    assert_eq!(model.spec().name, "Circuito 49");
}

#[test]
fn repeated_nudges_of_one_thing_are_one_undo_step() {
    let mut model = example();
    let start = model.spec().clone();
    let radius = start.corners[1][2];
    for k in 0..5 {
        let k = f64::from(k);
        model.set_radius(1, radius + 2.0 * (k + 1.0), 10.0 + 0.1 * k);
    }
    assert_eq!(model.spec().corners[1][2], radius + 10.0);
    assert_eq!(model.undo_depth(), 1);
    model.set_radius(2, 20.0, 10.5); // another corner
    assert_eq!(model.undo_depth(), 2);
    model.set_radius(2, 22.0, 12.0); // too late to be the same gesture
    assert_eq!(model.undo_depth(), 3);
    while model.undo() {}
    assert_eq!(model.spec(), &start);
}

#[test]
fn a_drag_is_one_undo_step_and_cannot_be_undone_half_way() {
    let mut model = example();
    let start = model.spec().clone();
    model.begin_drag();
    for k in 0..20 {
        model.move_corner(3, 330.0 + f64::from(k), 190.0);
    }
    assert!(!model.undo());
    assert!(model.end_drag());
    assert_eq!(model.undo_depth(), 1);
    model.undo();
    assert_eq!(model.spec(), &start);
}

#[test]
fn radius_width_position_and_seed_stay_within_what_a_file_accepts() {
    let mut model = example();
    model.set_radius(0, 1.0, 0.0);
    assert_eq!(model.spec().corners[0][2], MIN_RADIUS);
    model.set_radius(0, 10_000.0, 0.0);
    assert_eq!(model.spec().corners[0][2], MAX_RADIUS);
    model.set_width(100.0, 0.0);
    assert_eq!(model.spec().width, MAX_WIDTH);
    model.set_width(0.0, 0.0);
    assert_eq!(model.spec().width, MIN_WIDTH);
    model.move_corner(0, 1.234_567_89, -9.876_543_21);
    assert_eq!(model.spec().corners[0][..2], [1.2, -9.9]);
    model.move_corner(0, 1e9, -1e9);
    assert_eq!(
        model.spec().corners[0][..2],
        [MAX_COORDINATE, -MAX_COORDINATE]
    );
    model.set_seed(-1, 0.0);
    assert_eq!(model.spec().decoration_seed, (1 << 31) - 1);
}

#[test]
fn zooming_keeps_the_point_under_the_pointer() {
    let mut view = Viewport {
        cx: 10.0,
        cy: 20.0,
        zoom: 2.0,
        size: (800, 600),
    };
    let before = view.to_world((123.0, 456.0));
    view.zoom_at((123.0, 456.0), 1.7);
    let after = view.to_world((123.0, 456.0));
    assert!((after[0] - before[0]).abs() < 1e-9 && (after[1] - before[1]).abs() < 1e-9);
    assert!((view.zoom - 3.4).abs() < 1e-9);
    let (x, y) = view.to_screen(view.to_world((300.0, 200.0)));
    assert!((x - 300.0).abs() < 1e-9 && (y - 200.0).abs() < 1e-9);
}

#[test]
fn file_names_come_from_circuit_names() {
    assert_eq!(slugify("Bahía del Faro"), "bahia-del-faro");
    assert_eq!(slugify("Valle Ñandú 2"), "valle-nandu-2");
    assert_eq!(slugify("  ¡¡¡ "), "circuito");
}

#[test]
fn save_as_takes_a_name_or_a_path_inside_the_project() {
    let root = std::env::temp_dir().join("kartlab-names");
    let at = |text: &str| resolve_save_path(text, &root);
    assert_eq!(
        at("Mi pista"),
        Ok(root.join("tracks").join("mi-pista.json"))
    );
    assert_eq!(at("otro/sitio.json"), Ok(root.join("otro/sitio.json")));
    assert_eq!(at("otro/sitio"), Ok(root.join("otro/sitio.json")));
    let absolute = root.join("a").join("b.json");
    assert_eq!(at(&absolute.display().to_string()), Ok(absolute));

    let outside = root.parent().unwrap_or(Path::new("/")).join("fuera.json");
    let outside = outside.display().to_string();
    for text in ["../fuera.json", "a/../../fuera", &outside] {
        assert_eq!(
            at(text),
            Err("Solo se guarda dentro del proyecto"),
            "{text}"
        );
    }
    for text in ["tracks/", "tracks\\", ".json", "tracks/.json", "x/"] {
        assert_eq!(at(text), Err("Falta el nombre del fichero"), "{text}");
    }
}
