//! The same sessions as in the first version of the editor leave the same design, the same
//! message and the same pixels.

use kartlab::app::{Event, Key, MouseButton};
use kartlab::editor::EditorOptions;
use serde_json::Value;

use crate::common::{assert_picture, golden_json};
use crate::harness::Session;

fn position(value: &Value) -> (i32, i32) {
    let at = |i: usize| value[i].as_i64().expect("a pixel") as i32;
    (at(0), at(1))
}

fn modifiers(names: &str) -> Vec<Key> {
    names
        .split('+')
        .filter_map(|name| match name {
            "ctrl" => Some(Key::Ctrl),
            "shift" => Some(Key::Shift),
            _ => None,
        })
        .collect()
}

fn key(name: &str) -> Key {
    match name {
        "space" => Key::Space,
        "escape" => Key::Escape,
        "enter" => Key::Enter,
        "backspace" => Key::Backspace,
        "delete" => Key::Delete,
        "left" => Key::Left,
        "right" => Key::Right,
        "up" => Key::Up,
        "down" => Key::Down,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "f2" => Key::F(2),
        letter => Key::Char(letter.chars().next().expect("a key")),
    }
}

fn button(number: &Value) -> MouseButton {
    match number.as_i64() {
        Some(1) => MouseButton::Left,
        Some(2) => MouseButton::Middle,
        _ => MouseButton::Right,
    }
}

fn play(session: &mut Session, op: &[Value]) {
    let text = |i: usize| op[i].as_str().expect("a word");
    match text(0) {
        "key" => session.key_with(&modifiers(text(2)), key(text(1))),
        "space" if op[1] == Value::Bool(true) => session.event(Event::KeyDown(Key::Space)),
        "space" => session.event(Event::KeyUp(Key::Space)),
        "down" => session.down(position(&op[1]), button(&op[2])),
        "up" => session.up(position(&op[1]), button(&op[2])),
        "move" => {
            let held = modifiers(text(2));
            held.iter().for_each(|&k| session.event(Event::KeyDown(k)));
            session.move_to(position(&op[1]));
            held.iter().for_each(|&k| session.event(Event::KeyUp(k)));
        }
        "wheel" => {
            let held = modifiers(text(3));
            held.iter().for_each(|&k| session.event(Event::KeyDown(k)));
            let notches = op[2].as_f64().expect("notches");
            session.event(Event::Wheel(position(&op[1]), notches));
            held.iter().for_each(|&k| session.event(Event::KeyUp(k)));
        }
        "text" => session.typed(text(1)),
        "wait" => session.stage.frame(op[1].as_f64().expect("seconds")),
        other => panic!("unknown event {other}"),
    }
}

/// What a session does otherwise on purpose: its message, and whether it is left unsaved.
/// A design with problems was not saved at all; now it is a draft.
const CHANGED: [(&str, &str, bool); 1] = [(
    "refused_save",
    "Guardado como borrador: tiene 1 problema",
    false,
)];

#[test]
fn sessions_look_and_end_as_recorded() {
    let scenarios: Vec<Value> = golden_json("editor/scenarios.json");
    assert!(scenarios.len() > 35);
    let mut wrong = Vec::new();
    for scenario in &scenarios {
        let name = scenario["name"].as_str().expect("a name");
        let mut session = match (scenario["file"].as_str(), scenario["design"].as_str()) {
            (Some(file), Some(design)) => Session::file(file, design, EditorOptions::default()),
            (Some(file), None) => Session::shipped(file),
            _ => Session::blank(),
        };
        for op in scenario["ops"].as_array().expect("the events") {
            play(&mut session, op.as_array().expect("an event"));
        }
        session.frame();
        let app = session.app();
        let index = |value: &Value| value.as_u64().map(|i| i as usize);
        let left = (
            app.spec().to_json(),
            app.message().map(str::to_owned),
            app.selected(),
            app.selected_crossing(),
            app.model().dirty(),
        );
        let mut recorded = (
            scenario["spec"].as_str().expect("a design").to_owned(),
            scenario["message"].as_str().map(str::to_owned),
            index(&scenario["selected"]),
            index(&scenario["crossing"]),
            scenario["dirty"].as_bool().expect("a flag"),
        );
        if let Some((_, message, dirty)) = CHANGED.iter().find(|(changed, ..)| *changed == name) {
            (recorded.1, recorded.4) = (Some((*message).to_owned()), *dirty);
        }
        if left != recorded {
            wrong.push(format!("{name}: {left:#?}\nrecorded: {recorded:#?}"));
        }
        let picture = format!("editor/{name}.png");
        let shown = std::panic::catch_unwind(|| {
            assert_picture(&session.stage.canvas, &picture, 0);
        });
        if let Err(error) = shown {
            wrong.push(
                error
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| name.to_owned()),
            );
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
