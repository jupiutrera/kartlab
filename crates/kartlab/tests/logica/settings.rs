//! settings.json and the choices by name.

use std::fs;

use kart_render::palette::Variant;
use kartlab::app::Key;
use kartlab::play::choices::{KART_COLOR_NAMES, existing_run, kart_color, parse_kart_color, track};
use kartlab::play::keys::{Action, FIXED, Keys, TAKEN, UNFIT};
use kartlab::play::settings::{Game, Settings, Tempo};
use kartlab::play::standings::{DIFFICULTIES, difficulty_of};
use kartlab::play::tips::{Learned, Tip};

use super::Folder;

#[test]
fn what_is_saved_loads_again() {
    let folder = Folder::new("settings");
    let path = folder.0.join("settings.json");
    assert_eq!(Settings::load(&path), Settings::default(), "no file");
    let mut keys = Keys::default();
    keys.assign(Action::Drift, Key::Ctrl).unwrap();
    keys.assign(Action::Left, Key::Char('q')).unwrap();
    let saved = Settings {
        scale: Some(3),
        fullscreen: true,
        light: Variant::Night,
        camera: "top".into(),
        last_track: "eval:7".into(),
        last_run: "2026-01-01_0000_x".into(),
        kart_ramp: 5,
        race_difficulty: "campeon".into(),
        race_rivals: 3,
        race_laps: 5,
        race_collisions: false,
        sound: false,
        sound_volume: 0,
        music_volume: 9,
        tempo: Tempo::Fastest,
        shake: false,
        keys,
        last_game: Some(Game {
            mode: "duelo".into(),
            track: "random:12".into(),
        }),
        tips_done: Learned::from_value(&serde_json::json!(["drift", "x", 3])),
        unknown: Default::default(),
    };
    assert!(saved.tips_done.has(Tip::Drift) && !saved.tips_done.has(Tip::Turbo));
    assert!(saved.save(&path));
    assert_eq!(Settings::load(&path), saved);
    assert!(Settings::default().save(&path));
    assert!(
        fs::read_to_string(&path)
            .unwrap()
            .contains("\"scale\": \"auto\"")
    );
    assert_eq!(Settings::load(&path).scale, None);
}

#[test]
fn a_file_that_is_not_a_settings_object_gives_the_defaults() {
    let folder = Folder::new("corrupt-settings");
    let deep = "[".repeat(100_000);
    for content in ["", "{", "[1, 2]", "{\"scale\": 99", "null", &deep] {
        let path = folder.write("settings.json", content);
        assert_eq!(Settings::load(&path), Settings::default(), "{content:.20}");
    }
    let path = folder.0.join("settings.json");
    fs::write(&path, b"\xff\xfe").unwrap();
    assert_eq!(Settings::load(&path), Settings::default());
    folder.write("settings.json", "\u{feff}{\"scale\": 2}");
    assert_eq!(
        Settings::load(&path).scale,
        Some(2),
        "a byte order mark is fine"
    );
}

#[test]
fn invalid_values_fall_back_one_by_one() {
    let folder = Folder::new("invalid-settings");
    let path = folder.write(
        "settings.json",
        r#"{"scale": 9, "fullscreen": 1, "light": "night", "camera": 3, "kart_ramp": 8,
            "race_difficulty": "x", "race_rivals": true, "race_laps": 2, "race_collisions": 0,
            "sound": "no", "sound_volume": 11, "music_volume": -1, "tempo": "x",
            "last_track": 7}"#,
    );
    let expected = Settings {
        light: Variant::Night,
        ..Settings::default()
    };
    assert_eq!(Settings::load(&path), expected);
    folder.write(
        "settings.json",
        r#"{"scale": 3.0, "kart_ramp": -1, "race_rivals": 3}"#,
    );
    let loaded = Settings::load(&path);
    assert_eq!(
        (loaded.scale, loaded.kart_ramp, loaded.race_rivals),
        (None, 0, 3)
    );
}

#[test]
fn keys_of_other_versions_are_kept_when_saving() {
    let folder = Folder::new("unknown-settings");
    let path = folder.write(
        "settings.json",
        r#"{"volume": 0.5, "pads": {"a": [1, 2]}, "scale": 2}"#,
    );
    let mut settings = Settings::load(&path);
    settings.scale = Some(4);
    assert!(settings.save(&path));
    let text = fs::read_to_string(&path).unwrap();
    let data: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(data["volume"], 0.5);
    assert_eq!(data["pads"]["a"][1], 2);
    assert_eq!(data["scale"], 4);
}

#[test]
fn a_key_does_one_thing_and_the_ones_of_the_game_are_not_taken() {
    let mut keys = Keys::default();
    assert_eq!(
        (keys.steering(), keys.drifting()),
        ("Flechas/WASD".to_owned(), "Mayús/Espacio".to_owned())
    );
    // A French keyboard.
    keys.assign(Action::Accelerate, Key::Char('z')).unwrap();
    keys.assign(Action::Left, Key::Char('q')).unwrap();
    assert_eq!(keys.steering(), "Flechas/ZQSD");
    // The key of another action: they swap.
    keys.assign(Action::Drift, Key::Char('z')).unwrap();
    assert_eq!(keys.of(Action::Accelerate), Key::Shift);
    assert_eq!(keys.steering(), "Flechas");
    let before = keys;
    for (key, why) in [
        (Key::Left, FIXED),
        (Key::Space, FIXED),
        (Key::Char('p'), TAKEN),
        (Key::Char('1'), TAKEN),
        (Key::F(9), TAKEN),
        (Key::Alt, UNFIT),
        (Key::Other, UNFIT),
    ] {
        assert_eq!(keys.assign(Action::Brake, key), Err(why), "{key:?}");
    }
    assert_eq!(keys, before);
}

#[test]
fn keys_that_cannot_be_used_are_the_usual_ones() {
    let folder = Folder::new("bad-keys");
    let load = |keys: &str| {
        let path = folder.write("settings.json", &format!(r#"{{"keys": {keys}}}"#));
        Settings::load(&path).keys
    };
    for bad in ["7", "[]", r#"{"left": "p", "drift": "alt", "brake": 3}"#] {
        assert_eq!(load(bad), Keys::default(), "{bad}");
    }
    // The same one twice: nobody is left without a key.
    let twice = load(r#"{"left": "x", "right": "x"}"#);
    assert_ne!(twice.of(Action::Left), twice.of(Action::Right));
}

#[test]
fn every_difficulty_is_a_valid_setting() {
    let folder = Folder::new("difficulty-settings");
    for level in DIFFICULTIES {
        let text = format!(r#"{{"race_difficulty": "{}"}}"#, level.key);
        let path = folder.write("settings.json", &text);
        assert_eq!(Settings::load(&path).race_difficulty, level.key);
        assert_eq!(difficulty_of(level.key), Some(level));
    }
}

#[test]
fn kart_colours_go_by_name_or_number() {
    assert_eq!(parse_kart_color("azul"), Ok(1));
    assert_eq!(parse_kart_color(" Rojo "), Ok(7));
    assert_eq!(parse_kart_color("5"), Ok(5));
    for bad in ["verde", "8", "-1", "+1", ""] {
        assert!(
            parse_kart_color(bad)
                .unwrap_err()
                .starts_with("Color de kart"),
            "{bad}"
        );
    }
    let mut colours: Vec<u32> = (0..KART_COLOR_NAMES.len()).map(kart_color).collect();
    colours.sort_unstable();
    colours.dedup();
    assert_eq!(colours.len(), 8);
}

#[test]
fn a_track_or_a_run_that_is_not_there_is_said_in_spanish() {
    assert!(track("nada.json").unwrap_err().contains("no existe"));
    assert!(track("nada").unwrap_err().starts_with("Circuito no válido"));
    assert!(track("eval:99").is_err());
    assert_eq!(track("harbor").unwrap().name, "Puerto");
    let folder = Folder::new("choices");
    assert!(
        existing_run(&folder.0.join("x"))
            .unwrap_err()
            .contains("no existe")
    );
    assert!(existing_run(&folder.0).unwrap_err().contains("config.yaml"));
    folder.write("config.yaml", "name: x\n");
    assert!(existing_run(&folder.0).is_ok());
}
