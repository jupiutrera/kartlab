//! Saving, "save as" and renaming.

use kart_core::trackfile::{TrackSpec, load_track_file};
use kartlab::app::{Event, Key};
use kartlab::editor::EditorOptions;

use crate::harness::{Folder, Session, shipped, shipped_spec};

fn erase(s: &mut Session) {
    for _ in 0..200 {
        s.key(Key::Backspace);
    }
}

fn save_as(s: &mut Session, text: &str) {
    s.key_with(&[Key::Ctrl, Key::Shift], Key::Char('s'));
    erase(s);
    s.typed(text);
    s.key(Key::Enter);
}

#[test]
fn a_saved_circuit_is_the_design_and_the_game_loads_it() {
    let mut s = Session::shipped("ejemplo");
    let corner = s.corner(6);
    s.drag(corner, (corner.0 + 10, corner.1 + 12));
    let target = s.track_file("editado.json");
    assert!(s.app_mut().save(Some(target.clone())));
    assert!(!s.app().model().dirty());
    assert_eq!(s.path(), target);
    let raw = std::fs::read(&target).unwrap();
    assert!(!raw.contains(&b'\r') && raw.ends_with(b"\n") && raw[0] == b'{');
    assert_eq!(String::from_utf8(raw).unwrap(), s.spec().to_json());
    assert_eq!(TrackSpec::load(&target).unwrap(), s.spec());
    assert_eq!(load_track_file(&target).unwrap().name, s.spec().name);
    let files = std::fs::read_dir(target.parent().unwrap()).unwrap();
    assert_eq!(
        files.count(),
        2,
        "the copy and the new file, nothing temporary"
    );
    assert!(s.app_mut().save(None), "it is ours now");
    assert!(s.message().starts_with("Guardado tracks/editado.json ("));
}

#[test]
fn ctrl_s_saves_to_the_opened_file_and_a_new_circuit_to_tracks() {
    let mut s = Session::shipped("ejemplo");
    s.key(Key::PageUp);
    s.ctrl('s');
    assert_eq!(TrackSpec::load(&s.path()).unwrap().width, s.spec().width);
    assert!(!s.app().model().dirty());

    let mut new = Session::blank();
    new.ctrl('s');
    let target = new.track_file("nuevo-circuito.json");
    assert_eq!(load_track_file(&target).unwrap().name, "Nuevo circuito");
    assert_eq!(new.path(), target);
}

#[test]
fn an_invalid_circuit_is_not_saved_and_the_file_stays() {
    let mut s = Session::shipped("ejemplo");
    let (start, target) = (s.corner(0), s.px(330.0, 250.0));
    s.drag(start, target); // no frame: saving must not trust an old verdict
    let other = s.track_file("otro.json");
    assert!(!s.app_mut().save(Some(other.clone())));
    assert_eq!(s.message(), "No se guarda: hay 1 problema");
    s.ctrl('s');
    assert_eq!(
        std::fs::read_to_string(s.path()).unwrap(),
        shipped("ejemplo")
    );
    assert!(!other.exists() && s.app().model().dirty());
}

#[test]
fn another_file_is_never_overwritten() {
    let s = Session::blank();
    let target = s.track_file("nuevo-circuito.json");
    std::fs::write(&target, "{}").unwrap();
    assert!(!s.app_mut().save(None));
    assert!(s.message().contains("Ya existe"));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "{}");
}

#[test]
fn a_file_that_cannot_be_written_is_reported() {
    let s = Session::shipped("ejemplo");
    let blocker = s.folder.project().join("ocupado");
    std::fs::write(&blocker, "x").unwrap();
    assert!(!s.app_mut().save(Some(blocker.join("dentro.json"))));
    assert!(s.message().contains("No se pudo escribir"));
}

#[test]
fn save_as_asks_for_a_name_and_esc_cancels() {
    let mut s = Session::shipped("ejemplo");
    s.key_with(&[Key::Ctrl, Key::Shift], Key::Char('s'));
    assert_eq!(s.app().prompt().unwrap().text, "tracks/ejemplo.json");
    s.key(Key::Escape);
    assert!(s.app().prompt().is_none() && !s.stage.is_over());
    save_as(&mut s, "Mi pista añeja");
    let target = s.track_file("mi-pista-aneja.json");
    assert!(s.app().prompt().is_none());
    assert_eq!(TrackSpec::load(&target).unwrap(), s.spec());
    save_as(&mut s, "");
    assert_eq!(s.message(), "Escribe un nombre de fichero");
}

#[test]
fn save_as_never_leaves_the_project() {
    let mut s = Session::shipped("ejemplo");
    let outside = s.folder.outside().join("fuera.json").display().to_string();
    for text in ["../fuera.json", "../../fuera", &outside] {
        save_as(&mut s, text);
        assert_eq!(s.message(), "Solo se guarda dentro del proyecto", "{text}");
    }
    assert_eq!(std::fs::read_dir(s.folder.outside()).unwrap().count(), 1);
    save_as(&mut s, "dentro/ok.json");
    assert!(s.folder.project().join("dentro/ok.json").exists());
}

#[test]
fn the_file_being_edited_can_be_saved_wherever_it_is() {
    let folder = Folder::new();
    let outside = folder.outside().join("copia.json");
    std::fs::write(&outside, shipped("ejemplo")).unwrap();
    let mut s = Session::start(
        folder,
        shipped_spec("ejemplo"),
        Some(outside.clone()),
        EditorOptions::default(),
    );
    assert_eq!(s.message(), "Abierto copia.json", "only the name, outside");
    s.key(Key::PageUp);
    s.key_with(&[Key::Ctrl, Key::Shift], Key::Char('s'));
    assert_eq!(
        s.app().prompt().unwrap().text,
        outside.display().to_string()
    );
    s.key(Key::Enter);
    assert!(s.message().starts_with("Guardado") && !s.app().model().dirty());
}

#[test]
fn f2_renames_the_circuit() {
    let mut s = Session::shipped("ejemplo");
    let before = s.spec();
    s.key(Key::F(2));
    erase(&mut s);
    s.typed("Valle Ñandú");
    s.key(Key::Enter);
    assert_eq!(s.spec().name, "Valle Ñandú");
    s.ctrl('z');
    assert_eq!(s.spec(), before);
    s.key(Key::F(2));
    erase(&mut s);
    s.key(Key::Enter);
    assert_eq!(s.message(), "El nombre no puede estar vacío");
    assert_eq!(s.spec(), before);
}

#[test]
fn the_first_key_replaces_the_suggestion_and_backspace_edits_it() {
    let mut s = Session::shipped("ejemplo");
    let text = |s: &Session| s.app().prompt().unwrap().text.clone();
    let selected = |s: &Session| s.app().prompt().unwrap().selected;
    s.key(Key::F(2));
    assert!(selected(&s));
    s.typed("\t\n"); // nothing that can be written: the selection stays
    assert!(selected(&s));
    assert_eq!(text(&s), "Bahía del Faro");
    s.typed("Valle");
    s.typed("s");
    assert_eq!(text(&s), "Valles");
    s.key(Key::Enter);
    assert_eq!(s.spec().name, "Valles");
    s.key(Key::F(2));
    s.event(Event::KeyRepeat(Key::Backspace));
    assert_eq!(text(&s), "Valle");
    assert!(!selected(&s));
    s.typed("y");
    assert_eq!(text(&s), "Valley");
    s.key(Key::Escape);
    assert_eq!(s.spec().name, "Valles");
}

#[test]
fn the_text_field_stops_at_its_limit() {
    let mut s = Session::shipped("ejemplo");
    s.key(Key::F(2));
    assert!(!s.app().prompt().unwrap().is_full());
    s.typed(&"ñ".repeat(500));
    let app = s.app();
    let prompt = app.prompt().unwrap();
    assert!(prompt.is_full());
    assert_eq!(prompt.text.chars().count(), prompt.max_chars());
}
