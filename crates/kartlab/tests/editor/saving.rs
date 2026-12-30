//! Saving, "save as" and renaming.

use kart_core::trackfile::{TrackSpec, load_track_file};
use kartlab::app::{Event, Key};
use kartlab::editor::{EditorApp, EditorOptions, new_track};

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

/// Drag the first corner to where the road cuts itself or a bend does not fit.
fn spoil(s: &mut Session) {
    let (corner, far) = (s.corner(0), s.px(330.0, 250.0));
    s.drag(corner, far);
}

#[test]
fn a_design_with_problems_is_saved_as_a_draft_and_the_circuit_stays() {
    let mut s = Session::shipped("ejemplo");
    spoil(&mut s); // no frame: saving must not trust an old verdict
    s.ctrl('s');
    assert_eq!(s.message(), "Guardado como borrador: tiene 1 problema");
    assert!(s.app().is_draft() && !s.app().model().dirty());
    let draft = s.track_file("borradores/ejemplo.json");
    assert_eq!(TrackSpec::load(&draft).unwrap(), s.spec());
    assert_eq!(s.path(), s.track_file("ejemplo.json"));
    assert_eq!(
        std::fs::read_to_string(s.path()).unwrap(),
        shipped("ejemplo"),
        "the game still has it"
    );
    // Nor is it a circuit under another name, even if its own folder is given.
    for (name, file) in [("Otro", "otro.json"), ("tracks/borradores/z", "z.json")] {
        save_as(&mut s, name);
        assert_eq!(s.path(), s.track_file(file));
        assert!(!s.path().exists() && s.track_file(&format!("borradores/{file}")).exists());
    }
}

#[test]
fn the_editor_goes_on_with_a_draft_until_it_is_a_circuit() {
    let mut s = Session::shipped("ejemplo");
    spoil(&mut s);
    s.ctrl('s');
    let (half_done, draft) = (s.spec(), s.track_file("borradores/ejemplo.json"));

    let mut s = Session::open(s.folder, "tracks/ejemplo.json");
    assert_eq!(s.spec(), half_done);
    assert!(s.message().starts_with("Abierto el borrador."));
    assert!(s.app().is_draft() && !s.app().model().dirty());
    // An undo is the circuit as it was, and saving it is the end of the draft.
    s.ctrl('z');
    assert_eq!(s.spec(), shipped_spec("ejemplo"));
    assert!(s.app().model().dirty());
    s.ctrl('s');
    assert!(s.message().starts_with("Guardado tracks/ejemplo.json ("));
    assert!(!s.app().is_draft() && !draft.exists());

    let s = Session::open(s.folder, "tracks/ejemplo.json");
    assert_eq!(s.message(), "Abierto tracks/ejemplo.json");
    assert_eq!(s.app().model().undo_depth(), 0);
}

#[test]
fn a_new_circuit_can_be_left_half_done() {
    let mut s = Session::blank();
    spoil(&mut s);
    s.ctrl('s');
    let draft = s.track_file("borradores/nuevo-circuito.json");
    assert!(draft.exists() && !s.path().exists());

    // Its name is taken from now on.
    let new = EditorOptions {
        new: true,
        ..EditorOptions::default()
    };
    let mut other = Session::start(s.folder, new_track(), None, new);
    other.ctrl('s');
    let refusal = "Ya existe tracks/borradores/nuevo-circuito.json. Usa otro nombre";
    assert_eq!(other.message(), refusal);

    let mut s = Session::open(other.folder, "tracks/borradores/nuevo-circuito.json");
    assert_eq!(
        s.message(),
        "Abierto tracks/borradores/nuevo-circuito.json",
        "there is no circuit to go back to"
    );
    let (corner, back) = (s.corner(0), s.px(0.0, 0.0));
    s.drag(corner, back);
    s.ctrl('s');
    let circuit = s.track_file("nuevo-circuito.json");
    assert_eq!(s.path(), circuit);
    assert!(load_track_file(&circuit).is_ok() && !draft.exists());
}

#[test]
fn a_draft_that_cannot_be_deleted_is_reported() {
    let mut s = Session::shipped("ejemplo");
    let stuck = s.track_file("borradores/ejemplo.json");
    std::fs::create_dir_all(stuck.join("dentro")).unwrap();
    s.key(Key::PageUp);
    s.ctrl('s');
    assert_eq!(
        s.message(),
        "Guardado, pero no se pudo borrar tracks/borradores/ejemplo.json"
    );
    assert_eq!(TrackSpec::load(&s.path()).unwrap(), s.spec());
    // Nor can that be opened as a design: the program says so.
    assert!(EditorApp::open(&s.path(), EditorOptions::default()).is_err());
}

#[test]
fn another_file_is_never_overwritten() {
    let mut s = Session::blank();
    let target = s.track_file("nuevo-circuito.json");
    std::fs::write(&target, "{}").unwrap();
    assert!(!s.app_mut().save(None));
    assert!(s.message().contains("Ya existe"));
    // Nor does a draft take the name of a circuit that is there.
    spoil(&mut s);
    assert!(!s.app_mut().save(None));
    assert!(s.message().contains("Ya existe") && !s.track_file("borradores").exists());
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
