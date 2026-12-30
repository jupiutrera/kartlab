//! `kartlab editor` without a window.

use std::process::Command;

use kart_render::surface::Surface;

use crate::harness::{Folder, repo};

fn editor(arguments: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_kartlab"))
        .arg("editor")
        .args(arguments)
        .current_dir(repo())
        .output()
        .expect("the program runs");
    let errors = String::from_utf8_lossy(&output.stderr).into_owned();
    (output.status.success(), errors)
}

#[test]
fn frames_without_a_window_leave_a_picture() {
    let folder = Folder::new();
    for (name, arguments) in [
        ("abierto.png", &["tracks/ejemplo.json", "--frames", "5"][..]),
        ("nuevo.png", &["--new", "--frames", "2"]),
        ("sin-nada.png", &["--frames", "2"]),
    ] {
        let picture = folder.outside().join(name);
        let mut arguments = arguments.to_vec();
        let path = picture.display().to_string();
        arguments.extend(["--screenshot", &path]);
        let (ok, errors) = editor(&arguments);
        assert!(ok, "{errors}");
        assert_eq!(Surface::load_png(&picture).unwrap().size(), (320, 180));
    }
}

#[test]
fn a_new_circuit_is_never_started_over_an_existing_file() {
    let (ok, errors) = editor(&["tracks/ejemplo.json", "--new", "--frames", "1"]);
    assert!(!ok && errors.contains("ya existe"), "{errors}");
    // Nor over the name of one that is still a draft.
    let folder = Folder::new();
    let drafts = folder.outside().join("borradores");
    std::fs::create_dir(&drafts).unwrap();
    std::fs::write(drafts.join("mio.json"), "{}").unwrap();
    let file = folder.outside().join("mio.json").display().to_string();
    let (ok, errors) = editor(&[&file, "--new", "--frames", "1"]);
    assert!(!ok && errors.contains("ya existe"), "{errors}");
}

#[test]
fn a_file_that_cannot_be_read_is_reported() {
    let folder = Folder::new();
    let bad = folder.outside().join("mal.json");
    std::fs::write(&bad, "{ no es json").unwrap();
    for path in [bad, folder.outside().join("no-existe.json")] {
        let (ok, errors) = editor(&[&path.display().to_string(), "--frames", "1"]);
        assert!(!ok && errors.contains("No se pudo abrir"), "{errors}");
    }
}
