//! What the program does the same way on every screen: the sound key, the pictures of F12, and
//! an engine that is quiet when nobody drives.

use std::path::PathBuf;

use kart_render::CANVAS_H;
use kart_render::surface::Surface;
use kartlab::app::{Activity, Context, Event, Key, Stage};
use kartlab::sound::{Cue, Ride};

const SKY: u32 = 0x4d_9b_e6;

/// A blue screen where a kart drives all the time.
struct Driving;

impl Activity for Driving {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        match event {
            Event::KeyDown(Key::Escape) => ctx.close(),
            Event::KeyDown(Key::F(9 | 11 | 12)) => panic!("the program keeps this key"),
            Event::KeyDown(_) => ctx.sound.play(Cue::Accept),
            _ => {}
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        canvas.fill(SKY);
        if !ctx.input.is_down(Key::Char('p')) {
            ctx.sound.ride(going());
        }
    }
}

fn going() -> Ride {
    Ride {
        engine: true,
        speed: 0.5,
        ..Ride::default()
    }
}

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn stage() -> Stage {
    let mut stage = Stage::new(Box::new(Driving), false);
    stage.frames(1);
    stage
}

fn is_plain(canvas: &Surface) -> bool {
    (0..CANVAS_H).all(|y| canvas.row(y).iter().all(|&pixel| pixel == SKY))
}

#[test]
fn f9_turns_the_sound_off_and_on_and_says_so_for_a_moment() {
    let mut stage = stage();
    assert!(stage.ctx.sound.is_on() && is_plain(&stage.canvas));
    stage.press(Key::F(9));
    assert!(!stage.ctx.sound.is_on());
    assert_eq!(stage.ctx.message(), Some("Sonido: No"));
    assert!(!is_plain(&stage.canvas));
    stage.press(Key::F(9));
    assert!(stage.ctx.sound.is_on());
    assert_eq!(stage.ctx.message(), Some("Sonido: Sí"));
    stage.frames(120);
    assert_eq!(stage.ctx.message(), None);
    assert!(is_plain(&stage.canvas));
}

#[test]
fn f12_saves_the_screen_without_messages_or_writing_over() {
    let name = format!("kartlab-capturas-{}", std::process::id());
    let folder = Folder(std::env::temp_dir().join(name));
    let mut stage = stage();
    stage.press(Key::F(12));
    assert_eq!(stage.ctx.message(), None, "no folder, no pictures");

    stage.captures = Some(folder.0.join("capturas"));
    for _ in 0..3 {
        stage.press(Key::F(12));
        assert_eq!(stage.ctx.message(), Some("Captura guardada"));
    }
    let files: Vec<PathBuf> = std::fs::read_dir(folder.0.join("capturas"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(files.len(), 3);
    for file in files {
        assert_eq!(file.extension().unwrap(), "png");
        let picture = Surface::load_png(&file).unwrap();
        assert_eq!(picture.size(), (1920, 1080));
        assert!(picture.row(40).iter().all(|&pixel| pixel == SKY));
    }

    // A folder that cannot be made is said, not a crash.
    let file = folder.0.join("file");
    std::fs::write(&file, "x").unwrap();
    stage.captures = Some(file.join("inside"));
    stage.press(Key::F(12));
    assert_eq!(stage.ctx.message(), Some("No se pudo guardar la captura"));
}

#[test]
fn the_engine_is_quiet_when_nobody_drives() {
    let mut stage = stage();
    assert_eq!(stage.ctx.sound.current_ride(), going());
    stage.event(&Event::KeyDown(Key::Char('p')));
    stage.frames(1);
    assert_eq!(stage.ctx.sound.current_ride(), Ride::default(), "paused");
    stage.event(&Event::KeyUp(Key::Char('p')));
    stage.frames(1);
    assert_eq!(stage.ctx.sound.current_ride(), going());
    stage.focus(false);
    stage.frames(1);
    assert_eq!(
        stage.ctx.sound.current_ride(),
        Ride::default(),
        "another window"
    );
    stage.focus(true);
    stage.frames(1);
    assert_eq!(stage.ctx.sound.current_ride(), going());
    assert_eq!(stage.ctx.sound.heard, [Cue::Accept]);
}
