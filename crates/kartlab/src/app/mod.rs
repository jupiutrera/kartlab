//! What every screen of the program stands on: activities, their context and the two ways to run
//! them, in a window ([`window`]) or without one ([`Stage`] alone, for tests and captures).
//!
//! An [`Activity`] is one thing the player does (the menu, a race, the editor). It paints the
//! whole 320x180 canvas once per frame. Activities are stacked: the menu opens a race on top of
//! itself, and gets the canvas back when the race closes.

pub mod input;
pub mod window;

use std::path::{Path, PathBuf};

use kart_core::kart::DT;
use kart_render::surface::Surface;
use kart_render::{CANVAS_H, CANVAS_W, ui};

use crate::sound::{Music, Ride, Sound};

pub use input::{Event, Input, Key, MouseButton, Notches};

/// A stall longer than this is not caught up: the game goes on from where it was (s).
const MAX_FRAME: f64 = 0.1;
/// How long the program's own messages stay (s).
const MESSAGE_TIME: f64 = 1.6;
/// Saved pictures are 1920x1080: whole pixels, and big enough to share.
const CAPTURE_SCALE: i32 = 6;

/// One thing on screen, from the moment it opens until it closes itself.
pub trait Activity {
    /// It has just been put on screen.
    fn opened(&mut self, _ctx: &mut Context) {}

    /// What it opened on top of itself has closed.
    fn resumed(&mut self, _ctx: &mut Context) {}

    fn event(&mut self, event: &Event, ctx: &mut Context);

    /// Advance `ctx.dt` seconds and paint the whole canvas.
    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context);

    fn target_fps(&self) -> f64 {
        60.0
    }

    /// The player closes the window. `false` keeps the program open (after asking on screen
    /// about unsaved work).
    fn can_quit(&mut self, _ctx: &mut Context) -> bool {
        true
    }
}

/// The shape of the mouse pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pointer {
    #[default]
    Arrow,
    Hand,
    Cross,
    Move,
    Hidden,
}

/// How the window should be. Activities write their wishes here; the window follows them.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowState {
    pub title: String,
    pub fullscreen: bool,
    /// Window pixels per canvas pixel; `None` is the biggest that fits on the screen.
    pub scale: Option<u32>,
    pub pointer: Pointer,
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            title: "KART LAB".to_owned(),
            fullscreen: false,
            scale: None,
            pointer: Pointer::Arrow,
        }
    }
}

/// What the player wants when a game closes. Whoever opened it sees to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wish {
    /// The same game on a circuit still to be chosen.
    OtherTrack,
    /// The same game on the circuit that comes next.
    NextTrack,
    /// The same game with other options.
    Rules,
}

enum Change {
    Open(Box<dyn Activity>),
    Close,
    Quit,
}

/// What an activity knows about the world outside, and its way to change it.
pub struct Context {
    /// Seconds since the program started. Without a window it counts frames, so that the same
    /// frame always looks the same.
    pub now: f64,
    /// Seconds since the last frame.
    pub dt: f64,
    /// Frames per second, once they are known.
    pub fps: Option<f64>,
    pub input: Input,
    pub window: WindowState,
    /// Whether there is a player. Without one (tests, captures) everything that would be done in
    /// the background is done at once.
    pub interactive: bool,
    pub sound: Sound,
    /// What the program itself says on top of any screen, and until when.
    message: Option<(String, f64)>,
    wish: Option<Wish>,
    changes: Vec<Change>,
}

impl Context {
    fn new(interactive: bool, sound: Sound) -> Self {
        Self {
            now: 0.0,
            dt: 0.0,
            fps: None,
            input: Input::default(),
            window: WindowState::default(),
            interactive,
            sound,
            message: None,
            wish: None,
            changes: Vec::new(),
        }
    }

    /// Put another activity on top of this one, after the current frame.
    pub fn open(&mut self, activity: Box<dyn Activity>) {
        self.changes.push(Change::Open(activity));
    }

    /// Close the current activity, after the current frame.
    pub fn close(&mut self) {
        self.changes.push(Change::Close);
    }

    /// Close the current activity because the player wants something else of the one that opened
    /// it.
    pub fn close_for(&mut self, wish: Wish) {
        self.wish = Some(wish);
        self.close();
    }

    /// What the activity that has just closed asks for: for [`Activity::resumed`].
    pub fn take_wish(&mut self) -> Option<Wish> {
        self.wish.take()
    }

    /// Close everything without asking.
    pub fn quit(&mut self) {
        self.changes.push(Change::Quit);
    }

    /// What the program is saying on top of the screen.
    pub fn message(&self) -> Option<&str> {
        self.message.as_ref().map(|(text, _)| text.as_str())
    }

    fn say(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), self.now + MESSAGE_TIME));
    }
}

/// Turns the time of each frame into whole physics steps of 1/60 s.
#[derive(Clone, Debug, Default)]
pub struct Stepper {
    pending: f64,
}

impl Stepper {
    /// Time that has gone by since the last step (s). What moves is drawn this far ahead of it:
    /// the steps and the frames of the screen never go quite at the same rate, and without this
    /// it would be seen as a jolt.
    pub fn left_over(&self) -> f64 {
        if self.pending > 1e-6 {
            self.pending
        } else {
            0.0
        }
    }

    /// How many steps are due after `dt` more seconds.
    pub fn steps(&mut self, dt: f64) -> usize {
        self.pending = (self.pending + dt).min(MAX_FRAME);
        // The tolerance makes a frame of exactly 1/60 s always one step.
        let steps = (self.pending / DT + 1e-6).floor();
        self.pending -= steps * DT;
        steps as usize
    }

    /// Forget the time left over (after a pause or a load).
    pub fn reset(&mut self) {
        self.pending = 0.0;
    }
}

/// The activities, the canvas and the context, without a window.
pub struct Stage {
    stack: Vec<Box<dyn Activity>>,
    pub canvas: Surface,
    pub ctx: Context,
    /// Where F12 saves pictures; `None` turns the key off.
    pub captures: Option<PathBuf>,
    capture_next: bool,
    focused: bool,
}

impl Stage {
    /// `interactive` is false for tests and captures: see [`Context::interactive`].
    pub fn new(first: Box<dyn Activity>, interactive: bool) -> Self {
        Self::with_sound(first, interactive, Sound::silent())
    }

    pub fn with_sound(first: Box<dyn Activity>, interactive: bool, sound: Sound) -> Self {
        let mut stage = Self {
            stack: Vec::new(),
            canvas: Surface::new(CANVAS_W, CANVAS_H),
            ctx: Context::new(interactive, sound),
            captures: None,
            capture_next: false,
            focused: true,
        };
        stage.ctx.open(first);
        stage.apply_changes();
        stage
    }

    /// Whether every activity has closed.
    pub fn is_over(&self) -> bool {
        self.stack.is_empty()
    }

    /// Activities on top of each other.
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    pub fn target_fps(&self) -> f64 {
        self.stack.last().map_or(60.0, |top| top.target_fps())
    }

    pub fn event(&mut self, event: &Event) {
        self.ctx.input.follow(event);
        // The keys of the program itself, the same on every screen.
        match event {
            Event::KeyDown(Key::F(9)) => {
                let sound = &mut self.ctx.sound;
                let on = !sound.is_on();
                sound.set(on, sound.volume(), sound.music_volume());
                return self.ctx.say(if on { "Sonido: Sí" } else { "Sonido: No" });
            }
            Event::KeyDown(Key::F(11)) => {
                self.ctx.window.fullscreen = !self.ctx.window.fullscreen;
                return;
            }
            Event::KeyDown(Key::F(12)) => {
                self.capture_next = self.captures.is_some();
                return;
            }
            _ => {}
        }
        if let Some(top) = self.stack.last_mut() {
            top.event(event, &mut self.ctx);
        }
        self.apply_changes();
    }

    /// One frame, `dt` seconds after the last one.
    pub fn frame(&mut self, dt: f64) {
        self.ctx.dt = dt.clamp(0.0, MAX_FRAME);
        self.ctx.now += dt;
        self.canvas.reset_clip();
        if let Some(top) = self.stack.last_mut() {
            top.frame(&mut self.canvas, &mut self.ctx);
        }
        if !self.focused {
            self.ctx.sound.ride(Ride::default());
            self.ctx.sound.music(Music::Silence);
        }
        self.ctx.sound.end_frame();
        self.program_layer();
        self.apply_changes();
    }

    /// What the program adds to the finished picture of a screen: its message, which is never in
    /// the pictures that F12 saves.
    fn program_layer(&mut self) {
        self.canvas.reset_clip();
        if std::mem::take(&mut self.capture_next)
            && let Some(folder) = &self.captures
        {
            let saved = save_capture(&self.canvas, folder);
            self.ctx.say(match saved {
                Ok(_) => "Captura guardada",
                Err(_) => "No se pudo guardar la captura",
            });
        }
        if let Some((text, until)) = &self.ctx.message {
            if self.ctx.now < *until {
                ui::caption(&mut self.canvas, text, CANVAS_W / 2, 6, ui::TEXT, ui::NIGHT);
            } else {
                self.ctx.message = None;
            }
        }
    }

    /// The window got or lost the keyboard. Without it nothing is held and the engine is quiet.
    pub fn focus(&mut self, focused: bool) {
        self.focused = focused;
        if !focused {
            self.event(&Event::FocusLost);
        }
    }

    /// `count` frames of 1/60 s, or fewer if everything closes.
    pub fn frames(&mut self, count: usize) {
        for _ in 0..count {
            if self.is_over() {
                break;
            }
            self.frame(DT);
        }
    }

    /// Press and release a key, and paint a frame.
    pub fn press(&mut self, key: Key) {
        self.event(&Event::KeyDown(key));
        self.event(&Event::KeyUp(key));
        self.frames(1);
    }

    /// Move the mouse to a canvas pixel and click there, and paint a frame.
    pub fn click(&mut self, pos: (i32, i32)) {
        self.event(&Event::MouseMove(pos));
        self.event(&Event::MouseDown(pos, MouseButton::Left));
        self.event(&Event::MouseUp(pos, MouseButton::Left));
        self.frames(1);
    }

    /// The window's close button: each activity, from the top one down, may refuse.
    pub fn request_quit(&mut self) {
        let before = self.stack.len();
        while let Some(top) = self.stack.last_mut() {
            if !top.can_quit(&mut self.ctx) {
                break;
            }
            self.stack.pop();
        }
        if self.stack.len() < before
            && let Some(top) = self.stack.last_mut()
        {
            top.resumed(&mut self.ctx);
        }
        self.apply_changes();
    }

    fn apply_changes(&mut self) {
        while !self.ctx.changes.is_empty() {
            for change in std::mem::take(&mut self.ctx.changes) {
                self.ctx.window.pointer = Pointer::Arrow;
                match change {
                    Change::Open(mut activity) => {
                        activity.opened(&mut self.ctx);
                        self.stack.push(activity);
                    }
                    Change::Close => {
                        self.stack.pop();
                        if let Some(top) = self.stack.last_mut() {
                            top.resumed(&mut self.ctx);
                        }
                        self.ctx.wish = None;
                    }
                    Change::Quit => self.stack.clear(),
                }
            }
        }
    }
}

/// Save the picture as `<date>_<time>.png`, without writing over another one.
fn save_capture(canvas: &Surface, folder: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(folder)?;
    let name = chrono::Local::now().format("%Y-%m-%d_%H%M%S").to_string();
    let path = (1..)
        .map(|number| match number {
            1 => folder.join(format!("{name}.png")),
            _ => folder.join(format!("{name}-{number}.png")),
        })
        .find(|path| !path.exists())
        .expect("there is always a free number");
    canvas.magnified(CAPTURE_SCALE).save_png(&path)?;
    Ok(path)
}
