//! The window: the canvas magnified by a whole number and copied to the screen by the CPU.
//!
//! `softbuffer` hands a plain buffer of pixels to the window system (GDI on Windows, shared
//! memory on Linux). There is no OpenGL, Vulkan or Direct3D anywhere.

use std::num::NonZeroU32;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use kart_render::surface::Surface;
use kart_render::{CANVAS_H, CANVAS_W};
use softbuffer::{Context as Display, Surface as Screen};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{
    ElementState, KeyEvent, MouseButton as RawButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key as RawKey, NamedKey};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
use winit::window::{Cursor, CursorIcon, Fullscreen, Window, WindowId};

use super::{Activity, Event, Key, MouseButton, Pointer, Stage, WindowState};
use crate::sound::Sound;

/// Room left on the desktop for the borders of the window and the taskbar (px).
const MARGIN: (u32, u32) = (32, 80);
/// A frame that takes this long is not a slow computer: the window was dragged, the program
/// stopped or a circuit loaded.
const STALL: Duration = Duration::from_millis(250);

/// How the program starts.
pub struct Setup {
    pub window: WindowState,
    pub sound: Sound,
    /// Where F12 saves pictures.
    pub captures: PathBuf,
}

/// Open a window with `first` in it and stay until everything closes.
pub fn run(first: Box<dyn Activity>, setup: Setup) -> Result<(), String> {
    let failed = |error: &dyn std::fmt::Display| format!("No se puede abrir la ventana: {error}");
    let events = EventLoop::new().map_err(|error| failed(&error))?;
    let mut stage = Stage::with_sound(first, true, setup.sound);
    let title = std::mem::take(&mut stage.ctx.window.title);
    stage.ctx.window = WindowState {
        title,
        ..setup.window
    };
    stage.captures = Some(setup.captures);
    let mut host = Host {
        stage,
        shown: None,
        next: Instant::now(),
        last: Instant::now(),
        rate: Rate::default(),
        error: None,
    };
    events.run_app(&mut host).map_err(|error| failed(&error))?;
    host.error.map_or(Ok(()), Err)
}

/// Pixels of the window per pixel of the canvas: the biggest whole number that fits.
pub fn scale_for(width: u32, height: u32) -> u32 {
    (width / CANVAS_W as u32)
        .min(height / CANVAS_H as u32)
        .max(1)
}

/// Paint the canvas in the middle of a `width` x `height` window, with black bars around it.
pub fn present(canvas: &Surface, out: &mut [u32], width: u32, height: u32) {
    let scale = scale_for(width, height) as usize;
    let (width, height) = (width as usize, height as usize);
    let (left, top) = bars(width, height, scale);
    let columns = (canvas.width() as usize * scale).min(width - left);
    out[..top * width].fill(0);
    let mut y = top;
    for row in 0..canvas.height() {
        if y >= height {
            return;
        }
        let line = &mut out[y * width..(y + 1) * width];
        line[..left].fill(0);
        line[left + columns..].fill(0);
        for (block, &colour) in line[left..left + columns]
            .chunks_mut(scale)
            .zip(canvas.row(row))
        {
            block.fill(colour);
        }
        for copy in 1..scale.min(height - y) {
            out.copy_within(y * width..(y + 1) * width, (y + copy) * width);
        }
        y += scale;
    }
    out[y.min(height) * width..].fill(0);
}

fn bars(width: usize, height: usize, scale: usize) -> (usize, usize) {
    let left = width.saturating_sub(CANVAS_W as usize * scale) / 2;
    let top = height.saturating_sub(CANVAS_H as usize * scale) / 2;
    (left, top)
}

/// The canvas pixel under a window position (it may lie outside the canvas).
pub fn to_canvas(position: (f64, f64), width: u32, height: u32) -> (i32, i32) {
    let scale = scale_for(width, height);
    let (left, top) = bars(width as usize, height as usize, scale as usize);
    let along = |at: f64, bar: usize| ((at - bar as f64) / f64::from(scale)).floor() as i32;
    (along(position.0, left), along(position.1, top))
}

/// Frames per second over the last half second.
struct Rate {
    since: Instant,
    frames: u32,
}

impl Default for Rate {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            frames: 0,
        }
    }
}

impl Rate {
    fn tick(&mut self, now: Instant) -> Option<f64> {
        self.frames += 1;
        let passed = now.duration_since(self.since).as_secs_f64();
        if passed < 0.5 {
            return None;
        }
        let rate = f64::from(self.frames) / passed;
        *self = Self {
            since: now,
            frames: 0,
        };
        Some(rate)
    }
}

struct Shown {
    window: Rc<Window>,
    screen: Screen<Rc<Window>, Rc<Window>>,
    /// The wishes the window already follows.
    state: WindowState,
}

struct Host {
    stage: Stage,
    shown: Option<Shown>,
    /// When the next frame is due.
    next: Instant,
    last: Instant,
    rate: Rate,
    error: Option<String>,
}

fn size_for(window: &Window, scale: Option<u32>) -> PhysicalSize<u32> {
    let desktop = window
        .current_monitor()
        .or_else(|| window.primary_monitor())
        .map(|monitor| monitor.size());
    let fits = desktop.map_or(2, |size| {
        scale_for(
            size.width.saturating_sub(MARGIN.0),
            size.height.saturating_sub(MARGIN.1),
        )
    });
    let scale = scale.unwrap_or(fits);
    PhysicalSize::new(CANVAS_W as u32 * scale, CANVAS_H as u32 * scale)
}

fn centre(window: &Window) {
    let Some(monitor) = window.current_monitor() else {
        return;
    };
    let (desktop, corner, size) = (monitor.size(), monitor.position(), window.outer_size());
    let along = |room: u32, size: u32| (room.saturating_sub(size) / 2) as i32;
    window.set_outer_position(PhysicalPosition::new(
        corner.x + along(desktop.width, size.width),
        corner.y + along(desktop.height, size.height) / 2,
    ));
}

impl Shown {
    fn new(events: &ActiveEventLoop, wishes: &WindowState) -> Result<Self, String> {
        let attributes = Window::default_attributes()
            .with_title(&wishes.title)
            .with_visible(false)
            .with_min_inner_size(PhysicalSize::new(CANVAS_W as u32, CANVAS_H as u32));
        let window = Rc::new(
            events
                .create_window(attributes)
                .map_err(|error| error.to_string())?,
        );
        let _ = window.request_inner_size(size_for(&window, wishes.scale));
        centre(&window);
        let display = Display::new(window.clone()).map_err(|error| error.to_string())?;
        let screen = Screen::new(&display, window.clone()).map_err(|error| error.to_string())?;
        let mut shown = Self {
            window,
            screen,
            state: WindowState {
                fullscreen: false,
                ..wishes.clone()
            },
        };
        shown.follow(wishes);
        Ok(shown)
    }

    fn follow(&mut self, wishes: &WindowState) {
        if self.state == *wishes {
            return;
        }
        if self.state.title != wishes.title {
            self.window.set_title(&wishes.title);
        }
        if self.state.fullscreen != wishes.fullscreen {
            self.window
                .set_fullscreen(wishes.fullscreen.then_some(Fullscreen::Borderless(None)));
        }
        if self.state.scale != wishes.scale && !wishes.fullscreen {
            let _ = self
                .window
                .request_inner_size(size_for(&self.window, wishes.scale));
            centre(&self.window);
        }
        if self.state.pointer != wishes.pointer {
            self.window
                .set_cursor_visible(wishes.pointer != Pointer::Hidden);
            self.window.set_cursor(Cursor::Icon(match wishes.pointer {
                Pointer::Arrow | Pointer::Hidden => CursorIcon::Default,
                Pointer::Hand => CursorIcon::Pointer,
                Pointer::Cross => CursorIcon::Crosshair,
                Pointer::Move => CursorIcon::Move,
            }));
        }
        // A scale chosen in full screen waits for the window to come back.
        let scale = if wishes.fullscreen {
            self.state.scale
        } else {
            wishes.scale
        };
        self.state = WindowState {
            scale,
            ..wishes.clone()
        };
    }

    fn paint(&mut self, canvas: &Surface) -> Result<(), softbuffer::SoftBufferError> {
        let size = self.window.inner_size();
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return Ok(()); // minimised
        };
        self.screen.resize(width, height)?;
        let mut buffer = self.screen.buffer_mut()?;
        present(canvas, &mut buffer, size.width, size.height);
        self.window.pre_present_notify();
        buffer.present()
    }
}

impl Host {
    fn fail(&mut self, events: &ActiveEventLoop, error: String) {
        self.error = Some(error);
        events.exit();
    }

    fn frame(&mut self, events: &ActiveEventLoop) {
        let now = Instant::now();
        let passed = now.duration_since(self.last);
        if passed > STALL {
            self.rate = Rate::default();
            self.stage.ctx.fps = None;
        }
        self.stage.frame(passed.as_secs_f64());
        self.last = now;
        if let Some(rate) = self.rate.tick(now) {
            self.stage.ctx.fps = Some(rate);
        }
        if self.stage.is_over() {
            events.exit();
            return;
        }
        if let Some(shown) = &mut self.shown {
            shown.follow(&self.stage.ctx.window);
            if let Err(error) = shown.paint(&self.stage.canvas) {
                self.fail(
                    events,
                    format!("No se puede dibujar en la ventana: {error}"),
                );
            }
        }
    }
}

impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.shown.is_some() {
            return;
        }
        match Shown::new(events, &self.stage.ctx.window) {
            Ok(shown) => {
                self.shown = Some(shown);
                self.last = Instant::now();
                self.next = self.last;
                // The first picture is there before the window is.
                self.frame(events);
                if let Some(shown) = &self.shown {
                    shown.window.set_visible(true);
                    shown.window.focus_window();
                }
            }
            Err(error) => self.fail(events, format!("No se puede abrir la ventana: {error}")),
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        let now = Instant::now();
        if now >= self.next {
            let period = Duration::from_secs_f64(1.0 / self.stage.target_fps());
            // After a stall the rhythm starts again instead of hurrying to catch up.
            self.next = if now > self.next + 3 * period {
                now + period
            } else {
                self.next + period
            };
            self.frame(events);
        }
        events.set_control_flow(ControlFlow::WaitUntil(self.next));
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let size = self
            .shown
            .as_ref()
            .map_or(PhysicalSize::new(1, 1), |shown| shown.window.inner_size());
        let here = self.stage.ctx.input.mouse.unwrap_or((-1, -1));
        let translated = match event {
            WindowEvent::CloseRequested => {
                self.stage.request_quit();
                if self.stage.is_over() {
                    events.exit();
                } else if let Some(shown) = &self.shown {
                    // Something is being asked: it has to be seen.
                    shown.window.set_minimized(false);
                    shown.window.focus_window();
                }
                return;
            }
            WindowEvent::ScaleFactorChanged {
                mut inner_size_writer,
                ..
            } => {
                // On a monitor with another scale the canvas keeps its size in pixels.
                let _ = inner_size_writer.request_inner_size(size);
                return;
            }
            WindowEvent::RedrawRequested => {
                if let Some(shown) = &mut self.shown {
                    // The system asks (the window was covered): the last picture is still good.
                    let _ = shown.paint(&self.stage.canvas);
                }
                return;
            }
            WindowEvent::Focused(focused) => return self.stage.focus(focused),
            WindowEvent::CursorMoved { position, .. } => {
                Event::MouseMove(to_canvas((position.x, position.y), size.width, size.height))
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let button = match button {
                    RawButton::Left => MouseButton::Left,
                    RawButton::Middle => MouseButton::Middle,
                    RawButton::Right => MouseButton::Right,
                    _ => return,
                };
                if state == ElementState::Pressed {
                    Event::MouseDown(here, button)
                } else {
                    Event::MouseUp(here, button)
                }
            }
            WindowEvent::MouseWheel { delta, .. } => Event::Wheel(
                here,
                match delta {
                    MouseScrollDelta::LineDelta(_, notches) => f64::from(notches),
                    MouseScrollDelta::PixelDelta(distance) => distance.y / 100.0,
                },
            ),
            // The keys already down when the window gets the keyboard are not pressed on it.
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                if !is_synthetic || event.state == ElementState::Released {
                    self.key(&event);
                }
                return;
            }
            _ => return,
        };
        self.stage.event(&translated);
    }
}

impl Host {
    fn key(&mut self, event: &KeyEvent) {
        let key = translate(&event.key_without_modifiers());
        if event.state == ElementState::Released {
            self.stage.event(&Event::KeyUp(key));
            return;
        }
        self.stage.event(&if event.repeat {
            Event::KeyRepeat(key)
        } else {
            Event::KeyDown(key)
        });
        let typed: String = event
            .text
            .iter()
            .flat_map(|text| text.chars())
            .filter(|c| !c.is_control())
            .collect();
        if !typed.is_empty() && !self.stage.ctx.input.ctrl() {
            self.stage.event(&Event::Text(typed));
        }
    }
}

fn translate(key: &RawKey) -> Key {
    match key {
        RawKey::Character(text) => {
            let mut letters = text.chars().flat_map(char::to_lowercase);
            letters.next().map_or(Key::Other, |letter| {
                if letter == ' ' {
                    Key::Space
                } else {
                    Key::Char(letter)
                }
            })
        }
        RawKey::Named(named) => match named {
            NamedKey::ArrowLeft => Key::Left,
            NamedKey::ArrowRight => Key::Right,
            NamedKey::ArrowUp => Key::Up,
            NamedKey::ArrowDown => Key::Down,
            NamedKey::Enter => Key::Enter,
            NamedKey::Space => Key::Space,
            NamedKey::Escape => Key::Escape,
            NamedKey::Tab => Key::Tab,
            NamedKey::Backspace => Key::Backspace,
            NamedKey::Delete => Key::Delete,
            NamedKey::Home => Key::Home,
            NamedKey::End => Key::End,
            NamedKey::PageUp => Key::PageUp,
            NamedKey::PageDown => Key::PageDown,
            NamedKey::Shift => Key::Shift,
            NamedKey::Control => Key::Ctrl,
            NamedKey::Alt | NamedKey::AltGraph => Key::Alt,
            NamedKey::F1 => Key::F(1),
            NamedKey::F2 => Key::F(2),
            NamedKey::F3 => Key::F(3),
            NamedKey::F4 => Key::F(4),
            NamedKey::F5 => Key::F(5),
            NamedKey::F6 => Key::F(6),
            NamedKey::F7 => Key::F(7),
            NamedKey::F8 => Key::F(8),
            NamedKey::F9 => Key::F(9),
            NamedKey::F10 => Key::F(10),
            NamedKey::F11 => Key::F(11),
            NamedKey::F12 => Key::F(12),
            _ => Key::Other,
        },
        _ => Key::Other,
    }
}
