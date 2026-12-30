//! Keyboard and mouse, in the units of the canvas.

use std::collections::HashSet;

/// A key by what is printed on it, whatever modifiers are held: Shift + W is still `Char('w')`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Left,
    Right,
    Up,
    Down,
    Enter,
    Space,
    Escape,
    Tab,
    Backspace,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    Shift,
    Ctrl,
    Alt,
    F(u8),
    /// A letter (lower case), a digit or a sign.
    Char(char),
    /// Any other key.
    Other,
}

impl Key {
    pub fn is_modifier(self) -> bool {
        matches!(self, Self::Shift | Self::Ctrl | Self::Alt)
    }

    /// Enter or Space: what accepts a choice in the menus.
    pub fn is_accept(self) -> bool {
        matches!(self, Self::Enter | Self::Space)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Middle,
    Right,
}

/// Positions are canvas pixels. They can be outside the canvas, over the black bars.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    KeyDown(Key),
    /// The key is held and the system repeats it: for text fields and for lists.
    KeyRepeat(Key),
    KeyUp(Key),
    /// Characters typed, for text fields.
    Text(String),
    MouseMove((i32, i32)),
    MouseDown((i32, i32), MouseButton),
    MouseUp((i32, i32), MouseButton),
    /// Notches of the wheel, positive away from the player.
    Wheel((i32, i32), f64),
    /// The window lost the keyboard: nothing is held any more.
    FocusLost,
}

/// Adds up what a wheel sends into whole notches: a touchpad sends each one in small parts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Notches(f64);

impl Notches {
    /// The whole notches that `more` completes. What is left waits for the next part, unless
    /// that one goes the other way.
    pub fn add(&mut self, more: f64) -> i32 {
        if self.0 * more < 0.0 {
            self.0 = 0.0;
        }
        self.0 += more;
        // Ten tenths are a notch, whatever their last decimals say.
        let whole = (self.0 + 1e-6_f64.copysign(self.0)).trunc();
        self.0 -= whole;
        whole as i32
    }
}

/// What is held right now.
#[derive(Clone, Debug, Default)]
pub struct Input {
    keys: HashSet<Key>,
    buttons: HashSet<MouseButton>,
    /// Last known position of the mouse on the canvas; `None` until it moves.
    pub mouse: Option<(i32, i32)>,
}

impl Input {
    pub fn is_down(&self, key: Key) -> bool {
        self.keys.contains(&key)
    }

    /// Whether any of these keys is held.
    pub fn any_down(&self, keys: &[Key]) -> bool {
        keys.iter().any(|&key| self.is_down(key))
    }

    pub fn is_pressed(&self, button: MouseButton) -> bool {
        self.buttons.contains(&button)
    }

    pub fn shift(&self) -> bool {
        self.is_down(Key::Shift)
    }

    pub fn ctrl(&self) -> bool {
        self.is_down(Key::Ctrl)
    }

    pub(super) fn follow(&mut self, event: &Event) {
        match *event {
            Event::KeyDown(key) => {
                self.keys.insert(key);
            }
            Event::KeyUp(key) => {
                self.keys.remove(&key);
            }
            Event::MouseMove(pos) | Event::Wheel(pos, _) => self.mouse = Some(pos),
            Event::MouseDown(pos, button) => {
                self.mouse = Some(pos);
                self.buttons.insert(button);
            }
            Event::MouseUp(pos, button) => {
                self.mouse = Some(pos);
                self.buttons.remove(&button);
            }
            Event::FocusLost => {
                self.keys.clear();
                self.buttons.clear();
            }
            Event::KeyRepeat(_) | Event::Text(_) => {}
        }
    }
}
