//! The keys the player drives with. The arrows and Space always work; these are the others, and
//! the player can change them.

use serde_json::{Map, Value};

use crate::app::Key;

/// What a key does to the kart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Left,
    Right,
    Accelerate,
    Brake,
    Drift,
}

impl Action {
    pub const ALL: [Self; 5] = [
        Self::Left,
        Self::Right,
        Self::Accelerate,
        Self::Brake,
        Self::Drift,
    ];

    /// Its name in the settings file.
    fn key(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Accelerate => "accelerate",
            Self::Brake => "brake",
            Self::Drift => "drift",
        }
    }

    /// Its name for the player.
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Girar a la izquierda",
            Self::Right => "Girar a la derecha",
            Self::Accelerate => "Acelerar",
            Self::Brake => "Frenar",
            Self::Drift => "Derrapar",
        }
    }
}

pub const FIXED: &str = "Esa ya vale siempre";
pub const TAKEN: &str = "Esa ya hace otra cosa en el juego";
pub const UNFIT: &str = "Elige una letra, Mayús o Ctrl";

/// Letters with a use of their own on some screen where the player drives.
const SHORTCUTS: &str = "bcefghijklmnprtv";

/// One key for each [`Action`], never the same for two of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys([Key; Action::ALL.len()]);

impl Default for Keys {
    fn default() -> Self {
        Self([
            Key::Char('a'),
            Key::Char('d'),
            Key::Char('w'),
            Key::Char('s'),
            Key::Shift,
        ])
    }
}

impl Keys {
    pub fn of(&self, action: Action) -> Key {
        self.0[action as usize]
    }

    /// Give `key` to `action`. If another action had it, they swap theirs. The error says, for
    /// the player, why that key cannot be used.
    pub fn assign(&mut self, action: Action, key: Key) -> Result<(), &'static str> {
        match key {
            Key::Shift | Key::Ctrl => {}
            Key::Char(letter) if SHORTCUTS.contains(letter) || letter.is_ascii_digit() => {
                return Err(TAKEN);
            }
            Key::Char(letter) if letter.is_alphabetic() => {}
            Key::Left | Key::Right | Key::Up | Key::Down | Key::Space => return Err(FIXED),
            Key::Enter | Key::Tab | Key::F(_) => return Err(TAKEN),
            _ => return Err(UNFIT),
        }
        let old = self.of(action);
        if let Some(other) = self.0.iter_mut().find(|other| **other == key) {
            *other = old;
        }
        self.0[action as usize] = key;
        Ok(())
    }

    /// From the settings file. What cannot be used keeps its key.
    pub fn from_value(value: &Value) -> Self {
        let mut keys = Self::default();
        for action in Action::ALL {
            if let Some(key) = value.get(action.key()).and_then(Value::as_str) {
                let mut letters = key.chars();
                let key = match (key, letters.next(), letters.next()) {
                    ("shift", ..) => Key::Shift,
                    ("ctrl", ..) => Key::Ctrl,
                    (_, Some(letter), None) if letter.is_lowercase() => Key::Char(letter),
                    _ => continue,
                };
                let _ = keys.assign(action, key);
            }
        }
        keys
    }

    pub fn to_value(self) -> Value {
        let name = |action| match self.of(action) {
            Key::Shift => "shift".to_owned(),
            Key::Ctrl => "ctrl".to_owned(),
            Key::Char(letter) => letter.to_string(),
            other => unreachable!("{other:?} is never assigned"),
        };
        let entries = Action::ALL.map(|action| (action.key().to_owned(), name(action).into()));
        Value::Object(Map::from_iter(entries))
    }

    /// The name on the keyboard of the key of `action`.
    pub fn name(&self, action: Action) -> String {
        match self.of(action) {
            Key::Shift => "Mayús".to_owned(),
            Key::Ctrl => "Ctrl".to_owned(),
            Key::Char(letter) => letter.to_uppercase().collect(),
            other => format!("{other:?}"),
        }
    }

    /// Everything that steers and accelerates, for the help: `Flechas/WASD`.
    pub fn steering(&self) -> String {
        let order = [
            Action::Accelerate,
            Action::Left,
            Action::Brake,
            Action::Right,
        ];
        if order.iter().all(|&a| matches!(self.of(a), Key::Char(_))) {
            format!("Flechas/{}", order.map(|a| self.name(a)).concat())
        } else {
            "Flechas".to_owned()
        }
    }

    /// Everything that drifts, for the help: `Mayús/Espacio`.
    pub fn drifting(&self) -> String {
        format!("{}/Espacio", self.name(Action::Drift))
    }
}
