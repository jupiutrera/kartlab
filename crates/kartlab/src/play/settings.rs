//! The settings of the menu, saved in `settings.json`.
//!
//! Every value is checked on load: a missing, corrupt or hand-edited file never breaks the
//! menu, it falls back to the defaults key by key. Keys this program does not know are kept
//! as they are when saving.

use std::fs;
use std::path::Path;

use kart_core::io::write_atomic;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use serde_json::{Map, Value};

use super::keys::Keys;
use super::tips::Learned;
use crate::sound::MAX_VOLUME;

pub const SCALES: std::ops::RangeInclusive<u32> = 1..=6;
pub const CAMERAS: [&str; 4] = ["auto", "chase", "broadcast", "top"];
pub const DEFAULT_TRACK: &str = "harbor";
pub const KART_COUNT: usize = 8;
pub const RACE_LAPS: [u32; 3] = [1, 3, 5];
pub const RACE_RIVALS: [usize; 3] = [1, 2, 3];
/// Longest track or run name accepted (characters).
const MAX_NAME: usize = 300;

/// How fast the game goes. The simulation is the same at any of them: the same laps take the
/// same time on the game's own clock, there are only more steps a second.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tempo {
    Normal,
    #[default]
    Fast,
    Fastest,
}

impl Tempo {
    pub const ALL: [Self; 3] = [Self::Normal, Self::Fast, Self::Fastest];

    /// Its name in the settings file.
    pub fn key(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Fast => "fast",
            Self::Fastest => "fastest",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tempo| tempo.key() == key)
    }

    /// How many times faster than the clock on the wall.
    pub fn factor(self) -> f64 {
        match self {
            Self::Normal => 1.0,
            Self::Fast => 1.25,
            Self::Fastest => 1.5,
        }
    }
}

/// The last game of the player: what "Seguir" opens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Game {
    /// The key of the menu entry.
    pub mode: String,
    /// `harbor`, `file:tracks/x.json`, `random:123`, `eval:7`...
    pub track: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Integer scale over 320x180 (`None`: the biggest that fits the screen).
    pub scale: Option<u32>,
    pub fullscreen: bool,
    pub light: Variant,
    /// `auto`: each mode picks its own camera.
    pub camera: String,
    pub tempo: Tempo,
    /// A blow shakes the camera.
    pub shake: bool,
    /// `harbor`, `file:tracks/x.json`, `random`, `eval:7`...
    pub last_track: String,
    /// Folder name of the run the AI modes use (empty: the latest).
    pub last_run: String,
    /// The player's kart colour (an index of the kart ramps).
    pub kart_ramp: usize,
    pub race_difficulty: String,
    pub race_rivals: usize,
    pub race_laps: u32,
    pub race_collisions: bool,
    pub sound: bool,
    /// Of the effects and the engine, from 0 to [`MAX_VOLUME`].
    pub sound_volume: u8,
    pub music_volume: u8,
    pub keys: Keys,
    pub last_game: Option<Game>,
    /// What there is no need to tell the player any more.
    pub tips_done: Learned,
    /// Keys of the file that mean nothing here.
    pub unknown: Map<String, Value>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            scale: None,
            fullscreen: false,
            light: Variant::Day,
            camera: "auto".into(),
            tempo: Tempo::default(),
            shake: true,
            last_track: DEFAULT_TRACK.into(),
            last_run: String::new(),
            kart_ramp: 0,
            race_difficulty: super::standings::DEFAULT_DIFFICULTY.into(),
            race_rivals: 2,
            race_laps: 3,
            race_collisions: true,
            sound: true,
            sound_volume: MAX_VOLUME / 2,
            music_volume: MAX_VOLUME / 2,
            keys: Keys::default(),
            last_game: None,
            tips_done: Learned::default(),
            unknown: Map::new(),
        }
    }
}

impl Settings {
    /// The saved settings, or the defaults for anything missing or invalid.
    pub fn load(path: &Path) -> Self {
        let mut settings = Self::default();
        let Ok(text) = fs::read_to_string(path) else {
            return settings; // no file, or not UTF-8
        };
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let Ok(Value::Object(data)) = serde_json::from_str(text) else {
            return settings;
        };
        for (key, value) in data {
            if !settings.set(&key, &value) {
                settings.unknown.insert(key, value);
            }
        }
        settings
    }

    /// Take `value` for the setting called `key` if it is valid for it. Returns false only
    /// for a key that is not a setting.
    fn set(&mut self, key: &str, value: &Value) -> bool {
        let integer = value.as_u64();
        let name = value.as_str().filter(|s| s.chars().count() < MAX_NAME);
        let flag = value.as_bool();
        match key {
            "scale" => {
                let scale = integer.and_then(|n| u32::try_from(n).ok());
                if let Some(scale) = scale.filter(|n| SCALES.contains(n)) {
                    self.scale = Some(scale);
                }
            }
            "fullscreen" => self.fullscreen = flag.unwrap_or(self.fullscreen),
            "light" => {
                self.light = value
                    .as_str()
                    .and_then(Variant::from_key)
                    .unwrap_or(self.light);
            }
            "camera" => {
                if let Some(camera) = name.filter(|c| CAMERAS.contains(c)) {
                    self.camera = camera.into();
                }
            }
            "tempo" => {
                self.tempo = value
                    .as_str()
                    .and_then(Tempo::from_key)
                    .unwrap_or(self.tempo);
            }
            "shake" => self.shake = flag.unwrap_or(self.shake),
            "last_track" => {
                if let Some(name) = name {
                    self.last_track = name.into();
                }
            }
            "last_run" => {
                if let Some(name) = name {
                    self.last_run = name.into();
                }
            }
            "kart_ramp" => {
                if let Some(ramp) = integer.filter(|&n| n < KART_COUNT as u64) {
                    self.kart_ramp = ramp as usize;
                }
            }
            "race_difficulty" => {
                if let Some(level) = name.and_then(super::standings::difficulty_of) {
                    self.race_difficulty = level.key.into();
                }
            }
            "race_rivals" => {
                if let Some(&n) = RACE_RIVALS.iter().find(|&&n| integer == Some(n as u64)) {
                    self.race_rivals = n;
                }
            }
            "race_laps" => {
                if let Some(&n) = RACE_LAPS.iter().find(|&&n| integer == Some(u64::from(n))) {
                    self.race_laps = n;
                }
            }
            "race_collisions" => self.race_collisions = flag.unwrap_or(self.race_collisions),
            "sound" => self.sound = flag.unwrap_or(self.sound),
            "sound_volume" | "music_volume" => {
                let volume = integer.and_then(|n| u8::try_from(n).ok());
                if let Some(volume) = volume.filter(|&n| n <= MAX_VOLUME) {
                    if key == "sound_volume" {
                        self.sound_volume = volume;
                    } else {
                        self.music_volume = volume;
                    }
                }
            }
            "keys" => self.keys = Keys::from_value(value),
            "last_game" => {
                let text = |key| {
                    let text = value.get(key)?.as_str()?;
                    (text.chars().count() < MAX_NAME).then(|| text.to_owned())
                };
                self.last_game = text("mode")
                    .zip(text("track"))
                    .map(|(mode, track)| Game { mode, track });
            }
            "tips_done" => self.tips_done = Learned::from_value(value),
            _ => return false,
        }
        true
    }

    pub fn to_json(&self) -> String {
        let last_game = self.last_game.as_ref();
        let known: [(&str, Value); 19] = [
            ("scale", self.scale.map_or("auto".into(), Value::from)),
            ("fullscreen", self.fullscreen.into()),
            ("light", self.light.key().into()),
            ("camera", self.camera.as_str().into()),
            ("last_track", self.last_track.as_str().into()),
            ("last_run", self.last_run.as_str().into()),
            ("kart_ramp", self.kart_ramp.into()),
            ("race_difficulty", self.race_difficulty.as_str().into()),
            ("race_rivals", self.race_rivals.into()),
            ("race_laps", self.race_laps.into()),
            ("race_collisions", self.race_collisions.into()),
            ("sound", self.sound.into()),
            ("sound_volume", self.sound_volume.into()),
            ("tempo", self.tempo.key().into()),
            ("shake", self.shake.into()),
            ("keys", self.keys.to_value()),
            (
                "last_game",
                last_game.map_or(
                    Value::Null,
                    |game| serde_json::json!({"mode": game.mode, "track": game.track}),
                ),
            ),
            ("tips_done", self.tips_done.to_value()),
            ("music_volume", self.music_volume.into()),
        ];
        let unknown = self.unknown.iter().map(|(k, v)| (k.as_str(), v.clone()));
        let lines: Vec<String> = known
            .into_iter()
            .chain(unknown)
            .map(|(key, value)| {
                let value = serde_json::to_string_pretty(&value).expect("JSON values print");
                format!("  {}: {}", Value::from(key), value.replace('\n', "\n  "))
            })
            .collect();
        format!("{{\n{}\n}}\n", lines.join(",\n"))
    }

    /// The camera chosen; `None` leaves it to each mode.
    pub fn camera_kind(&self) -> Option<CameraKind> {
        match self.camera.as_str() {
            "chase" => Some(CameraKind::Chase),
            "broadcast" => Some(CameraKind::Broadcast),
            "top" => Some(CameraKind::Top),
            _ => None,
        }
    }

    /// Write atomically; `false` if the disk refuses (the menu keeps working).
    pub fn save(&self, path: &Path) -> bool {
        write_atomic(path, self.to_json().as_bytes()).is_ok()
    }
}
