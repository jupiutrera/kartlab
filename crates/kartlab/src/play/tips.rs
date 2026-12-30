//! What to press, said while driving to somebody who has not done it yet.
//!
//! Each tip comes up when it is of use (the drift, before a corner that needs one) and never
//! again once the player has done what it says, in this game or in any other.

use kart_core::drift::DriftState;
use kart_core::kart::DT;
use kart_core::race::Racer;
use kart_render::palette::Ink;
use kart_render::sparks::{LEVEL_INKS, LEVELS, level_of};
use kart_render::ui;
use serde_json::Value;

use super::keys::{Action, Keys};
use super::settings::Settings;
use crate::paths::Paths;

/// A kart that stands still this long (s) needs to be told how to go.
const STILL: f64 = 1.5;
/// Below this speed it stands still, and above the other it goes (m/s).
const STOPPED: f64 = 1.0;
const GOING: f64 = 5.0;
/// The corner is as far as the kart goes in this time (s): enough to read the tip.
const AHEAD: f64 = 2.0;
/// A tip that is no longer of use stays until it has been up this long (s).
const LEAST: f64 = 3.0;
/// Each one comes up this many times in a game at most.
const MOST: u32 = 4;
/// The level of the sparks from which a release shows that the player knows what they mean.
const WON: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tip {
    Throttle,
    Drift,
    Turbo,
    Launch,
}

impl Tip {
    pub const ALL: [Self; 4] = [Self::Throttle, Self::Drift, Self::Turbo, Self::Launch];

    /// Its name in the settings file.
    fn key(self) -> &'static str {
        match self {
            Self::Throttle => "throttle",
            Self::Drift => "drift",
            Self::Turbo => "turbo",
            Self::Launch => "launch",
        }
    }

    /// What it says, each piece in its colour.
    fn text(self, keys: &Keys) -> Vec<(String, Ink)> {
        let key = |action| (keys.name(action), ui::YELLOW);
        let say = |text: &str| (text.to_owned(), ui::TEXT);
        let fixed = |name: &str| (name.to_owned(), ui::YELLOW);
        match self {
            Self::Throttle => vec![
                say("Acelera con "),
                key(Action::Accelerate),
                say(" o "),
                fixed("↑"),
            ],
            Self::Drift => vec![
                say("Mantén "),
                key(Action::Drift),
                say(" o "),
                fixed("Espacio"),
                say(" y gira"),
            ],
            Self::Turbo => vec![
                say("Suelta en "),
                ("magenta".to_owned(), LEVEL_INKS[LEVELS - 1][0]),
                say(": más turbo"),
            ],
            Self::Launch => vec![say("Acelera "), fixed("justo antes"), say(" del ¡YA!")],
        }
    }
}

/// The tips a player no longer needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Learned([bool; Tip::ALL.len()]);

impl Learned {
    /// Nothing left to say.
    pub const ALL: Self = Self([true; Tip::ALL.len()]);

    pub fn has(self, tip: Tip) -> bool {
        self.0[tip as usize]
    }

    /// From the settings file: the names of the tips. What means nothing is left out.
    pub fn from_value(value: &Value) -> Self {
        let names = value.as_array().map_or(&[][..], Vec::as_slice);
        Self(Tip::ALL.map(|tip| names.iter().any(|name| name == tip.key())))
    }

    pub fn to_value(self) -> Value {
        let known = Tip::ALL.into_iter().filter(|&tip| self.has(tip));
        known.map(|tip| Value::from(tip.key())).collect()
    }
}

/// The tips of one game.
#[derive(Clone, Debug)]
pub struct Tips {
    pub keys: Keys,
    learned: Learned,
    /// Something has been learned since the settings were last saved.
    news: bool,
    /// The one on screen, and for how long (s).
    shown: Option<(Tip, f64)>,
    /// How many times each one has come up.
    times: [u32; Tip::ALL.len()],
    /// How long the kart has stood still (s).
    still: f64,
}

impl Tips {
    pub fn new(learned: Learned, keys: Keys) -> Self {
        Self {
            keys,
            learned,
            news: false,
            shown: None,
            times: [0; Tip::ALL.len()],
            still: 0.0,
        }
    }

    /// The kart is back at the start.
    pub fn restart(&mut self) {
        (self.shown, self.still) = (None, 0.0);
    }

    /// One step of the countdown: the moment to say how to go and, to who knows, when.
    pub fn wait_for_the_start(&mut self) {
        self.still = STILL;
        self.choose(|tip| matches!(tip, Tip::Throttle | Tip::Launch));
    }

    /// One step of the player at the wheel, with the drift `before` it and `after` it.
    pub fn follow(
        &mut self,
        racer: &Racer,
        throttle: f64,
        before: &DriftState,
        after: &DriftState,
    ) {
        if self.learned == Learned::ALL {
            return;
        }
        if throttle > 0.0 && racer.speed() > GOING {
            self.learn(Tip::Throttle);
        }
        if after.charge() > 0.0 {
            self.learn(Tip::Drift);
        }
        if after.push_id != before.push_id {
            // The only turbo without a drift is the one of the start.
            match level_of(before.charge()) {
                0 => self.learn(Tip::Launch),
                WON.. => self.learn(Tip::Turbo),
                _ => {}
            }
        }
        if racer.speed().abs() < STOPPED && throttle <= 0.0 {
            self.still += DT;
        } else {
            self.still = 0.0;
        }
        let still = self.still >= STILL;
        self.choose(|tip| match tip {
            Tip::Throttle => still,
            Tip::Drift => !after.active && corner_ahead(racer, after),
            Tip::Turbo => after.charge() > 0.0,
            Tip::Launch => false,
        });
    }

    fn learn(&mut self, tip: Tip) {
        if !self.learned.has(tip) {
            self.learned.0[tip as usize] = true;
            self.news = true;
        }
    }

    /// Keep the tip on screen or change it, given which ones are of use now.
    fn choose(&mut self, of_use: impl Fn(Tip) -> bool) {
        if let Some((tip, age)) = &mut self.shown {
            *age += DT;
            if self.learned.has(*tip) || *age >= LEAST && !of_use(*tip) {
                self.shown = None;
            }
        }
        if self.shown.is_none() {
            let next = Tip::ALL.into_iter().find(|&tip| {
                !self.learned.has(tip) && self.times[tip as usize] < MOST && of_use(tip)
            });
            if let Some(tip) = next {
                self.times[tip as usize] += 1;
                self.shown = Some((tip, 0.0));
            }
        }
    }

    /// The tip on screen and how long it has been there (s).
    pub fn shown(&self) -> Option<(Tip, f64)> {
        self.shown
    }

    /// What the tip on screen says, each piece in its colour.
    pub fn text(&self) -> Option<Vec<(String, Ink)>> {
        self.shown.map(|(tip, _)| tip.text(&self.keys))
    }

    /// Write down what has just been learned, if anything, so that no other game says it.
    pub fn save(&mut self, home: Option<&Paths>) {
        if std::mem::take(&mut self.news)
            && let Some(home) = home
        {
            let path = home.settings();
            let mut settings = Settings::load(&path);
            settings.tips_done = self.learned;
            settings.save(&path);
        }
    }
}

/// Whether a corner that cannot be taken flat out comes soon, at a speed that allows a drift.
fn corner_ahead(racer: &Racer, drift: &DriftState) -> bool {
    let speed = racer.speed();
    if speed < drift.params.entry_speed || racer.on_grass() {
        return false;
    }
    let (track, params) = (&racer.track, &racer.params);
    let flat_out = params.max_path_curvature(params.cruise_speed());
    let here = racer.position.s;
    let (first, last) = (track.index_at(here), track.index_at(here + speed * AHEAD));
    let n = track.len();
    let count = (last + n - first) % n;
    (0..=count).any(|k| track.curvature[(first + k) % n].abs() > flat_out)
}
