//! The sound of the game: short effects and an engine, all made by code.
//!
//! The screens say what happens ([`Sound::play`]) and, on every frame, how the kart that the
//! camera follows is going ([`Sound::ride`]). A frame that says nothing has no engine: the menus
//! and a paused race are quiet without doing anything.

mod output;
pub mod synth;

use output::Speaker;
pub use synth::{Cue, Ride};

use kart_core::drift::DriftState;
use kart_core::race::Racer;
use kart_render::sparks::{level_of, push_charge};

/// The highest volume the player can choose.
pub const MAX_VOLUME: u8 = 10;

pub struct Sound {
    speaker: Option<Speaker>,
    on: bool,
    volume: u8,
    ride: Ride,
    next_ride: Ride,
    /// Without a speaker, what would have been heard: the tests listen here.
    pub heard: Vec<Cue>,
}

impl Sound {
    /// For tests, captures and videos.
    pub fn silent() -> Self {
        Self {
            speaker: None,
            on: true,
            volume: MAX_VOLUME / 2,
            ride: Ride::default(),
            next_ride: Ride::default(),
            heard: Vec::new(),
        }
    }

    pub fn open(on: bool, volume: u8) -> Self {
        let mut sound = Self {
            speaker: Some(Speaker::open()),
            ..Self::silent()
        };
        sound.set(on, volume);
        sound
    }

    pub fn is_on(&self) -> bool {
        self.on
    }

    pub fn volume(&self) -> u8 {
        self.volume
    }

    pub fn set(&mut self, on: bool, volume: u8) {
        self.on = on;
        self.volume = volume.min(MAX_VOLUME);
        let volume = if on {
            f32::from(self.volume) / f32::from(MAX_VOLUME)
        } else {
            0.0
        };
        if let Some(speaker) = &self.speaker {
            speaker.set_volume(volume);
        }
    }

    pub fn play(&mut self, cue: Cue) {
        match &self.speaker {
            Some(speaker) => speaker.play(cue),
            None => self.heard.push(cue),
        }
    }

    /// How the followed kart goes in this frame.
    pub fn ride(&mut self, ride: Ride) {
        self.next_ride = ride;
    }

    /// After every frame: pass on what the screen said, or silence if it said nothing.
    pub fn end_frame(&mut self) {
        self.ride = std::mem::take(&mut self.next_ride);
        if let Some(speaker) = &self.speaker {
            speaker.set_ride(self.ride);
        }
    }

    /// The ride of the last frame.
    pub fn current_ride(&self) -> Ride {
        self.ride
    }
}

/// The beep of step number `frame` of a countdown of `total` steps: one every second and another
/// one at the end.
pub fn countdown(frame: u32, total: u32) -> Option<Cue> {
    match total.checked_sub(frame)? {
        0 => Some(Cue::Go),
        left => left.is_multiple_of(60).then_some(Cue::Count),
    }
}

/// Contact with a wall or with another kart. It goes on for many steps and it is one blow, not
/// one on every step.
#[derive(Clone, Debug, Default)]
pub struct Contact {
    last: Option<u64>,
}

impl Contact {
    /// Steps without touching anything after which the next touch is another blow.
    const QUIET: u64 = 15;

    /// There is contact in step number `step`: whether it is a new blow.
    pub fn is_blow(&mut self, step: u64) -> bool {
        let last = self.last.replace(step);
        last.is_none_or(|last| step - last > Self::QUIET)
    }
}

/// What a step does to a sweep that has to be heard: a new level of the charge, the push, or
/// that it was lost.
pub fn sweep_cue(before: &DriftState, after: &DriftState) -> Option<Cue> {
    let (was, is) = (level_of(before.charge()), level_of(after.charge()));
    if after.push_id != before.push_id {
        Some(Cue::Boost(push_charge(after) as f32))
    } else if is > was {
        Some(Cue::Charge(is))
    } else {
        // Whoever lets go can press again; after losing it, not until the button is up.
        (was > 0 && !after.active && !after.armed).then_some(Cue::Lost)
    }
}

/// The speed of a kart as a fraction of its top speed.
pub fn speed_of(racer: &Racer) -> f32 {
    (racer.speed().abs() / racer.params.cruise_speed()) as f32
}

/// What the kart that the camera follows sounds like.
pub fn ride_of(racer: &Racer, throttle: f64, sweep: Option<&DriftState>) -> Ride {
    Ride {
        engine: true,
        speed: speed_of(racer),
        throttle: throttle.max(0.0) as f32,
        drift: sweep
            .filter(|sweep| sweep.active)
            .map(|sweep| sweep.charge() as f32),
        grass: racer.on_grass(),
    }
}
