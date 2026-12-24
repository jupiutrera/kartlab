//! The sound of the game: short effects, an engine and two tunes, all made by code.
//!
//! The screens say what happens ([`Sound::play`]) and, on every frame, how the kart that the
//! camera follows is going ([`Sound::ride`]) and what music goes with it ([`Sound::music`]). A
//! frame that says nothing has neither: a paused race is quiet without doing anything.

mod music;
mod output;
pub mod synth;

pub use music::Music;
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
    music_volume: u8,
    ride: Ride,
    next_ride: Ride,
    music: Music,
    next_music: Music,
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
            music_volume: MAX_VOLUME / 2,
            ride: Ride::default(),
            next_ride: Ride::default(),
            music: Music::default(),
            next_music: Music::default(),
            heard: Vec::new(),
        }
    }

    pub fn open(on: bool, volume: u8, music: u8) -> Self {
        let mut sound = Self {
            speaker: Some(Speaker::open()),
            ..Self::silent()
        };
        sound.set(on, volume, music);
        sound
    }

    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Of the effects and the engine.
    pub fn volume(&self) -> u8 {
        self.volume
    }

    pub fn music_volume(&self) -> u8 {
        self.music_volume
    }

    /// `on` is for everything; the effects and the music have a volume each.
    pub fn set(&mut self, on: bool, volume: u8, music: u8) {
        self.on = on;
        self.volume = volume.min(MAX_VOLUME);
        self.music_volume = music.min(MAX_VOLUME);
        let part = |volume: u8| f32::from(u8::from(on) * volume) / f32::from(MAX_VOLUME);
        if let Some(speaker) = &self.speaker {
            speaker.set_volumes(part(self.volume), part(self.music_volume));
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

    /// What should be playing in this frame.
    pub fn music(&mut self, music: Music) {
        self.next_music = music;
    }

    /// After every frame: pass on what the screen said, or silence if it said nothing.
    pub fn end_frame(&mut self) {
        self.ride = std::mem::take(&mut self.next_ride);
        self.music = std::mem::take(&mut self.next_music);
        if let Some(speaker) = &self.speaker {
            speaker.set_scene(self.ride, self.music);
        }
    }

    /// The ride of the last frame.
    pub fn current_ride(&self) -> Ride {
        self.ride
    }

    /// The music of the last frame.
    pub fn current_music(&self) -> Music {
        self.music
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
