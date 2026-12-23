//! The sound of the game: short effects and an engine, all made by code.
//!
//! The screens say what happens ([`Sound::play`]) and, on every frame, how the kart that the
//! camera follows is going ([`Sound::ride`]). A frame that says nothing has no engine: the menus
//! and a paused race are quiet without doing anything.

mod output;
pub mod synth;

use output::{Order, Speaker};
pub use synth::{Cue, Ride};

use kart_core::drift::DriftState;
use kart_core::race::Racer;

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
        self.order(Order::Volume(volume));
    }

    pub fn play(&mut self, cue: Cue) {
        if self.speaker.is_none() {
            self.heard.push(cue);
        }
        self.order(Order::Play(cue));
    }

    /// The beeps of a countdown of `total` steps, from its step number `frame`: one every
    /// second and another one at the end.
    pub fn countdown(&mut self, frame: u32, total: u32) {
        if frame == total {
            self.play(Cue::Go);
        } else if frame < total && (total - frame).is_multiple_of(60) {
            self.play(Cue::Count);
        }
    }

    /// How the followed kart goes in this frame.
    pub fn ride(&mut self, ride: Ride) {
        self.next_ride = ride;
    }

    /// After every frame: pass on what the screen said, or silence if it said nothing.
    pub fn end_frame(&mut self) {
        let ride = std::mem::take(&mut self.next_ride);
        if ride != self.ride {
            self.ride = ride;
            self.order(Order::Ride(ride));
        }
    }

    /// The ride of the last frame.
    pub fn current_ride(&self) -> Ride {
        self.ride
    }

    fn order(&self, order: Order) {
        if let Some(speaker) = &self.speaker {
            speaker.send(order);
        }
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
