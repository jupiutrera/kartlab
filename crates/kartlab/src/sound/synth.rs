//! Every sound of the game, made of oscillators and noise: no audio files.
//!
//! [`Synth`] is plain arithmetic: orders in, samples out. The loudspeaker is somewhere else
//! ([`super::output`]), so that a test can listen to all of it.

use std::f32::consts::TAU;

use super::music::{Band, Music};

/// Nothing ever leaves the synthesizer above this.
pub const PEAK: f32 = 0.9;

/// Most notes that sound at once. A new one takes the place of the one closest to its end.
const VOICES: usize = 24;
/// Every note fades out to this fraction of its level.
const FADED: f32 = 1e-4;
const ATTACK: f32 = 0.004;

/// What the kart that the camera follows sounds like at this moment. The default is silence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ride {
    pub engine: bool,
    /// Fraction of the top speed; over 1 with a push.
    pub speed: f32,
    /// 0 to 1.
    pub throttle: f32,
    /// The charge of the sweep, 0 to 1, while there is one.
    pub drift: Option<f32>,
    pub grass: bool,
}

/// Something that happens once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cue {
    /// The menu: the choice moves, is accepted, goes back.
    Move,
    Accept,
    Back,
    /// The countdown: 3, 2, 1 and go.
    Count,
    Go,
    Lap,
    LastLap,
    /// A record or a medal.
    Record,
    Finish,
    /// The charge of a sweep gets to a new level (1 to 3).
    Charge(usize),
    /// The push after a sweep, by its charge (0 to 1).
    Boost(f32),
    /// A sweep that ends without its push.
    Lost,
    /// Another kart, by how hard (0 to 1).
    Bump(f32),
    /// The wall of a bridge or a tunnel, by how hard (0 to 1).
    Wall(f32),
}

#[derive(Clone, Copy, PartialEq)]
enum Wave {
    Sine,
    Triangle,
    Square,
    /// White noise under a low-pass filter: the frequency is that of the filter.
    Noise,
}

/// A note: from one pitch to another in some time, dying away.
#[derive(Clone, Copy)]
struct Note {
    wave: Wave,
    /// Wait before it starts (s).
    after: f32,
    seconds: f32,
    from: f32,
    to: f32,
    level: f32,
}

const fn note(wave: Wave, after: f32, seconds: f32, hz: f32, level: f32) -> Note {
    Note {
        wave,
        after,
        seconds,
        from: hz,
        to: hz,
        level,
    }
}

const fn slide(wave: Wave, seconds: f32, from: f32, to: f32, level: f32) -> Note {
    Note {
        wave,
        after: 0.0,
        seconds,
        from,
        to,
        level,
    }
}

impl Cue {
    /// Good news is high and short, bad news is low and falls.
    fn notes(self, mut play: impl FnMut(Note)) {
        use Wave::{Noise, Sine, Square, Triangle};
        match self {
            Self::Move => play(note(Triangle, 0.0, 0.05, 880.0, 0.14)),
            Self::Accept => {
                play(note(Triangle, 0.0, 0.08, 1174.7, 0.18));
                play(note(Triangle, 0.05, 0.14, 1568.0, 0.18));
            }
            Self::Back => play(slide(Triangle, 0.12, 523.3, 392.0, 0.18)),
            Self::Count => play(note(Square, 0.0, 0.3, 440.0, 0.15)),
            Self::Go => play(note(Square, 0.0, 0.8, 880.0, 0.16)),
            Self::Lap => {
                play(note(Triangle, 0.0, 0.16, 1046.5, 0.22));
                play(note(Triangle, 0.1, 0.3, 1568.0, 0.22));
            }
            Self::LastLap => {
                for hz in [523.3, 1046.5, 1568.0] {
                    play(note(Sine, 0.0, 1.4, hz, 0.13));
                }
            }
            Self::Record => {
                for (step, hz) in [784.0, 987.8, 1174.7, 1568.0].into_iter().enumerate() {
                    play(note(Square, 0.08 * step as f32, 0.24, hz, 0.1));
                }
            }
            Self::Finish => {
                for (step, hz) in [523.3, 659.3, 784.0, 1046.5].into_iter().enumerate() {
                    let seconds = if step == 3 { 1.2 } else { 0.3 };
                    play(note(Square, 0.12 * step as f32, seconds, hz, 0.12));
                }
            }
            Self::Charge(level) => {
                // Higher every time, and twice when there is no more to win.
                let hz = [1046.5, 1318.5, 1760.0][level.clamp(1, 3) - 1];
                play(note(Square, 0.0, 0.09, hz, 0.09));
                play(note(Triangle, 0.0, 0.14, hz, 0.12));
                if level >= 3 {
                    play(note(Square, 0.07, 0.12, hz * 1.5, 0.08));
                    play(note(Triangle, 0.07, 0.22, hz * 1.5, 0.12));
                }
            }
            Self::Lost => {
                play(slide(Triangle, 0.35, 440.0, 110.0, 0.2));
                play(slide(Noise, 0.3, 1800.0, 200.0, 0.22));
            }
            Self::Boost(charge) => {
                let charge = charge.clamp(0.0, 1.0);
                let seconds = 0.35 + 0.5 * charge;
                play(slide(
                    Square,
                    seconds,
                    196.0,
                    392.0 + 392.0 * charge,
                    0.08 + 0.05 * charge,
                ));
                play(slide(Noise, seconds, 600.0, 3500.0, 0.25 + 0.15 * charge));
            }
            Self::Bump(force) => {
                let force = force.clamp(0.0, 1.0);
                play(note(Noise, 0.0, 0.11, 700.0, 0.35 + 0.4 * force));
                play(slide(Sine, 0.16, 130.0, 65.0, 0.15 + 0.2 * force));
            }
            Self::Wall(force) => {
                let force = force.clamp(0.0, 1.0);
                play(note(Noise, 0.0, 0.08, 2000.0, 0.2 + 0.2 * force));
                // Pitches that do not fit together sound like metal.
                for hz in [612.0, 1003.0, 1709.0] {
                    play(note(Sine, 0.0, 0.25, hz, 0.05 + 0.07 * force));
                }
            }
        }
    }
}

/// White noise in [-1, 1].
pub(super) struct Noise(u32);

impl Noise {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// A one-pole low-pass filter; also what turns a jump of a control into a ramp.
#[derive(Clone, Copy, Default)]
pub(super) struct Smooth(f32);

impl Smooth {
    pub fn towards(&mut self, target: f32, step: f32) -> f32 {
        self.0 += (target - self.0) * step;
        self.0
    }
}

/// How far a filter that lets `hz` through moves per sample.
pub(super) fn step_for(hz: f32, rate: f32) -> f32 {
    1.0 - (-TAU * hz / rate).exp()
}

/// One sample of a pulse wave that is high for `duty` of the turn, with its corners rounded so
/// that they do not ring (PolyBLEP). `phase` in [0, 1), `step` is the phase per sample.
pub(super) fn pulse(phase: f32, step: f32, duty: f32) -> f32 {
    let corner = |at: f32| {
        if at < step {
            let t = at / step;
            2.0 * t - t * t - 1.0
        } else if at > 1.0 - step {
            let t = (at - 1.0) / step;
            t * t + 2.0 * t + 1.0
        } else {
            0.0
        }
    };
    let level = if phase < duty { 1.0 } else { -1.0 };
    level + corner(phase) - corner((phase - duty).rem_euclid(1.0))
}

/// A note while it sounds.
#[derive(Clone, Copy)]
struct Voice {
    note: Note,
    /// Seconds since the order; the note starts after its wait.
    age: f32,
    phase: f32,
    filter: Smooth,
}

impl Voice {
    fn left(&self) -> f32 {
        self.note.after + self.note.seconds - self.age
    }

    fn sample(&mut self, rate: f32, noise: &mut Noise) -> f32 {
        let Note {
            wave,
            after,
            seconds,
            from,
            to,
            level,
        } = self.note;
        let t = self.age - after;
        self.age += 1.0 / rate;
        if t < 0.0 {
            return 0.0;
        }
        let part = t / seconds;
        let hz = from * (to / from).powf(part);
        let step = hz / rate;
        let sound = match wave {
            Wave::Sine => (TAU * self.phase).sin(),
            Wave::Triangle => 1.0 - 4.0 * ((self.phase + 0.25).fract() - 0.5).abs(),
            Wave::Square => pulse(self.phase, step, 0.5),
            Wave::Noise => self.filter.towards(noise.next(), step_for(hz, rate)),
        };
        self.phase = (self.phase + step).fract();
        // The attack rises from zero and the end is under what can be heard: no clicks.
        level * (t / ATTACK).min(1.0) * FADED.powf(part * part) * sound
    }
}

/// The ear hears loudness by ratios: the middle of the scale is well under half the push.
fn loudness(volume: f32) -> f32 {
    1.6 * volume * volume.sqrt()
}

/// The engine turns faster with the speed, always.
fn engine_hz(speed: f32) -> f32 {
    46.0 + 104.0 * speed.clamp(0.0, 1.6)
}

/// All the sounds, mixed.
pub struct Synth {
    rate: f32,
    voices: [Option<Voice>; VOICES],
    noise: Noise,
    ride: Ride,
    /// Loudness of the effects and the engine, and where it is going.
    gain: Smooth,
    volume: f32,
    band: Band,
    /// The same of the music.
    music_gain: Smooth,
    music_volume: f32,
    // The controls of the continuous sounds, which follow `ride` without jumps.
    speed: Smooth,
    throttle: Smooth,
    engine: Smooth,
    drift: Smooth,
    charge: Smooth,
    grass: Smooth,
    engine_phase: f32,
    grumble_phase: f32,
    engine_filter: [Smooth; 2],
    tyre_filter: [Smooth; 2],
    grass_filter: Smooth,
    /// Takes the hardness off the whole mix.
    softener: Smooth,
}

impl Synth {
    /// Silent until it gets a volume.
    pub fn new(rate: f32) -> Self {
        Self {
            rate,
            voices: [None; VOICES],
            noise: Noise(0x9E37_79B9),
            ride: Ride::default(),
            gain: Smooth::default(),
            volume: 0.0,
            band: Band::new(),
            music_gain: Smooth::default(),
            music_volume: 0.0,
            speed: Smooth::default(),
            throttle: Smooth::default(),
            engine: Smooth::default(),
            drift: Smooth::default(),
            charge: Smooth::default(),
            grass: Smooth::default(),
            engine_phase: 0.0,
            grumble_phase: 0.0,
            engine_filter: Default::default(),
            tyre_filter: Default::default(),
            grass_filter: Smooth::default(),
            softener: Smooth::default(),
        }
    }

    /// The loudspeaker may change, and its samples per second with it.
    pub fn set_rate(&mut self, rate: f32) {
        self.rate = rate;
    }

    /// Of the effects and the engine: 0 is silence and 1 the loudest.
    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
    }

    pub fn set_music_volume(&mut self, volume: f32) {
        self.music_volume = volume.clamp(0.0, 1.0);
    }

    pub fn set_music(&mut self, music: Music) {
        self.band.set(music);
    }

    pub fn set_ride(&mut self, ride: Ride) {
        self.ride = ride;
    }

    pub fn play(&mut self, cue: Cue) {
        if self.volume == 0.0 {
            return;
        }
        cue.notes(|note| {
            let voice = Voice {
                note,
                age: 0.0,
                phase: 0.0,
                filter: Smooth::default(),
            };
            let left = |slot: &Option<Voice>| slot.as_ref().map_or(0.0, Voice::left);
            let slot = self
                .voices
                .iter_mut()
                .min_by(|a, b| left(a).total_cmp(&left(b)));
            *slot.expect("there are voices") = Some(voice);
        });
    }

    pub fn sample(&mut self) -> f32 {
        let effects = self.effects();
        let mix = effects + self.music();
        if mix == 0.0 && self.volume == 0.0 && self.softener.0.abs() < FADED {
            // Muted is silence, not something very quiet.
            self.softener.0 = 0.0;
            return 0.0;
        }
        // The curve bends what would not fit instead of cutting it.
        let bent = PEAK * mix.tanh();
        self.softener.towards(bent, step_for(5000.0, self.rate))
    }

    fn music(&mut self) -> f32 {
        let slow = step_for(40.0, self.rate);
        let gain = self.music_gain.towards(self.music_volume, slow);
        if self.music_volume == 0.0 && gain < FADED {
            self.music_gain.0 = 0.0;
            self.band.stop();
            return 0.0;
        }
        loudness(gain) * self.band.sample(self.rate, &mut self.noise)
    }

    fn effects(&mut self) -> f32 {
        let gain = self.gain.towards(self.volume, step_for(40.0, self.rate));
        if self.volume == 0.0 && gain < FADED {
            self.gain.0 = 0.0;
            self.voices = [None; VOICES];
            return 0.0;
        }
        let mut mix = self.engine() + self.tyres() + self.grass();
        for slot in &mut self.voices {
            if let Some(voice) = slot {
                mix += voice.sample(self.rate, &mut self.noise);
                if voice.left() <= 0.0 {
                    *slot = None;
                }
            }
        }
        loudness(gain) * mix
    }

    fn engine(&mut self) -> f32 {
        let slow = step_for(5.0, self.rate);
        let level = self
            .engine
            .towards(f32::from(u8::from(self.ride.engine)), slow);
        let speed = self.speed.towards(self.ride.speed.abs(), slow);
        let throttle = self
            .throttle
            .towards(self.ride.throttle.clamp(0.0, 1.0), slow);
        if level < FADED {
            return 0.0;
        }
        let step = engine_hz(speed) / self.rate;
        self.engine_phase = (self.engine_phase + step).fract();
        // One octave below, the beat of a small engine.
        self.grumble_phase = (self.grumble_phase + step / 2.0).fract();
        let raw = 0.6 * pulse(self.engine_phase, step, 0.3)
            + 0.4 * pulse(self.grumble_phase, step / 2.0, 0.5)
            + 0.12 * self.noise.next();
        // The throttle opens the sound more than it raises it.
        let open = step_for(260.0 + 500.0 * throttle + 500.0 * speed, self.rate);
        let once = self.engine_filter[0].towards(raw, open);
        let sound = self.engine_filter[1].towards(once, open);
        level * (0.04 + 0.025 * throttle) * sound
    }

    fn tyres(&mut self) -> f32 {
        let sweeping = f32::from(u8::from(self.ride.drift.is_some() && self.ride.engine));
        let level = self.drift.towards(sweeping, step_for(12.0, self.rate));
        // While it fades out, the pitch stays where it was.
        let charge = self.ride.drift.unwrap_or(self.charge.0).clamp(0.0, 1.0);
        let charge = self.charge.towards(charge, step_for(5.0, self.rate));
        if level < FADED {
            return 0.0;
        }
        // A band of noise: what is left between two low-pass filters.
        let centre = 1100.0 + 1700.0 * charge;
        let high = self.tyre_filter[0].towards(self.noise.next(), step_for(centre, self.rate));
        let low = self.tyre_filter[1].towards(high, step_for(centre * 0.6, self.rate));
        level * (0.12 + 0.06 * charge) * (high - low)
    }

    fn grass(&mut self) -> f32 {
        let moving = self.ride.speed.abs().min(1.0);
        let target = if self.ride.grass && self.ride.engine {
            moving
        } else {
            0.0
        };
        let level = self.grass.towards(target, step_for(12.0, self.rate));
        if level < FADED {
            return 0.0;
        }
        0.5 * level
            * self
                .grass_filter
                .towards(self.noise.next(), step_for(260.0, self.rate))
    }
}
