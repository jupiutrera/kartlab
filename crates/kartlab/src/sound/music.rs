//! The music: two tunes written for this game, one for the menus and one for the races, played
//! by the synthesizer note by note. There are no audio files.
//!
//! A tune is a list of bars, each with its chord and its melody. The bass, the arpeggio and the
//! drums come from the chords, so that changing a bar changes all of them.

use std::f32::consts::TAU;

use super::synth::{Noise, Smooth, pulse, step_for};

/// What should be playing. A screen says it on every frame, as with the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Music {
    #[default]
    Silence,
    /// The menus, and looking at the AI.
    Calm,
    Race,
    /// The same, faster.
    LastLap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tune {
    Calm,
    Race,
}

impl Music {
    /// That of lap number `lap` of a race of `laps`.
    pub fn of_lap(lap: u32, laps: u32) -> Self {
        if lap == laps && laps > 1 {
            Self::LastLap
        } else {
            Self::Race
        }
    }

    fn tune(self) -> Option<Tune> {
        match self {
            Self::Silence => None,
            Self::Calm => Some(Tune::Calm),
            Self::Race | Self::LastLap => Some(Tune::Race),
        }
    }

    /// Beats a minute.
    fn tempo(self) -> f32 {
        match self {
            Self::Silence | Self::Calm => 92.0,
            Self::Race => 136.0,
            Self::LastLap => 156.0,
        }
    }
}

/// Steps of a bar: sixteenths.
const BAR: usize = 16;
/// It comes and goes in this long (s).
const FADE: f32 = 0.35;
/// After a silence this long (s) a tune starts again from the top; a shorter one is a pause.
const REST: f32 = 2.0;

/// A chord, by its three notes, and the melody over it: eight eighths, each one a note, `-` to
/// hold the last one or `.` for nothing.
type Bar = (&'static str, &'static str);

const RACE: [Bar; 32] = [
    // The theme.
    ("E3 G3 B3", "B4 -  E5 -  F#5 G5 -  F#5"),
    ("C3 E3 G3", "E5 -  C5 -  -  -  D5 E5"),
    ("G3 B3 D4", "D5 -  B4 -  G4 -  B4 D5"),
    ("D3 F#3 A3", "F#5 - -  E5 D5 -  A4 -"),
    ("E3 G3 B3", "B4 -  E5 -  F#5 G5 -  A5"),
    ("C3 E3 G3", "G5 -  E5 -  -  -  G5 A5"),
    ("A3 C4 E4", "C6 -  B5 A5 -  G5 E5 -"),
    ("B3 D#4 F#4", "F#5 - D#5 - B4 -  -  ."),
    // Again, with another ending.
    ("E3 G3 B3", "B4 -  E5 -  F#5 G5 -  F#5"),
    ("C3 E3 G3", "E5 -  C5 -  -  -  D5 E5"),
    ("G3 B3 D4", "D5 -  B4 -  G4 -  B4 D5"),
    ("D3 F#3 A3", "F#5 - -  E5 D5 -  A4 -"),
    ("E3 G3 B3", "B4 -  E5 -  F#5 G5 -  A5"),
    ("C3 E3 G3", "G5 -  E5 -  -  -  G5 A5"),
    ("A3 C4 E4", "C6 -  B5 A5 -  B5 C6 -"),
    ("B3 D#4 F#4", "B5 -  -  -  F#5 - D#5 -"),
    // Up.
    ("C3 E3 G3", "G5 -  -  A5 G5 -  E5 -"),
    ("D3 F#3 A3", "F#5 - -  F#5 E5 - D5 -"),
    ("E3 G3 B3", "E5 -  B4 -  E5 G5 B5 -"),
    ("E3 G3 B3", "-  -  A5 G5 F#5 - E5 -"),
    ("C3 E3 G3", "G5 -  -  A5 B5 -  G5 -"),
    ("D3 F#3 A3", "A5 -  -  F#5 D5 - F#5 -"),
    ("B3 D#4 F#4", "B5 -  A5 -  F#5 - D#5 -"),
    ("B3 D#4 F#4", "F#5 - -  -  B4 -  -  ."),
    // A breath, without the drums at first.
    ("A3 C4 E4", "E5 -  -  -  -  -  D5 C5"),
    ("E3 G3 B3", "B4 -  -  -  -  -  -  -"),
    ("C3 E3 G3", "C5 -  -  -  -  -  D5 E5"),
    ("G3 B3 D4", "D5 -  -  -  -  -  -  -"),
    ("A3 C4 E4", "E5 -  -  -  -  -  F#5 G5"),
    ("E3 G3 B3", "B5 -  -  -  -  -  G5 -"),
    ("B3 D#4 F#4", "F#5 - -  -  -  -  -  -"),
    ("B3 D#4 F#4", "D#5 - -  -  F#5 - A5 -"),
];

const CALM: [Bar; 16] = [
    ("F3 A3 C4", "A4 -  -  C5 E5 -  -  -"),
    ("G3 B3 D4", "D5 -  -  B4 -  -  -  -"),
    ("E3 G3 B3", "G4 -  -  B4 D5 -  -  -"),
    ("A3 C4 E4", "C5 -  -  -  -  -  -  ."),
    ("F3 A3 C4", "A4 -  -  C5 E5 -  G5 -"),
    ("G3 B3 D4", "F5 -  -  D5 -  -  B4 -"),
    ("C3 E3 G3", "C5 -  -  -  E5 -  -  -"),
    ("C3 E3 G3", "G4 -  -  -  -  -  -  ."),
    ("D3 F3 A3", "F5 -  -  E5 D5 -  -  -"),
    ("G3 B3 D4", "D5 -  -  -  B4 -  G4 -"),
    ("E3 G3 B3", "E5 -  -  D5 B4 -  -  -"),
    ("A3 C4 E4", "C5 -  -  -  A4 -  -  -"),
    ("D3 F3 A3", "D5 -  F5 -  A5 -  -  -"),
    ("G3 B3 D4", "G5 -  -  F5 D5 -  B4 -"),
    ("C3 E3 G3", "C5 -  -  -  -  -  -  -"),
    ("G3 B3 D4", "D5 -  -  -  -  -  .  ."),
];

/// The instruments. Each one plays one note at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Lead,
    /// The lead again, a moment later and softer.
    Echo,
    Arpeggio,
    Bass,
    Kick,
    Snare,
    Hat,
}

const PARTS: usize = 7;

#[derive(Clone, Copy)]
struct Hit {
    part: Part,
    hz: f32,
    level: f32,
    /// How long it lasts, in steps.
    steps: f32,
}

/// The pitch of `F#5`: letter, sharp and octave.
fn pitch(name: &str) -> f32 {
    let (letter, rest) = name.split_at(1);
    let (sharp, octave) = match rest.strip_prefix('#') {
        Some(octave) => (1, octave),
        None => (0, rest),
    };
    let above_c = match letter {
        "C" => 0,
        "D" => 2,
        "E" => 4,
        "F" => 5,
        "G" => 7,
        "A" => 9,
        "B" => 11,
        _ => unreachable!("{name} is not a note"),
    };
    let octave: i32 = octave.parse().expect("an octave");
    // A4 is 440 Hz.
    let from_a4 = above_c + sharp - 9 + 12 * (octave - 4);
    440.0 * 2.0_f32.powf(from_a4 as f32 / 12.0)
}

/// A tune ready to play: what sounds at each step.
struct Song(Vec<Vec<Hit>>);

impl Song {
    fn new(tune: Tune) -> Self {
        let bars: &[Bar] = match tune {
            Tune::Calm => &CALM,
            Tune::Race => &RACE,
        };
        let mut song = Self(vec![Vec::new(); bars.len() * BAR]);
        let mut melody: Vec<(usize, f32, usize)> = Vec::new();
        for (bar, (chord, tune_line)) in bars.iter().enumerate() {
            let start = bar * BAR;
            for (k, token) in tune_line.split_whitespace().enumerate() {
                match token {
                    "-" => melody.last_mut().expect("a note to hold").2 += 2,
                    "." => {}
                    note => melody.push((start + 2 * k, pitch(note), 2)),
                }
            }
            let chord: Vec<f32> = chord.split_whitespace().map(pitch).collect();
            match tune {
                Tune::Calm => song.calm_bar(start, &chord),
                Tune::Race => song.race_bar(start, &chord, bars.len()),
            }
        }
        let (loud, soft) = match tune {
            Tune::Calm => (0.055, 0.02),
            Tune::Race => (0.038, 0.012),
        };
        for (at, hz, steps) in melody {
            let steps = steps as f32;
            song.hit(at, Part::Lead, hz, loud, steps * 0.95);
            song.hit(at + 3, Part::Echo, hz, soft, steps * 0.9);
        }
        song
    }

    /// Past the end is the beginning: the tune goes round.
    fn hit(&mut self, at: usize, part: Part, hz: f32, level: f32, steps: f32) {
        let at = at % self.0.len();
        self.0[at].push(Hit {
            part,
            hz,
            level,
            steps,
        });
    }

    fn calm_bar(&mut self, start: usize, chord: &[f32]) {
        for (k, note) in [0, 1, 2, 1, 0, 1, 2, 1].into_iter().enumerate() {
            let level = if k % 4 == 0 { 0.03 } else { 0.022 };
            let hz = 2.0 * chord[note];
            self.hit(start + 2 * k, Part::Arpeggio, hz, level, 2.0);
        }
        self.hit(start, Part::Bass, chord[0] / 2.0, 0.075, 9.0);
        self.hit(start + 10, Part::Bass, chord[2] / 2.0, 0.05, 5.0);
    }

    fn race_bar(&mut self, start: usize, chord: &[f32], bars: usize) {
        let bar = start / BAR;
        // The last eight bars start with less and come back with a roll.
        let breath = bar + 8 >= bars;
        let quiet = breath && bar + 4 < bars;
        for k in 0..BAR {
            let (note, octave) = [(0, 2.0), (1, 2.0), (2, 2.0), (0, 4.0)][k % 4];
            let level = if k % 4 == 0 { 0.015 } else { 0.01 };
            self.hit(start + k, Part::Arpeggio, octave * chord[note], level, 0.9);
        }
        // The roots go from C3 to B3: an octave below is the bass.
        let (root, fifth) = (chord[0] / 2.0, chord[2] / 2.0);
        for (k, hz) in [root, root, 2.0 * root, root, root, 2.0 * root, fifth, fifth]
            .into_iter()
            .enumerate()
        {
            if !quiet || k % 4 == 0 {
                let steps = if quiet { 7.0 } else { 1.7 };
                self.hit(start + 2 * k, Part::Bass, hz, 0.064, steps);
            }
        }
        for k in (0..BAR).step_by(2) {
            let level = if k % 4 == 2 { 0.022 } else { 0.012 };
            self.hit(start + k, Part::Hat, 7000.0, level, 0.7);
        }
        if quiet {
            return;
        }
        for k in [0, 6, 8] {
            self.hit(start + k, Part::Kick, 52.0, 0.12, 2.0);
        }
        if bar + 1 == bars {
            for k in 8..BAR {
                let level = 0.022 + 0.006 * (k - 8) as f32;
                self.hit(start + k, Part::Snare, 2600.0, level, 1.0);
            }
        } else {
            for k in [4, 12] {
                self.hit(start + k, Part::Snare, 2600.0, 0.06, 2.0);
            }
        }
    }
}

/// A note while it sounds.
#[derive(Clone, Copy)]
struct Tone {
    hit: Hit,
    age: f32,
    seconds: f32,
    phase: f32,
    filter: Smooth,
}

impl Tone {
    fn sample(&mut self, tune: Tune, rate: f32, noise: &mut Noise) -> f32 {
        let (t, left) = (self.age, self.seconds - self.age);
        self.age += 1.0 / rate;
        // How it dies away: the melody holds and the drums are a blow.
        let (fade, attack) = match self.hit.part {
            Part::Lead | Part::Echo => (1.6, 0.008),
            Part::Arpeggio if tune == Tune::Race => (14.0, 0.003),
            Part::Arpeggio => (5.0, 0.006),
            Part::Bass => (3.0, 0.006),
            Part::Kick => (18.0, 0.002),
            Part::Snare => (24.0, 0.002),
            Part::Hat => (60.0, 0.001),
        };
        let hz = match self.hit.part {
            // Long notes tremble a little after a while.
            Part::Lead => {
                let depth = 0.006 * ((t - 0.25) / 0.3).clamp(0.0, 1.0);
                self.hit.hz * (1.0 + depth * (TAU * 5.5 * t).sin())
            }
            Part::Kick => self.hit.hz * (1.0 + 2.2 * (-t * 45.0).exp()),
            _ => self.hit.hz,
        };
        let step = hz / rate;
        let triangle = 1.0 - 4.0 * ((self.phase + 0.25).fract() - 0.5).abs();
        let sound = match self.hit.part {
            Part::Lead | Part::Echo if tune == Tune::Calm => triangle,
            Part::Lead | Part::Echo => {
                let reed = pulse(self.phase, step, 0.25) + 0.5; // its middle is not zero
                self.filter.towards(reed, step_for(3200.0, rate))
            }
            Part::Arpeggio if tune == Tune::Race => pulse(self.phase, step, 0.5),
            Part::Arpeggio | Part::Bass => triangle,
            Part::Kick => (TAU * self.phase).sin(),
            Part::Snare => self.filter.towards(noise.next(), step_for(hz, rate)),
            // What is left without the low part.
            Part::Hat => {
                let raw = noise.next();
                raw - self.filter.towards(raw, step_for(hz, rate))
            }
        };
        self.phase = (self.phase + step).fract();
        // From zero and back to zero: no clicks.
        let edges = (t / attack).min(1.0) * (left / 0.012).clamp(0.0, 1.0);
        self.hit.level * edges * (-fade * t).exp() * sound
    }
}

/// Plays what it is told, without cuts.
pub(super) struct Band {
    calm: Song,
    race: Song,
    wanted: Music,
    /// The one that sounds, or that sounded last.
    tune: Tune,
    /// The next step, and how long until it (s).
    step: usize,
    wait: f32,
    /// 0 to 1: how much of it is in.
    level: f32,
    /// How long there has been silence (s).
    silence: f32,
    tones: [Option<Tone>; PARTS],
}

impl Band {
    pub fn new() -> Self {
        Self {
            calm: Song::new(Tune::Calm),
            race: Song::new(Tune::Race),
            wanted: Music::Silence,
            tune: Tune::Calm,
            step: 0,
            wait: 0.0,
            level: 0.0,
            silence: REST,
            tones: [None; PARTS],
        }
    }

    pub fn set(&mut self, music: Music) {
        self.wanted = music;
    }

    /// Forget where it was: the next tune starts from the top.
    pub fn stop(&mut self) {
        (self.level, self.silence) = (0.0, REST);
        self.tones = [None; PARTS];
    }

    pub fn sample(&mut self, rate: f32, noise: &mut Noise) -> f32 {
        let wanted = self.wanted.tune();
        let change = 1.0 / (FADE * rate);
        if wanted == Some(self.tune) && self.silence < REST {
            self.level = (self.level + change).min(1.0);
        } else if self.level > 0.0 {
            self.level = (self.level - change).max(0.0);
        } else if let Some(tune) = wanted {
            self.tune = tune;
            (self.step, self.wait, self.level) = (0, 0.0, 1.0);
            self.tones = [None; PARTS];
        }
        if self.level <= 0.0 {
            self.silence += 1.0 / rate;
            return 0.0;
        }
        self.silence = 0.0;
        self.wait -= 1.0 / rate;
        if self.wait <= 0.0 {
            self.next_step();
        }
        let tune = self.tune;
        let mut mix = 0.0;
        for slot in &mut self.tones {
            if let Some(tone) = slot {
                mix += tone.sample(tune, rate, noise);
                if tone.age >= tone.seconds {
                    *slot = None;
                }
            }
        }
        self.level * mix
    }

    fn next_step(&mut self) {
        // While it leaves, it does not change its pace.
        let playing = match (self.wanted, self.tune) {
            (Music::LastLap, Tune::Race) => Music::LastLap,
            (_, Tune::Race) => Music::Race,
            (_, Tune::Calm) => Music::Calm,
        };
        let seconds = 60.0 / playing.tempo() / 4.0;
        self.wait += seconds;
        let song = match self.tune {
            Tune::Calm => &self.calm,
            Tune::Race => &self.race,
        };
        for &hit in &song.0[self.step] {
            self.tones[hit.part as usize] = Some(Tone {
                hit,
                age: 0.0,
                seconds: hit.steps * seconds,
                phase: 0.0,
                filter: Smooth::default(),
            });
        }
        self.step = (self.step + 1) % song.0.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The notes of a name without its octave, as semitones above C.
    fn class(hz: f32) -> i32 {
        ((12.0 * (hz / 440.0).log2()).round() as i32 + 9).rem_euclid(12)
    }

    #[test]
    fn a_name_is_a_pitch() {
        assert_eq!(pitch("A4"), 440.0);
        assert!((pitch("C4") - 261.63).abs() < 0.01);
        assert!((pitch("F#5") - 739.99).abs() < 0.01);
    }

    /// Every bar has its eight eighths, and what falls on the beat goes with the chord: a note of
    /// it or the one that makes it a seventh or a ninth.
    #[test]
    fn the_melody_fits_the_chords() {
        for bars in [&RACE[..], &CALM[..]] {
            for (chord, melody) in bars {
                assert_eq!(melody.split_whitespace().count(), 8, "{melody}");
                let root = class(pitch(chord.split_whitespace().next().unwrap()));
                for token in melody.split_whitespace().step_by(4) {
                    if token.len() < 2 {
                        continue;
                    }
                    let above = (class(pitch(token)) - root).rem_euclid(12);
                    assert!(
                        [0, 2, 3, 4, 7, 10, 11].contains(&above),
                        "{token} over {chord}"
                    );
                }
            }
        }
    }

    /// A note that another one of the same part cuts short would click.
    #[test]
    fn no_part_plays_over_itself() {
        for tune in [Tune::Calm, Tune::Race] {
            let song = Song::new(tune);
            let n = song.0.len();
            for (at, hits) in song.0.iter().enumerate() {
                for hit in hits {
                    let same = |k: usize| {
                        let others = &song.0[(at + k) % n];
                        others.iter().filter(|other| other.part == hit.part).count()
                    };
                    assert_eq!(same(0), 1, "{:?} at {at}", hit.part);
                    let next = (1..=n).find(|&k| same(k) > 0).unwrap();
                    let long = hit.steps <= next as f32;
                    assert!(long, "{:?} at {at}: {} of {next}", hit.part, hit.steps);
                }
            }
        }
    }
}
