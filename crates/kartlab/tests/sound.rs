//! What the sound promises: it never saturates, never clicks, the engine follows the speed and
//! mute is silence. Each sound is also written to `target/sounds/` to be listened to.

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use kart_core::autopilot::Autopilot;
use kart_core::drift::{DriftState, step_drift};
use kart_core::kart::{DT, KartParams, KartState};
use kart_core::race::{Racer, Start};
use kart_core::tracksets::showcase_track;
use kartlab::sound::synth::{PEAK, Synth};
use kartlab::sound::{Cue, Music, Ride, Sound, sweep_cue};

const RATE: usize = 48_000;

const CUES: [(&str, Cue); 18] = [
    ("mover", Cue::Move),
    ("aceptar", Cue::Accept),
    ("volver", Cue::Back),
    ("cuenta", Cue::Count),
    ("ya", Cue::Go),
    ("vuelta", Cue::Lap),
    ("ultima", Cue::LastLap),
    ("record", Cue::Record),
    ("meta", Cue::Finish),
    ("nivel-1", Cue::Charge(1)),
    ("nivel-2", Cue::Charge(2)),
    ("nivel-3", Cue::Charge(3)),
    ("derrape-perdido", Cue::Lost),
    ("turbo-corto", Cue::Boost(0.0)),
    ("turbo-largo", Cue::Boost(1.0)),
    ("golpe", Cue::Bump(0.6)),
    ("golpe-fuerte", Cue::Bump(1.0)),
    ("pared", Cue::Wall(1.0)),
];

const FULL_RIDE: Ride = Ride {
    engine: true,
    speed: 1.2,
    throttle: 1.0,
    drift: Some(1.0),
    grass: true,
};

fn synth(volume: f32) -> Synth {
    let mut synth = Synth::new(RATE as f32);
    synth.set_volume(volume);
    listen(&mut synth, 0.2); // the volume rises from zero
    synth
}

fn listen(synth: &mut Synth, seconds: f64) -> Vec<f32> {
    (0..(seconds * RATE as f64) as usize)
        .map(|_| synth.sample())
        .collect()
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |top, s| s.abs().max(top))
}

fn jump(samples: &[f32]) -> f32 {
    samples
        .windows(2)
        .fold(0.0, |top, pair| (pair[1] - pair[0]).abs().max(top))
}

fn loudness(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

/// 16-bit mono.
fn write_wav(name: &str, samples: &[f32]) {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("../sounds");
    fs::create_dir_all(&folder).unwrap();
    let size = samples.len() as u32 * 2;
    let mut file = Vec::with_capacity(44 + size as usize);
    file.extend(b"RIFF");
    file.extend((36 + size).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    file.extend([1, 0, 1, 0]);
    file.extend((RATE as u32).to_le_bytes());
    file.extend((RATE as u32 * 2).to_le_bytes());
    file.extend([2, 0, 16, 0]);
    file.extend(b"data");
    file.extend(size.to_le_bytes());
    file.extend(
        samples
            .iter()
            .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes()),
    );
    fs::write(folder.join(format!("{name}.wav")), file).unwrap();
}

#[test]
fn every_cue_sounds_ends_and_neither_saturates_nor_clicks() {
    for (name, cue) in CUES {
        let mut synth = synth(0.5);
        synth.play(cue);
        let sound = listen(&mut synth, 2.0);
        write_wav(name, &sound);
        assert!(peak(&sound) > 0.02, "{name} is heard");
        assert!(
            peak(&sound) < 0.5,
            "{name} is not a shout: {}",
            peak(&sound)
        );
        assert!(jump(&sound) < 0.12, "{name} clicks: {}", jump(&sound));
        assert!(sound[0].abs() < 1e-3, "{name} starts from silence");
        assert!(peak(&sound[RATE * 19 / 10..]) < 1e-4, "{name} ends");
    }
}

#[test]
fn everything_at_once_at_full_volume_does_not_saturate() {
    let mut synth = synth(1.0);
    synth.set_ride(FULL_RIDE);
    synth.set_music_volume(1.0);
    synth.set_music(Music::LastLap);
    let mut sound = Vec::new();
    for _ in 0..4 {
        for (_, cue) in CUES {
            synth.play(cue);
        }
        sound.extend(listen(&mut synth, 0.25));
    }
    write_wav("todo", &sound);
    assert!(peak(&sound) <= PEAK);
    assert!(jump(&sound) < 0.45, "{}", jump(&sound));
}

/// The pitch, from the shortest distance at which the wave repeats itself.
fn pitch(samples: &[f32]) -> f64 {
    let window = &samples[..RATE / 4];
    let likeness = |lag: usize| -> f64 {
        let pairs = window[lag..].iter().zip(window);
        pairs.map(|(a, b)| f64::from(a * b)).sum::<f64>() / (window.len() - lag) as f64
    };
    // The lowest note of the engine is half of 46 Hz.
    let all: Vec<f64> = (0..RATE / 20).map(likeness).collect();
    let peaks =
        (RATE / 400..all.len() - 1).filter(|&k| all[k] >= all[k - 1] && all[k] > all[k + 1]);
    // Two turns of the wave look as much alike as one: the first good match is the pitch.
    RATE as f64 / peaks.clone().find(|&k| all[k] > 0.8 * all[0]).unwrap() as f64
}

#[test]
fn the_engine_turns_faster_the_faster_the_kart_goes() {
    let pitches: Vec<f64> = (0..=6)
        .map(|step| {
            let mut synth = synth(0.5);
            let speed = step as f32 * 0.2;
            synth.set_ride(Ride {
                engine: true,
                speed,
                throttle: 1.0,
                ..Ride::default()
            });
            listen(&mut synth, 1.0);
            pitch(&listen(&mut synth, 0.3))
        })
        .collect();
    assert!(
        pitches.windows(2).all(|pair| pair[1] > pair[0] * 1.03),
        "{pitches:?}"
    );
}

#[test]
fn the_engine_stays_under_the_effects() {
    let mut engine = synth(0.5);
    engine.set_ride(Ride {
        engine: true,
        speed: 1.0,
        throttle: 1.0,
        ..Ride::default()
    });
    listen(&mut engine, 1.0);
    let engine = loudness(&listen(&mut engine, 0.5));
    for cue in [
        Cue::Count,
        Cue::Go,
        Cue::Lap,
        Cue::Finish,
        Cue::Bump(0.5),
        Cue::Boost(0.5),
    ] {
        let mut synth = synth(0.5);
        synth.play(cue);
        let effect = loudness(&listen(&mut synth, 0.1));
        assert!(effect > 1.4 * engine, "{cue:?}: {effect} over {engine}");
    }
}

#[test]
fn muted_is_exactly_zero_and_the_change_does_not_click() {
    let mut quiet = synth(0.0);
    quiet.set_ride(FULL_RIDE);
    quiet.set_music(Music::Race);
    quiet.play(Cue::Finish);
    assert!(listen(&mut quiet, 0.5).iter().all(|&s| s == 0.0));

    let mut synth = synth(0.8);
    synth.set_ride(FULL_RIDE);
    synth.set_music_volume(0.8);
    synth.set_music(Music::Race);
    synth.play(Cue::Finish);
    let mut sound = listen(&mut synth, 0.3);
    synth.set_volume(0.0);
    synth.set_music_volume(0.0);
    sound.extend(listen(&mut synth, 0.3));
    assert!(jump(&sound) < 0.4);
    assert!(sound[RATE * 55 / 100..].iter().all(|&s| s == 0.0));
}

/// The best time that `work` has taken so far (ms).
fn time<T>(best: &mut f64, work: impl FnOnce() -> T) {
    let start = Instant::now();
    black_box(work());
    *best = best.min(start.elapsed().as_secs_f64() * 1000.0);
}

/// How many milliseconds it takes depends on how fast the computer goes at the moment, with the
/// battery low or with something else to do. So it is measured against plain arithmetic done at
/// the same time, in small turns, and the best of each turn is what counts.
#[test]
fn a_second_of_everything_costs_little() {
    const TURNS: usize = 100;
    let sum = |links: usize| (0..links).fold(black_box(1.0_f32), |x, _| x * 0.999 + 0.01);
    let (mut sound, mut sums) = ([f64::INFINITY; TURNS], [f64::INFINITY; TURNS]);
    for _ in 0..8 {
        let mut synth = synth(0.5);
        synth.set_ride(FULL_RIDE);
        synth.set_music_volume(0.5);
        synth.set_music(Music::Race);
        for (_, cue) in CUES {
            synth.play(cue);
        }
        for (sound, sums) in sound.iter_mut().zip(&mut sums) {
            time(sound, || listen(&mut synth, 1.0 / TURNS as f64));
            time(sums, || sum(RATE / TURNS * 100));
        }
    }
    let [sound, sums] = [sound, sums].map(|best| best.iter().sum::<f64>());
    // At full speed the sums take some 10 ms and the sound 25. With every core busy, the sound
    // gets to five times the sums. The limit is what would be a tenth of a core at full speed.
    println!("1 s of sound in {sound:.1} ms, the sums in {sums:.1} ms");
    assert!(sound < 10.0 * sums, "{sound} ms, against {sums} ms");
}

// -- music ------------------------------------------------------------------------------------------

/// Only the music, at the volume of the first time.
fn band(music: Music) -> Synth {
    let mut synth = Synth::new(RATE as f32);
    synth.set_music_volume(0.5);
    synth.set_music(music);
    synth
}

/// Both tunes whole, and a race with its last lap: `musica-menu`, `musica-carrera` and
/// `musica-ultima-vuelta`.
#[test]
fn the_tunes_neither_click_nor_shout() {
    for (name, music, seconds) in [
        ("musica-menu", Music::Calm, 45.0),
        ("musica-carrera", Music::Race, 60.0),
        ("musica-ultima-vuelta", Music::LastLap, 52.0),
    ] {
        let sound = listen(&mut band(music), seconds);
        write_wav(name, &sound);
        assert!(peak(&sound) < 0.35, "{name}: {}", peak(&sound));
        assert!(jump(&sound) < 0.12, "{name} clicks: {}", jump(&sound));
        // It never stops: no hole of half a second.
        for (k, part) in sound.chunks(RATE / 2).enumerate() {
            assert!(loudness(part) > 0.004, "{name} is silent at {k}");
        }
    }
}

#[test]
fn the_music_stays_under_the_effects_and_the_last_lap_is_faster() {
    let music = loudness(&listen(&mut band(Music::Race), 20.0));
    let mut engine = synth(0.5);
    engine.set_ride(Ride {
        engine: true,
        speed: 1.0,
        throttle: 1.0,
        ..Ride::default()
    });
    assert!(music < loudness(&listen(&mut engine, 2.0)));
    for cue in [Cue::Count, Cue::Lap, Cue::Charge(2), Cue::Bump(0.5)] {
        let mut synth = synth(0.5);
        synth.play(cue);
        let effect = loudness(&listen(&mut synth, 0.1));
        assert!(effect > 1.4 * music, "{cue:?}: {effect} over {music}");
    }
    // The blows of the bass drum in ten seconds of the theme.
    let beats = |music: Music| {
        let sound = listen(&mut band(music), 10.0);
        let low = sound.chunks(RATE / 100).map(loudness).collect::<Vec<f32>>();
        let top = low.iter().fold(0.0_f32, |top, &l| top.max(l));
        low.windows(2)
            .filter(|pair| pair[0] < 0.55 * top && pair[1] >= 0.55 * top)
            .count()
    };
    let (race, last) = (beats(Music::Race), beats(Music::LastLap));
    assert!(last > race, "{race} and {last}");
}

/// A pause goes on where it was; after the silence of a countdown it starts from the top.
#[test]
fn the_music_comes_and_goes_without_cuts() {
    let start = listen(&mut band(Music::Race), 1.0);
    let mut synth = band(Music::Race);
    listen(&mut synth, 5.0);
    let mut around = Vec::new();
    for (music, seconds) in [
        (Music::Silence, 1.0),
        (Music::Race, 1.0),
        (Music::Calm, 1.5),
        (Music::Silence, 3.0),
    ] {
        synth.set_music(music);
        let sound = listen(&mut synth, seconds);
        if music == Music::Silence {
            assert_eq!(peak(&sound[RATE / 2..]), 0.0);
        } else {
            assert!(loudness(&sound[RATE / 2..]) > 0.004);
        }
        around.extend(sound);
    }
    assert!(jump(&around) < 0.12, "{}", jump(&around));
    synth.set_music(Music::Race);
    let again = listen(&mut synth, 1.0);
    // The drums are noise, never twice the same: the shape of the loudness is.
    let shape = |sound: &[f32]| sound.chunks(RATE / 20).map(loudness).collect::<Vec<f32>>();
    for (a, b) in shape(&start[RATE / 5..])
        .iter()
        .zip(shape(&again[RATE / 5..]))
    {
        assert!((a - b).abs() < 0.01, "{a} {b}");
    }
}

#[test]
fn twenty_seconds_of_driving() {
    let track = showcase_track("harbor").unwrap();
    let params = KartParams::default();
    let pilot = Autopilot::new(&track, &params);
    let mut racer = Racer::new(track, Start::default());
    let mut drift = DriftState::default();
    let mut synth = synth(0.5);
    synth.set_music_volume(0.5);
    synth.set_music(Music::Race);
    let mut sound = Vec::new();
    for frame in 0..20 * 60 {
        let (steer, throttle) = pilot.act(&racer);
        // Hold the sweep in every other stretch of two seconds.
        drift.hold = frame / 120 % 2 == 1;
        let before = drift;
        racer.step_drifting(steer, throttle, &mut drift);
        if let Some(cue) = sweep_cue(&before, &drift) {
            synth.play(cue);
        }
        synth.set_ride(Ride {
            engine: true,
            speed: (racer.speed() / params.max_speed) as f32,
            throttle: throttle as f32,
            drift: drift.active.then(|| drift.charge() as f32),
            grass: racer.on_grass(),
        });
        sound.extend(listen(&mut synth, 1.0 / 60.0));
    }
    write_wav("conduccion", &sound);
    assert!(drift.push_id >= 2, "the drive has pushes");
    assert!(peak(&sound) < 0.5, "{}", peak(&sound));
    assert!(jump(&sound) < 0.12, "{}", jump(&sound));
}

/// What is heard of a sweep of some steps, let go or lost on the grass at the end.
fn heard_of_a_sweep(steps: usize, lost: bool) -> Vec<Cue> {
    let mut kart = KartState {
        vx: 16.0,
        ..KartState::default()
    };
    let mut drift = DriftState::default();
    let mut cues = Vec::new();
    for step in 0..steps + 60 {
        let over = step >= steps;
        drift.hold = lost || !over;
        let before = drift;
        let grass = lost && over;
        let params = KartParams::default();
        step_drift(&mut kart, 0.5, 1.0, grass, &params, DT, &mut drift);
        cues.extend(sweep_cue(&before, &drift));
    }
    cues
}

#[test]
fn each_level_of_a_sweep_is_heard_once_and_then_the_push_or_the_loss() {
    let [one, two, three] = [1, 2, 3].map(Cue::Charge);
    assert_eq!(heard_of_a_sweep(5, false), [], "a touch gives nothing");
    assert_eq!(
        heard_of_a_sweep(5, true),
        [],
        "nor is there anything to lose"
    );
    assert_eq!(
        heard_of_a_sweep(200, false),
        [one, two, three, Cue::Boost(1.0)]
    );
    assert_eq!(heard_of_a_sweep(100, true), [one, two, Cue::Lost]);
    let short = heard_of_a_sweep(40, false);
    assert!(matches!(short[..], [Cue::Charge(1), Cue::Boost(charge)] if charge < 0.45));
}

#[test]
fn a_frame_that_says_nothing_has_neither_engine_nor_music() {
    let mut sound = Sound::silent();
    sound.ride(FULL_RIDE);
    sound.music(Music::Race);
    sound.end_frame();
    assert!(sound.current_ride().engine && sound.current_music() == Music::Race);
    sound.end_frame();
    assert_eq!(sound.current_ride(), Ride::default());
    assert_eq!(sound.current_music(), Music::Silence);
    sound.play(Cue::Lap);
    assert_eq!(sound.heard, [Cue::Lap]);
}

#[test]
fn the_real_speaker_opens_and_closes_without_a_word() {
    // Volume 0: the tests never make noise. Without a sound card nothing happens either.
    let start = Instant::now();
    let mut sound = Sound::open(false, 5, 5);
    assert!(
        start.elapsed().as_millis() < 20,
        "opening it does not make the game wait"
    );
    sound.play(Cue::Finish);
    sound.end_frame();
    std::thread::sleep(std::time::Duration::from_millis(200));
    drop(sound);
}
