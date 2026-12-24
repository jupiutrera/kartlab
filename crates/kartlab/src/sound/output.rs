//! The loudspeaker: hands the samples of the [`Synth`] to the sound card.

use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, FromSample, SampleFormat, SizedSample};

use super::music::Music;
use super::synth::{Cue, Ride, Synth};

/// Effects that fit in the queue. If the sound card stops asking for samples the rest is lost,
/// which is better than making the game wait.
const QUEUE: usize = 64;
/// An effect later than this no longer goes with what is on screen: it is not played.
const LATE: Duration = Duration::from_millis(300);
/// Without a working sound card, look for one again this often.
const RETRY: Duration = Duration::from_secs(3);

/// How things are now. It is not a queue, so the last word is never lost, however long the sound
/// card has been away.
#[derive(Clone, Copy, Debug, Default)]
struct State {
    ride: Ride,
    music: Music,
    /// Of the effects, and of the music.
    volumes: (f32, f32),
}

enum Signal {
    Broken,
    Close,
}

/// The way to talk to the sound card. Dropping it closes the sound.
pub(super) struct Speaker {
    cues: SyncSender<(Instant, Cue)>,
    state: Arc<Mutex<State>>,
    signals: Sender<Signal>,
}

impl Speaker {
    /// Opening the sound card can take a while, so a thread does it and keeps it.
    pub fn open() -> Self {
        let (cues, player) = Player::new();
        let state = player.state.clone();
        let (signals, wake) = channel();
        let broken = signals.clone();
        std::thread::spawn(move || {
            let player = Arc::new(Mutex::new(player));
            loop {
                let stream = start(&player, &broken);
                let signal = match stream {
                    Some(_) => wake.recv().ok(),
                    None => Some(wake.recv_timeout(RETRY).unwrap_or(Signal::Broken)),
                };
                if !matches!(signal, Some(Signal::Broken)) {
                    return;
                }
                drop(stream);
            }
        });
        Self {
            cues,
            state,
            signals,
        }
    }

    pub fn play(&self, cue: Cue) {
        // Full, or closed: the game goes on without that sound.
        let _ = self.cues.try_send((Instant::now(), cue));
    }

    pub fn set_scene(&self, ride: Ride, music: Music) {
        self.set(|state| (state.ride, state.music) = (ride, music));
    }

    pub fn set_volumes(&self, effects: f32, music: f32) {
        self.set(|state| state.volumes = (effects, music));
    }

    fn set(&self, change: impl FnOnce(&mut State)) {
        if let Ok(mut state) = self.state.lock() {
            change(&mut state);
        }
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        self.set_volumes(0.0, 0.0);
        let _ = self.signals.send(Signal::Close);
    }
}

struct Player {
    synth: Synth,
    cues: Receiver<(Instant, Cue)>,
    state: Arc<Mutex<State>>,
}

impl Player {
    /// The player, and where the effects are sent to it.
    fn new() -> (SyncSender<(Instant, Cue)>, Self) {
        let (sender, cues) = sync_channel(QUEUE);
        let player = Self {
            synth: Synth::new(48_000.0),
            cues,
            state: Arc::default(),
        };
        (sender, player)
    }

    fn follow_orders(&mut self) {
        // If the game is writing it right now, it is read the next time: this never waits.
        if let Ok(state) = self.state.try_lock() {
            self.synth.set_ride(state.ride);
            self.synth.set_music(state.music);
            self.synth.set_volume(state.volumes.0);
            self.synth.set_music_volume(state.volumes.1);
        }
        for (when, cue) in self.cues.try_iter() {
            if when.elapsed() < LATE {
                self.synth.play(cue);
            }
        }
    }
}

/// `None` if there is no sound card or it does not want to: the game is silent, that is all.
fn start(player: &Arc<Mutex<Player>>, broken: &Sender<Signal>) -> Option<cpal::Stream> {
    let device = cpal::default_host().default_output_device()?;
    let config = device.default_output_config().ok()?;
    let stream = match config.sample_format() {
        SampleFormat::F32 => stream::<f32>(&device, config.into(), player, broken),
        SampleFormat::I16 => stream::<i16>(&device, config.into(), player, broken),
        SampleFormat::I32 => stream::<i32>(&device, config.into(), player, broken),
        SampleFormat::U16 => stream::<u16>(&device, config.into(), player, broken),
        _ => None,
    }?;
    stream.play().ok()?;
    Some(stream)
}

fn stream<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    player: &Arc<Mutex<Player>>,
    broken: &Sender<Signal>,
) -> Option<cpal::Stream> {
    let channels = usize::from(config.channels);
    let rate = config.sample_rate as f32;
    player.lock().ok()?.synth.set_rate(rate);
    let (player, broken) = (player.clone(), broken.clone());
    let fill = move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
        // Only one stream is alive at a time, so the lock is always free.
        let Ok(mut player) = player.try_lock() else {
            return data.fill(T::from_sample(0.0));
        };
        player.follow_orders();
        for frame in data.chunks_mut(channels) {
            frame.fill(T::from_sample(player.synth.sample()));
        }
    };
    let failed = move |error: cpal::Error| {
        // After these the stream goes on by itself.
        let harmless = [
            ErrorKind::DeviceChanged,
            ErrorKind::RealtimeDenied,
            ErrorKind::Xrun,
        ];
        if !harmless.contains(&error.kind()) {
            let _ = broken.send(Signal::Broken);
        }
    };
    device.build_output_stream(config, fill, failed, None).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(player: &mut Player) -> f32 {
        player.follow_orders();
        (0..24_000).fold(0.0, |top, _| player.synth.sample().abs().max(top))
    }

    /// A speaker whose sound card has not started.
    fn speaker() -> (Speaker, Player) {
        let (cues, player) = Player::new();
        let speaker = Speaker {
            cues,
            state: player.state.clone(),
            signals: channel().0,
        };
        (speaker, player)
    }

    #[test]
    fn a_sound_card_that_comes_back_finds_things_as_they_are_now() {
        let (speaker, mut player) = speaker();
        let engine = Ride {
            engine: true,
            speed: 1.0,
            throttle: 1.0,
            ..Ride::default()
        };
        speaker.set_volumes(1.0, 0.0);
        speaker.set_scene(engine, Music::Silence);
        for _ in 0..2 * QUEUE {
            speaker.play(Cue::Lap); // more than fit
        }
        speaker.set_scene(Ride::default(), Music::Silence);
        speaker.set_volumes(0.0, 0.0);
        assert_eq!(peak(&mut player), 0.0);
        speaker.set_volumes(1.0, 0.0);
        assert_eq!(peak(&mut player), 0.0, "neither the engine nor old effects");
        speaker.set_scene(engine, Music::Silence);
        assert!(peak(&mut player) > 0.01);
    }

    #[test]
    fn an_effect_is_heard_at_once_or_not_at_all() {
        let (speaker, mut player) = speaker();
        speaker.set_volumes(1.0, 0.0);
        speaker.play(Cue::Lap);
        assert!(peak(&mut player) > 0.01);
        let (speaker, mut player) = self::speaker();
        speaker.set_volumes(1.0, 0.0);
        let long_ago = Instant::now().checked_sub(2 * LATE).unwrap();
        speaker.cues.try_send((long_ago, Cue::Lap)).unwrap();
        assert_eq!(peak(&mut player), 0.0);
    }
}
