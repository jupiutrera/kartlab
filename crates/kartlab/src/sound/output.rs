//! The loudspeaker: hands the samples of the [`Synth`] to the sound card.

use std::sync::mpsc::{Receiver, Sender, SyncSender, TryRecvError, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, FromSample, SampleFormat, SizedSample};

use super::synth::{Cue, Ride, Synth};

/// Orders that fit in the queue. If the sound card stops asking for samples the rest is lost,
/// which is better than making the game wait.
const QUEUE: usize = 256;
/// Without a working sound card, look for one again this often.
const RETRY: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug)]
pub(super) enum Order {
    Ride(Ride),
    Play(Cue),
    Volume(f32),
}

enum Signal {
    Broken,
    Close,
}

/// The way to talk to the sound card. Dropping it closes the sound.
pub(super) struct Speaker {
    orders: SyncSender<Order>,
    signals: Sender<Signal>,
}

impl Speaker {
    /// Opening the sound card can take a while, so a thread does it and keeps it.
    pub fn open() -> Self {
        let (orders, inbox) = sync_channel(QUEUE);
        let (signals, wake) = channel();
        let broken = signals.clone();
        std::thread::spawn(move || {
            let player = Arc::new(Mutex::new(Player {
                synth: Synth::new(48_000.0),
                inbox,
            }));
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
        Self { orders, signals }
    }

    pub fn send(&self, order: Order) {
        // Full, or closed: the game goes on without that sound.
        let _ = self.orders.try_send(order);
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        let _ = self.signals.send(Signal::Close);
    }
}

struct Player {
    synth: Synth,
    inbox: Receiver<Order>,
}

impl Player {
    fn follow_orders(&mut self) {
        loop {
            match self.inbox.try_recv() {
                Ok(Order::Ride(ride)) => self.synth.set_ride(ride),
                Ok(Order::Play(cue)) => self.synth.play(cue),
                Ok(Order::Volume(volume)) => self.synth.set_volume(volume),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => return self.synth.set_volume(0.0),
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
