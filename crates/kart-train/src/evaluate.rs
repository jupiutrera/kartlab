//! How well a policy drives: some laps from the start line of each track, without exploring.

use std::cmp::Ordering;
use std::sync::Arc;

use kart_core::env::{EnvConfig, KartEnv};
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use rayon::prelude::*;
use serde::Serialize;

use crate::network::Activations;
use crate::policy::Policy;
use crate::rollout::moments;

/// The time limit is the laps at this average speed (m/s).
const MIN_AVERAGE_SPEED: f64 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Laps,
    OffTrack,
    Stuck,
    Time,
}

impl End {
    pub fn label(self) -> &'static str {
        match self {
            Self::Laps => "vueltas",
            Self::OffTrack => "fuera",
            Self::Stuck => "parado",
            Self::Time => "tiempo",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrackResult {
    pub track: String,
    /// It completed every lap without leaving the track.
    pub success: bool,
    pub laps: u32,
    /// Fraction of the target distance driven.
    pub progress: f64,
    pub seconds: f64,
    pub lap_times: Vec<f64>,
    /// Fraction of the time spent drifting.
    pub drifting: f64,
    pub end: End,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvalResult {
    pub tracks: Vec<TrackResult>,
}

impl EvalResult {
    pub fn success_rate(&self) -> f64 {
        moments(self.tracks.iter().map(|t| f64::from(u8::from(t.success)))).0
    }

    pub fn progress_mean(&self) -> f64 {
        moments(self.tracks.iter().map(|t| t.progress)).0
    }

    pub fn lap_time_mean(&self) -> Option<f64> {
        let times = self.tracks.iter().flat_map(|t| t.lap_times.iter().copied());
        let mean = moments(times).0;
        mean.is_finite().then_some(mean)
    }

    pub fn drifting_mean(&self) -> f64 {
        moments(self.tracks.iter().map(|t| t.drifting)).0
    }

    /// Success rate first, then distance driven, then faster laps.
    pub fn is_better_than(&self, other: &Self) -> bool {
        let score = |result: &Self| {
            let lap = result.lap_time_mean().unwrap_or(f64::INFINITY);
            [result.success_rate(), result.progress_mean(), -lap]
        };
        score(self).partial_cmp(&score(other)) == Some(Ordering::Greater)
    }
}

/// The tracks that `names` mean, ready to evaluate on them as many times as needed.
pub fn eval_tracks(names: &[String]) -> Result<Vec<(String, Arc<Track>)>, String> {
    names
        .iter()
        .map(|name| Ok((name.clone(), resolve_track(name)?)))
        .collect()
}

pub fn evaluate(
    policy: &Policy,
    tracks: &[(String, Arc<Track>)],
    config: &EnvConfig,
    laps: u32,
) -> Result<EvalResult, String> {
    policy.check(config)?;
    let tracks = tracks
        .par_iter()
        .map(|(name, track)| drive(policy, name, track, config, laps))
        .collect::<Result<_, _>>()?;
    Ok(EvalResult { tracks })
}

fn drive(
    policy: &Policy,
    name: &str,
    track: &Arc<Track>,
    config: &EnvConfig,
    laps: u32,
) -> Result<TrackResult, String> {
    let target = f64::from(laps) * track.length;
    let config = EnvConfig {
        random_start: false,
        terminate_off_track: true,
        max_laps: Some(laps),
        max_seconds: target / MIN_AVERAGE_SPEED,
        ..config.clone()
    };
    let mut seen = vec![0.0; config.observation_len()];
    let mut env = KartEnv::new(config, Some(Arc::clone(track)), 0)?;
    let mut acts = Activations::default();
    let (mut steps, mut drifts) = (0_u32, 0_u32);
    let last = loop {
        env.observe(&mut seen);
        let step = env.step(policy.act(&seen, &mut acts));
        steps += 1;
        drifts += u32::from(env.drift.active);
        if step.terminated || step.truncated {
            break step;
        }
    };
    let racer = &env.racer;
    let end = if racer.laps() >= laps {
        End::Laps
    } else if last.off_track {
        End::OffTrack
    } else if last.stuck {
        End::Stuck
    } else {
        End::Time
    };
    Ok(TrackResult {
        track: name.to_owned(),
        success: end == End::Laps,
        laps: racer.laps(),
        progress: (racer.progress.distance / target).clamp(0.0, 1.0),
        seconds: racer.time,
        lap_times: racer.lap_times.clone(),
        drifting: f64::from(drifts) / f64::from(steps),
        end,
    })
}
