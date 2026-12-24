//! `kartlab bench`: agent steps per second of the environment, on one thread.

use std::hint::black_box;
use std::time::Instant;

use clap::Args;
use kart_core::autopilot::Autopilot;
use kart_core::env::{EnvConfig, KartEnv};
use kart_core::kart::KartParams;
use kart_core::rng::Rng;
use kart_core::track::TrackParams;
use kart_core::tracksets::{resolve_track, train_track};

#[derive(Args)]
pub struct Options {
    /// Decisiones del agente en cada medida
    #[arg(long, default_value_t = 400_000)]
    steps: usize,
    /// Circuito del piloto automático: harbor, canyon, plateau, eval:1-20, una semilla o un .json
    #[arg(long, default_value = "eval:1")]
    track: String,
}

pub fn run(options: &Options) -> Result<(), String> {
    let track = resolve_track(&options.track)?;
    let pilot = Autopilot::new(&track, &KartParams::default());
    let env = KartEnv::new(EnvConfig::default(), Some(track), 0)?;
    let speed = steps_per_second(env, options.steps, |env| {
        let (steer, throttle) = pilot.act(&env.racer);
        [steer as f32, throttle as f32]
    })?;
    println!("Piloto automático, un circuito:       {speed:>9.0} pasos/s");

    let mut rng = Rng::new(1);
    let env = KartEnv::new(EnvConfig::default(), None, 0)?;
    let speed = steps_per_second(env, options.steps, |_| {
        [rng.uniform(-1.0, 1.0) as f32, rng.uniform(-1.0, 1.0) as f32]
    })?;
    println!("Al azar, circuito nuevo cada episodio: {speed:>8.0} pasos/s");

    let count = 200;
    let start = Instant::now();
    for seed in 0..count {
        black_box(train_track(seed, &TrackParams::default())?);
    }
    let each = start.elapsed().as_secs_f64() * 1000.0 / count as f64;
    println!("Generar un circuito:                  {each:>9.2} ms");
    Ok(())
}

fn steps_per_second(
    mut env: KartEnv,
    steps: usize,
    mut act: impl FnMut(&KartEnv) -> [f32; 2],
) -> Result<f64, String> {
    let mut seen = vec![0.0; env.config.observation_len()];
    let start = Instant::now();
    for _ in 0..steps {
        let action = act(&env);
        let result = env.step(&action);
        if result.terminated || result.truncated {
            env.reset(None)?;
        }
        env.observe(&mut seen);
        black_box(&seen);
    }
    Ok(steps as f64 / start.elapsed().as_secs_f64())
}
