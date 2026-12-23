//! `kartlab learn`: the AI learns one circuit while you watch.

use clap::Args;
use kartlab::paths::Paths;
use kartlab::play::pilots::{Circuit, TOTAL_STEPS};
use kartlab::screens::learn::{LearnOptions, LearnScreen};

use super::show::{WindowOptions, show};

#[derive(Args)]
pub struct Options {
    /// harbor, canyon, plateau, una semilla de entrenamiento o un circuito .json
    #[arg(value_name = "CIRCUITO")]
    track: String,
    /// Pasos de entrenamiento
    #[arg(long, default_value_t = TOTAL_STEPS, value_parser = clap::value_parser!(u64).range(1..))]
    steps: u64,
    /// Hilos del entrenador (por defecto, la mitad de los del procesador)
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    threads: Option<u16>,
    #[command(flatten)]
    window: WindowOptions,
}

pub fn run(options: &Options) -> Result<(), String> {
    let paths = Paths::discover();
    let circuit = Circuit::from_choice(&paths, &options.track)?;
    let mut wanted = LearnOptions::new(circuit);
    wanted.total_steps = options.steps;
    wanted.threads = options.threads;
    let screen = LearnScreen::new(&paths, wanted)?;
    show(Box::new(screen), &options.window)
}
