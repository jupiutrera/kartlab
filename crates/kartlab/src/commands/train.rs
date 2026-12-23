//! `kartlab train`: train the driver with the options of a YAML file.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::Args;
use kart_train::config::TrainConfig;
use kart_train::system::default_threads;
use kart_train::train::{self, train};
use kartlab::paths::Paths;
use kartlab::play::training::hold_lock;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[derive(Args)]
pub struct Options {
    /// Fichero YAML de configs/
    config: PathBuf,
    /// Nombre del run (por defecto, el de la configuración)
    #[arg(long)]
    name: Option<String>,
    /// Pasos totales (sustituye a total_steps)
    #[arg(long)]
    steps: Option<u64>,
    /// Semilla (sustituye a seed)
    #[arg(long)]
    seed: Option<u64>,
    /// Carpeta de los runs (por defecto, la de KART LAB)
    #[arg(long)]
    runs_dir: Option<PathBuf>,
    /// Hilos de cálculo (por defecto, la mitad de los del procesador)
    #[arg(long, default_value_t = default_threads(), value_parser = clap::value_parser!(u16).range(1..))]
    threads: u16,
    /// Si este fichero existe, se para guardando un checkpoint
    #[arg(long)]
    stop_file: Option<PathBuf>,
    /// Termina si se cierra la entrada estándar: para los entrenamientos que lanza el juego
    #[arg(long, hide = true)]
    die_with_parent: bool,
}

pub fn run(options: Options) -> Result<(), String> {
    if options.die_with_parent {
        // The system closes the pipe however the parent ends, also if it crashes.
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            std::process::exit(1);
        });
    }
    let mut config = TrainConfig::load(&options.config)?;
    config.name = options.name.unwrap_or(config.name);
    config.total_steps = options.steps.unwrap_or(config.total_steps);
    config.seed = options.seed.unwrap_or(config.seed);
    // The first Ctrl+C stops cleanly after the current batch; the second one, at once.
    ctrlc::set_handler(|| {
        if INTERRUPTED.swap(true, Ordering::Relaxed) {
            std::process::exit(130);
        }
    })
    .map_err(|error| format!("no se puede atender Ctrl+C: {error}"))?;
    // Says to the menu that this trainer is alive, for as long as it runs.
    let _lock = options
        .stop_file
        .as_deref()
        .map(hold_lock)
        .transpose()
        .map_err(|error| format!("no se puede bloquear el fichero de parada: {error}"))?;
    let runs = options.runs_dir;
    let runs = runs.unwrap_or_else(|| Paths::discover().runs());
    let run = train(
        &config,
        &train::Options {
            runs_dir: &runs,
            stop_file: options.stop_file.as_deref(),
            interrupted: &INTERRUPTED,
            threads: options.threads.into(),
            quiet: false,
        },
    )?;
    println!("Terminado: {}", run.root.display());
    Ok(())
}
