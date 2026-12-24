//! `kartlab evaluate`: how many of the reserved tracks a trained policy completes.

use std::path::{Path, PathBuf};

use clap::Args;
use kart_core::tracksets::EVAL_TRACKS;
use kart_train::config::TrainConfig;
use kart_train::evaluate::{TrackResult, eval_tracks, evaluate};
use kart_train::policy::SavedPolicy;
use kart_train::run::{RunPaths, write_yaml};
use kartlab::paths::Paths;
use serde::Serialize;

#[derive(Args)]
pub struct Options {
    /// Carpeta del run (por defecto, el último)
    #[arg(long)]
    run: Option<PathBuf>,
    /// Carpeta de los runs (por defecto, la de KART LAB)
    #[arg(long)]
    runs_dir: Option<PathBuf>,
    /// best, latest o el número de pasos de un checkpoint
    #[arg(long, default_value = "best")]
    checkpoint: String,
    /// Circuitos de evaluación
    #[arg(long, default_value_t = EVAL_TRACKS as u8, value_parser = clap::value_parser!(u8).range(1..=EVAL_TRACKS as i64))]
    tracks: u8,
    /// Circuito concreto: harbor, canyon, plateau, eval:1-20 o una semilla (se puede repetir)
    #[arg(long)]
    track: Vec<String>,
    /// Circuito en fichero JSON (se puede repetir); se valida antes de evaluar
    #[arg(long)]
    track_file: Vec<String>,
    /// Vueltas en cada circuito
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    laps: u32,
}

#[derive(Serialize)]
struct Report<'a> {
    model: &'a str,
    laps: u32,
    success_rate: f64,
    progress_mean: f64,
    lap_time_mean: Option<f64>,
    drifting_mean: f64,
    tracks: &'a [TrackResult],
}

pub fn run(options: &Options) -> Result<(), String> {
    let mut names = [&options.track[..], &options.track_file].concat();
    if names.is_empty() {
        names = (1..=options.tracks).map(|i| format!("eval:{i}")).collect();
    }
    // The policy never sees a track that fails validation: refuse before loading anything.
    let tracks = eval_tracks(&names)?;

    let run = match &options.run {
        Some(root) => RunPaths { root: root.clone() },
        None => {
            let runs = options.runs_dir.clone();
            let runs = runs.unwrap_or_else(|| Paths::discover().runs());
            RunPaths::latest(&runs)
                .ok_or_else(|| format!("no hay ningún run en {}", runs.display()))?
        }
    };
    let (env_config, _) = TrainConfig::load(&run.config())?.env_config()?;
    let path = model_path(&run, &options.checkpoint)?;
    if !path.exists() && path.with_extension("zip").exists() {
        return Err(format!(
            "{} es de la versión en Python. Conviértelo con scripts/convert_models.py \
             de la etiqueta python-final",
            path.with_extension("zip").display()
        ));
    }
    let saved = SavedPolicy::load(&path)?;
    let result = evaluate(&saved.policy, &tracks, &env_config, options.laps)?;

    println!(
        "{:>12} {:>6} {:>8} {:>7} {:>8} {:>10}  vueltas (s)",
        "circuito", "éxito", "vueltas", "avance", "derrape", "fin"
    );
    for track in &result.tracks {
        let laps: Vec<String> = track.lap_times.iter().map(|t| format!("{t:.1}")).collect();
        let name = Path::new(&track.track).file_stem().unwrap_or_default();
        println!(
            "{:>12} {:>6} {:>8} {:>5.0} % {:>6.0} % {:>10}  {}",
            name.to_string_lossy(),
            if track.success { "sí" } else { "no" },
            track.laps,
            track.progress * 100.0,
            track.drifting * 100.0,
            track.end.label(),
            laps.join(" ")
        );
    }
    println!(
        "\nÉxito: {:.0} % ({} vueltas sin salirse)",
        result.success_rate() * 100.0,
        options.laps
    );
    if let Some(lap) = result.lap_time_mean() {
        println!(
            "Vuelta media: {lap:.1} s, con un {:.0} % del tiempo derrapando",
            result.drifting_mean() * 100.0
        );
    }
    if !options.track_file.is_empty() {
        return Ok(()); // own tracks: the run's official result stays as it is
    }
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let out = run.root.join(format!("eval_{stem}.yaml"));
    let report = Report {
        model: &path.file_name().unwrap_or_default().to_string_lossy(),
        laps: options.laps,
        success_rate: result.success_rate(),
        progress_mean: result.progress_mean(),
        lap_time_mean: result.lap_time_mean(),
        drifting_mean: result.drifting_mean(),
        tracks: &result.tracks,
    };
    write_yaml(&out, &report)?;
    println!("Resultados en {}", out.display());
    Ok(())
}

fn model_path(run: &RunPaths, checkpoint: &str) -> Result<PathBuf, String> {
    match checkpoint {
        "best" => Ok(run.best_model()),
        "latest" => run
            .read_latest()
            .map(|latest| run.checkpoint(latest.steps))
            .ok_or_else(|| format!("{} no tiene checkpoints", run.root.display())),
        steps => steps
            .parse()
            .map(|steps| run.checkpoint(steps))
            .map_err(|_| format!("checkpoint «{steps}»: usa best, latest o un número de pasos")),
    }
}
