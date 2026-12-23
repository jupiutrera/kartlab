//! `kartlab track`: validate and export track files.

use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use kart_core::trackcheck::{Analysis, analyze};
use kart_core::trackfile::TrackSpec;
use kart_core::tracksets::{SHOWCASE, is_eval_seed};

#[derive(Subcommand)]
pub enum Command {
    /// Comprueba uno o varios ficheros de circuito
    Validate {
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Guarda un circuito existente como fichero editable
    Export {
        #[command(flatten)]
        source: Source,
        /// Fichero .json de salida
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Args)]
#[group(required = true, multiple = false)]
pub struct Source {
    /// Semilla de entrenamiento del generador
    #[arg(long)]
    seed: Option<u64>,
    /// Circuito de escaparate: harbor, canyon o plateau
    #[arg(long)]
    showcase: Option<String>,
}

pub fn run(command: Command) -> Result<(), String> {
    match command {
        Command::Validate { files } => validate(&files),
        Command::Export { source, out } => export(&source, &out),
    }
}

/// Print a verdict per file. Fails if any file is not valid.
fn validate(files: &[PathBuf]) -> Result<(), String> {
    let mut failures = Vec::new();
    for path in files {
        let spec = match TrackSpec::load(path) {
            Ok(spec) => spec,
            Err(error) => {
                failures.push(error.to_string());
                continue;
            }
        };
        let analysis = analyze(&spec, true);
        if analysis.is_valid() {
            println!("OK {}: {}", path.display(), summary(&spec, &analysis));
        } else {
            failures.push(format!(
                "{}: «{}» no es válido{}",
                path.display(),
                spec.name,
                reasons(&analysis)
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\nERROR "))
    }
}

fn reasons(analysis: &Analysis) -> String {
    let line = |problem: &kart_core::trackcheck::Problem| format!("\n  - {}", problem.message);
    analysis.problems.iter().map(line).collect()
}

fn summary(spec: &TrackSpec, analysis: &Analysis) -> String {
    let metres = |value: Option<f64>, digits: usize| {
        format!("{:.digits$} m", value.unwrap_or_default()).replace('.', ",")
    };
    let mut text = format!(
        "«{}», {}, anchura {} m, radio mínimo {}, hierba mínima {}",
        spec.name,
        metres(analysis.length, 0),
        spec.width.to_string().replace('.', ","),
        metres(analysis.min_radius, 1),
        metres(analysis.gap, 1),
    );
    let bridges = usize::from(spec.bridge.is_some());
    match analysis.crossings - bridges {
        0 => {}
        1 => text += ", 1 cruce a nivel",
        flat => text += &format!(", {flat} cruces a nivel"),
    }
    if bridges > 0 {
        text += ", 1 puente con túnel";
    }
    text
}

fn export(source: &Source, out: &Path) -> Result<(), String> {
    let spec = match (source.seed, &source.showcase) {
        (Some(seed), _) if is_eval_seed(seed) => {
            return Err(format!("la semilla {seed} está reservada para evaluación"));
        }
        (Some(seed), _) => TrackSpec::from_seed(seed)?,
        (None, key) => {
            let key = key.as_deref().unwrap_or_default();
            TrackSpec::from_showcase(key).ok_or_else(|| {
                let keys: Vec<&str> = SHOWCASE.iter().map(|design| design.key).collect();
                format!("no existe el circuito «{key}». Usa {}", keys.join(", "))
            })?
        }
    };
    let analysis = analyze(&spec, true);
    if !analysis.is_valid() {
        return Err(format!("el circuito no es válido{}", reasons(&analysis)));
    }
    spec.save(out)
        .map_err(|error| format!("no se puede escribir {}: {error}", out.display()))?;
    println!("Guardado {}: {}", out.display(), summary(&spec, &analysis));
    Ok(())
}
