//! What the player picks by name (kart colour, track, run), with messages in Spanish.

use std::path::Path;
use std::sync::Arc;

use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::palette::{kart_ink, rgb};
use kart_train::run::RunPaths;

/// Names of the eight kart colours, in the order of the kart ramps of the palette.
pub const KART_COLOR_NAMES: [&str; 8] = [
    "Naranja", "Azul", "Morado", "Turquesa", "Rosa", "Amarillo", "Blanco", "Rojo",
];

/// Screen colour (`0x00RRGGBB`) of a kart ramp, for the top-down view and the menus.
pub fn kart_color(ramp: usize) -> u32 {
    rgb(kart_ink(ramp))
}

/// A kart colour by name (`azul`) or index (`1`).
pub fn parse_kart_color(text: &str) -> Result<usize, String> {
    let wanted = text.trim().to_lowercase();
    let by_name = KART_COLOR_NAMES
        .iter()
        .position(|name| name.to_lowercase() == wanted);
    by_name
        .or_else(|| {
            let digits = !wanted.is_empty() && wanted.bytes().all(|b| b.is_ascii_digit());
            let index = digits.then(|| wanted.parse().ok()).flatten()?;
            (index < KART_COLOR_NAMES.len()).then_some(index)
        })
        .ok_or_else(|| {
            format!(
                "Color de kart no válido: «{text}». Usa un nombre ({}) o un número de 0 a {}.",
                KART_COLOR_NAMES.join(", "),
                KART_COLOR_NAMES.len() - 1
            )
        })
}

/// `resolve_track`, saying plainly when a track file is not there.
pub fn track(choice: &str) -> Result<Arc<Track>, String> {
    if choice.to_lowercase().ends_with(".json") && !Path::new(choice).exists() {
        return Err(format!("El fichero de circuito «{choice}» no existe."));
    }
    resolve_track(choice)
}

/// A run folder that exists and has a configuration.
pub fn existing_run(path: &Path) -> Result<RunPaths, String> {
    let run = RunPaths {
        root: path.to_owned(),
    };
    if !path.is_dir() {
        return Err(format!("La carpeta {} no existe.", path.display()));
    }
    if !run.config().exists() {
        return Err(format!(
            "{} no es una carpeta de entrenamiento: falta config.yaml",
            path.display()
        ));
    }
    Ok(run)
}
