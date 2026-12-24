//! `kartlab editor`: draw a circuit with the mouse.

use std::path::PathBuf;

use clap::Args;
use kart_core::trackfile::TrackSpec;
use kartlab::editor::{EditorApp, EditorOptions, new_track};
use kartlab::paths::Paths;
use kartlab::play::rival;
use kartlab::screens::menu::editor_options;

use super::show::{WindowOptions, show};

#[derive(Args)]
pub struct Options {
    /// Circuito .json para editar
    #[arg(value_name = "CIRCUITO")]
    track: Option<PathBuf>,
    /// Empieza un circuito nuevo; con CIRCUITO, ese será el fichero (no puede existir)
    #[arg(long)]
    new: bool,
    #[command(flatten)]
    window: WindowOptions,
}

pub fn run(options: Options) -> Result<(), String> {
    let (spec, new) = match &options.track {
        Some(path) if !options.new => {
            let spec = TrackSpec::load(path)
                .map_err(|error| format!("No se pudo abrir el circuito:\n{error}"))?;
            (spec, false)
        }
        Some(path) if path.exists() => {
            return Err(format!(
                "{} ya existe: quita --new para editarlo (no se sobrescribe un circuito)",
                path.display()
            ));
        }
        _ => (new_track(), true),
    };
    let paths = Paths::discover();
    let program = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("kartlab"));
    let editor = EditorApp::new(
        spec,
        options.track,
        EditorOptions {
            new,
            ..editor_options(&paths, &program, rival::usual(&paths))
        },
    );
    show(Box::new(editor), &options.window)
}
