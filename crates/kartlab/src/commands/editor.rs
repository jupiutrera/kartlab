//! `kartlab editor`: draw a circuit with the mouse.

use std::path::PathBuf;

use clap::Args;
use kartlab::editor::{EditorApp, EditorOptions, files, new_track};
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
    let paths = Paths::discover();
    let program = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("kartlab"));
    let setup = editor_options(&paths, &program, rival::usual(&paths));
    let editor = match options.track {
        Some(file) if !options.new => EditorApp::open(&file, setup)
            .map_err(|error| format!("No se pudo abrir el circuito:\n{error}"))?,
        file => {
            if let Some(taken) = file.as_deref().and_then(files::taken) {
                return Err(format!(
                    "{} ya existe: quita --new para editarlo (no se sobrescribe un circuito)",
                    taken.display()
                ));
            }
            let setup = EditorOptions { new: true, ..setup };
            EditorApp::new(new_track(), file, setup)
        }
    };
    show(Box::new(editor), &options.window)
}
