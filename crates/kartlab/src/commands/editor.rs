//! `kartlab editor`: draw a circuit with the mouse.

use std::path::PathBuf;

use clap::Args;
use kart_core::trackfile::TrackSpec;
use kartlab::app::Activity;
use kartlab::editor::{EditorApp, EditorOptions, TryOut, new_track};
use kartlab::paths::Paths;
use kartlab::screens::drive::{DriveOptions, DriveScreen};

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
    let root = paths.root.clone();
    // F5 drives the design on top of the editor.
    let try_out: TryOut = Box::new(move |_, track| -> Box<dyn Activity> {
        Box::new(DriveScreen::new(&paths, DriveOptions::new(track)))
    });
    let editor = EditorApp::new(
        spec,
        options.track,
        EditorOptions {
            new,
            root,
            try_out: Some(try_out),
        },
    );
    show(Box::new(editor), &options.window)
}
