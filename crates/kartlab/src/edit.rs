//! `kartlab editor`: draw a circuit with the mouse.

use std::path::PathBuf;

use clap::Args;
use kart_core::trackfile::TrackSpec;
use kartlab::app::{Stage, WindowState, window};
use kartlab::editor::{EditorApp, EditorOptions, new_track};

#[derive(Args)]
pub struct Options {
    /// Circuito .json para editar
    #[arg(value_name = "CIRCUITO")]
    track: Option<PathBuf>,
    /// Empieza un circuito nuevo; con CIRCUITO, ese será el fichero (no puede existir)
    #[arg(long)]
    new: bool,
    /// Píxeles de ventana por píxel de juego (por defecto, los que quepan)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=16))]
    scale: Option<u32>,
    /// Pantalla completa
    #[arg(long)]
    fullscreen: bool,
    /// Sin ventana: dibuja N fotogramas y sale (para capturas y pruebas)
    #[arg(long, value_name = "N")]
    frames: Option<usize>,
    /// Guarda el último fotograma de --frames en este PNG
    #[arg(long, value_name = "PNG", requires = "frames")]
    screenshot: Option<PathBuf>,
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
    let editor = EditorApp::new(
        spec,
        options.track,
        EditorOptions {
            new,
            ..EditorOptions::default()
        },
    );
    let editor = Box::new(editor);
    let Some(frames) = options.frames else {
        let wishes = WindowState {
            scale: options.scale,
            fullscreen: options.fullscreen,
            ..WindowState::default()
        };
        return window::run(editor, wishes);
    };
    let mut stage = Stage::new(editor, false);
    stage.frames(frames);
    match options.screenshot {
        Some(path) => stage
            .canvas
            .save_png(&path)
            .map_err(|error| format!("No se pudo guardar {}: {error}", path.display())),
        None => Ok(()),
    }
}
