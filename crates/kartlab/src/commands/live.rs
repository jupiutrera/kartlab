//! `kartlab live`: watch a training while it runs.

use std::path::PathBuf;

use clap::{Args, ValueEnum};
use kart_core::trackfile::load_track_file;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kart_train::run::RunPaths;
use kartlab::paths::Paths;
use kartlab::play::choices;
use kartlab::screens::live::{LiveOptions, LiveScreen};

use super::drive::{View, variant};
use super::show::{WindowOptions, show};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Camera {
    Broadcast,
    Chase,
    Top,
}

#[derive(Args)]
pub struct Options {
    /// Carpeta del run (por defecto, el último)
    #[arg(long, value_name = "CARPETA")]
    run: Option<PathBuf>,
    /// Circuito (por defecto, el del entrenamiento o eval:1)
    #[arg(long)]
    track: Option<String>,
    /// Circuito en fichero JSON (sustituye a --track)
    #[arg(long, value_name = "JSON")]
    track_file: Option<PathBuf>,
    /// Versiones anteriores (0-3)
    #[arg(long, default_value_t = 2, allow_negative_numbers = true)]
    ghosts: i64,
    #[arg(long, value_enum, default_value = "3d")]
    view: View,
    /// Cámara 3D (por defecto, retransmisión: estable con modelos poco entrenados)
    #[arg(long, value_enum, default_value = "broadcast")]
    camera: Camera,
    #[arg(long, default_value = "day", value_parser = variant)]
    variant: Variant,
    /// Dibuja los sensores en el mundo (G)
    #[arg(long)]
    rays: bool,
    /// Abre el panel cerebro (B)
    #[arg(long)]
    brain: bool,
    #[command(flatten)]
    pub window: WindowOptions,
}

pub fn run(options: &Options) -> Result<(), String> {
    let run = match &options.run {
        Some(path) => choices::existing_run(path)?,
        None => RunPaths::latest(&Paths::discover().runs())
            .ok_or("No hay ninguna IA entrenada en runs/. Lanza antes kartlab train.")?,
    };
    let track = match (&options.track_file, &options.track) {
        (Some(path), _) => {
            Some(load_track_file(path).map_err(|error| format!("Circuito no válido:\n{error}"))?)
        }
        (None, Some(choice)) => Some(choices::track(choice)?),
        (None, None) => None,
    };
    let screen = LiveScreen::new(LiveOptions {
        track,
        ghosts: options.ghosts.clamp(0, 3) as usize,
        from_above: options.view == View::Topdown,
        camera: match options.camera {
            Camera::Broadcast => CameraKind::Broadcast,
            Camera::Chase => CameraKind::Chase,
            Camera::Top => CameraKind::Top,
        },
        variant: options.variant,
        rays: options.rays,
        brain: options.brain,
        ..LiveOptions::new(run)
    })?;
    show(Box::new(screen), &options.window)
}
