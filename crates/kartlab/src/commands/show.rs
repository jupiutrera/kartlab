//! What every subcommand with a window has in common: its options, and opening a screen in the
//! window or, for captures and checks, without one.

use std::path::PathBuf;

use clap::Args;
use kartlab::app::window::{self, Setup};
use kartlab::app::{Activity, Stage, WindowState};
use kartlab::paths::Paths;
use kartlab::play::settings::Settings;
use kartlab::sound::Sound;

#[derive(Args, Clone, Debug, Default)]
pub struct WindowOptions {
    /// Píxeles de ventana por píxel de juego (por defecto, los que quepan)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub scale: Option<u32>,
    /// Pantalla completa
    #[arg(long)]
    pub fullscreen: bool,
    /// Sin sonido
    #[arg(long)]
    pub mute: bool,
    /// Sin ventana: dibuja N fotogramas y sale (para capturas y pruebas)
    #[arg(long, value_name = "N")]
    pub frames: Option<usize>,
    /// Guarda el último fotograma de --frames en este PNG
    #[arg(long, value_name = "PNG", requires = "frames")]
    pub screenshot: Option<PathBuf>,
}

/// Show `activity` until it closes, or paint the frames asked for.
pub fn show(activity: Box<dyn Activity>, options: &WindowOptions) -> Result<(), String> {
    let Some(frames) = options.frames else {
        let wishes = WindowState {
            scale: options.scale,
            fullscreen: options.fullscreen,
            ..WindowState::default()
        };
        let paths = Paths::discover();
        let settings = Settings::load(&paths.settings());
        return window::run(
            activity,
            Setup {
                window: wishes,
                sound: Sound::open(
                    settings.sound && !options.mute,
                    settings.sound_volume,
                    settings.music_volume,
                ),
                captures: paths.captures(),
            },
        );
    };
    let mut stage = Stage::new(activity, false);
    stage.frames(frames);
    match &options.screenshot {
        Some(path) => stage
            .canvas
            .save_png(path)
            .map_err(|error| format!("No se pudo guardar {}: {error}", path.display())),
        None => Ok(()),
    }
}
