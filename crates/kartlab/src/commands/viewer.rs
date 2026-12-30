//! `kartlab viewer`: the exhibition viewer.

use std::path::PathBuf;

use clap::{Args, ValueEnum};
use kart_render::camera::CameraKind;
use kart_render::palette::{KART_RAMPS, Variant};
use kartlab::paths::Paths;
use kartlab::play::choices::{existing_run, track};
use kartlab::play::rival;
use kartlab::play::runs::checkpoints;
use kartlab::play::settings::Settings;
use kartlab::play::standings::{
    DEFAULT_LAPS, DEFAULT_RIVALS, DIFFICULTIES, MAX_RIVALS, RaceOptions,
};
use kartlab::play::versions::{built_in, latest_run_with_checkpoints};
use kartlab::screens::viewer::{Mode, ViewerOptions, ViewerScreen};

use super::show::{WindowOptions, show};

/// Laps of the race of versions unless asked otherwise.
const VERSION_LAPS: u32 = 2;

#[derive(Clone, Copy, ValueEnum)]
enum ModeName {
    Watch,
    Race,
    Progression,
    Vsai,
}

#[derive(Clone, Copy, ValueEnum)]
enum CameraName {
    Chase,
    Broadcast,
    Top,
}

#[derive(Clone, Copy, ValueEnum)]
enum VariantName {
    Day,
    Sunset,
    Night,
}

#[derive(Clone, Copy, ValueEnum)]
enum DifficultyName {
    Facil,
    Normal,
    Dificil,
    Campeon,
}

#[derive(Args)]
pub struct Options {
    /// Carpeta del run (por defecto, el último; en vsai, el mejor generalista)
    #[arg(long)]
    run: Option<PathBuf>,
    /// harbor, canyon, plateau, eval:N (1-20) o una semilla de entrenamiento
    #[arg(long, default_value = "harbor")]
    track: String,
    /// Circuito en fichero JSON (sustituye a --track)
    #[arg(long)]
    track_file: Option<PathBuf>,
    /// Empieza directamente en este modo, sin pantalla de título
    #[arg(long)]
    mode: Option<ModeName>,
    /// Cámara 3D (por defecto, cada modo elige la suya)
    #[arg(long)]
    camera: Option<CameraName>,
    /// Luz del día, del atardecer o de noche
    #[arg(long, default_value = "day")]
    variant: VariantName,
    /// Pasos de la versión inicial (modo watch)
    #[arg(long)]
    version: Option<u64>,
    /// Vueltas de la carrera (por defecto, 2; 3 contra la IA)
    #[arg(long)]
    laps: Option<u32>,
    /// Karts de la IA en el modo vsai
    #[arg(long, default_value_t = DEFAULT_RIVALS as u32,
          value_parser = clap::value_parser!(u32).range(1..=MAX_RIVALS as i64))]
    rivals: u32,
    /// Dificultad de la IA en el modo vsai
    #[arg(long, default_value = "normal")]
    difficulty: DifficultyName,
    /// En el modo vsai, sin colisiones entre karts
    #[arg(long)]
    no_collisions: bool,
    /// Color de tu kart en el modo vsai (0-7)
    #[arg(long, value_name = "N", default_value_t = 0,
          value_parser = clap::value_parser!(u32).range(0..KART_RAMPS.len() as i64))]
    color: u32,
    /// Muestra los sensores
    #[arg(long)]
    rays: bool,
    /// Abre el panel cerebro
    #[arg(long)]
    brain: bool,
    /// Tiempos de cada parte
    #[arg(long)]
    diagnostics: bool,
    #[command(flatten)]
    window: WindowOptions,
}

pub fn run(options: &Options) -> Result<(), String> {
    let mode = options.mode.map(|mode| match mode {
        ModeName::Watch => Mode::Watch,
        ModeName::Race => Mode::Race,
        ModeName::Progression => Mode::Progression,
        ModeName::Vsai => Mode::Versus,
    });
    let paths = Paths::discover();
    let settings = Settings::load(&paths.settings());
    let run = match &options.run {
        Some(path) => Some(existing_run(path)?),
        // The AI to race against is the best generalist, not the latest.
        None if mode == Some(Mode::Versus) => rival::usual(&paths),
        None => latest_run_with_checkpoints(&paths.runs()).or_else(|| built_in(&paths)),
    };
    let run =
        run.ok_or("No hay ninguna IA en runs/ ni en assets/ia/. Lanza antes kartlab train.")?;
    if checkpoints(&run).is_empty() {
        return Err(format!(
            "{} no tiene versiones guardadas",
            run.root.display()
        ));
    }
    let circuit = match &options.track_file {
        Some(path) => track(&path.to_string_lossy())?,
        None => track(&options.track)?,
    };
    let screen = ViewerScreen::new(ViewerOptions {
        run,
        track: circuit,
        mode,
        embedded: false,
        camera: options.camera.map(|camera| match camera {
            CameraName::Chase => CameraKind::Chase,
            CameraName::Broadcast => CameraKind::Broadcast,
            CameraName::Top => CameraKind::Top,
        }),
        variant: match options.variant {
            VariantName::Day => Variant::Day,
            VariantName::Sunset => Variant::Sunset,
            VariantName::Night => Variant::Night,
        },
        version: options.version,
        laps: options.laps.unwrap_or(VERSION_LAPS).max(1),
        versus: RaceOptions {
            laps: options.laps.unwrap_or(DEFAULT_LAPS).max(1),
            rivals: options.rivals as usize,
            // In the order they are listed.
            difficulty: DIFFICULTIES[options.difficulty as usize],
            collisions: !options.no_collisions,
            kart_ramp: options.color as usize,
        },
        rays: options.rays,
        brain: options.brain,
        diagnostics: options.diagnostics,
        tempo: settings.tempo.factor(),
        shakes: settings.shake,
        keys: settings.keys,
        tips_done: settings.tips_done,
        // A run asked for by name races on every circuit.
        pilots: options.run.is_none().then(|| paths.clone()),
        home: Some(paths),
        from_menu: false,
    })?;
    show(Box::new(screen), &options.window)
}
