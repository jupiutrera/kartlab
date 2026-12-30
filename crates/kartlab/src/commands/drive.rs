//! `kartlab drive`: drive by hand.

use std::path::PathBuf;

use clap::{Args, ValueEnum};
use kart_core::timetrial::RecordStore;
use kart_core::trackfile::load_track_file;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kartlab::paths::Paths;
use kartlab::play::choices;
use kartlab::play::duel::{Duel, DuelOptions};
use kartlab::play::pilots::Circuit;
use kartlab::play::settings::Settings;
use kartlab::screens::drive::{DriveOptions, DriveScreen};

use super::show::{WindowOptions, show};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum View {
    #[value(name = "3d")]
    World,
    Topdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Camera {
    Chase,
    Broadcast,
    Top,
    Follow,
    Track,
}

#[derive(Args)]
pub struct Options {
    /// harbor, canyon, plateau, eval:N (1-20) o una semilla de entrenamiento
    #[arg(long, default_value = "harbor")]
    track: String,
    /// Circuito en fichero JSON (sustituye a --track)
    #[arg(long, value_name = "JSON")]
    track_file: Option<PathBuf>,
    /// Empieza con piloto automático
    #[arg(long)]
    autopilot: bool,
    /// 3d o cenital de depuración
    #[arg(long, value_enum, default_value = "3d")]
    view: View,
    /// 3D: chase, broadcast o top; cenital: follow o track
    #[arg(long, value_enum, default_value = "chase")]
    camera: Camera,
    #[arg(long, default_value = "day", value_parser = variant)]
    variant: Variant,
    /// Color de tu kart: Naranja, Azul, Morado, Turquesa, Rosa, Amarillo, Blanco, Rojo (o un
    /// número de 0 a 7)
    #[arg(long, default_value = "0", value_parser = choices::parse_kart_color)]
    color: usize,
    /// Contrarreloj: guarda tu mejor vuelta y la muestra como fantasma (tecla K)
    #[arg(long)]
    time_trial: bool,
    /// Duelo: la IA empieza sin saber el circuito y mejora en cada vuelta
    #[arg(long, conflicts_with = "time_trial")]
    duel: bool,
    /// Carpeta de los récords (por defecto, records/)
    #[arg(long, value_name = "CARPETA")]
    records_dir: Option<PathBuf>,
    /// Metro del circuito donde empieza el kart
    #[arg(
        long,
        value_name = "S",
        default_value_t = 0.0,
        allow_negative_numbers = true
    )]
    at: f64,
    /// Desplazamiento lateral inicial en metros (positivo a la izquierda)
    #[arg(
        long,
        value_name = "L",
        default_value_t = 0.0,
        allow_negative_numbers = true
    )]
    lateral: f64,
    /// Muestra los sensores
    #[arg(long)]
    rays: bool,
    /// Tiempos de cada parte
    #[arg(long)]
    diagnostics: bool,
    #[command(flatten)]
    pub window: WindowOptions,
}

pub fn variant(key: &str) -> Result<Variant, String> {
    Variant::from_key(key).ok_or_else(|| "usa day, sunset o night".to_owned())
}

pub fn run(options: &Options) -> Result<(), String> {
    let track = match &options.track_file {
        Some(path) => {
            load_track_file(path).map_err(|error| format!("Circuito no válido:\n{error}"))?
        }
        None => choices::track(&options.track)?,
    };
    let paths = Paths::discover();
    let settings = Settings::load(&paths.settings());
    let records = options
        .records_dir
        .clone()
        .unwrap_or_else(|| paths.records());
    let drive = DriveOptions {
        start: (options.at, options.lateral),
        kart_ramp: options.color,
        time_trial: options.time_trial,
        autopilot: options.autopilot,
        from_above: options.view == View::Topdown,
        camera: match options.camera {
            Camera::Broadcast => CameraKind::Broadcast,
            Camera::Top => CameraKind::Top,
            Camera::Chase | Camera::Follow | Camera::Track => CameraKind::Chase,
        },
        variant: options.variant,
        tempo: settings.tempo.factor(),
        shakes: settings.shake,
        keys: settings.keys,
        tips_done: settings.tips_done,
        ..DriveOptions::new(track)
    };
    let mut screen = if options.duel {
        let choice = match &options.track_file {
            Some(path) => path.to_string_lossy().into_owned(),
            None => options.track.clone(),
        };
        let circuit = Circuit::from_choice(&paths, &choice)?;
        let program = std::env::current_exe().map_err(|error| error.to_string())?;
        let duel = Duel::start(&paths, &DuelOptions::new(circuit, program))?;
        DriveScreen::with_duel(&paths, drive, duel)
    } else {
        DriveScreen::with_store(&paths, RecordStore::new(records), drive)
    };
    screen.set_follow(options.camera != Camera::Track);
    screen.set_rays(options.rays);
    screen.set_diagnostics(options.diagnostics);
    show(Box::new(screen), &options.window)
}
