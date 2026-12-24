//! `kartlab video`: 1080p videos at 60 fps of a training run.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Args, ValueEnum};
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kart_train::run::RunPaths;
use kart_train::system::lower_priority;
use kartlab::paths::Paths;
use kartlab::play::choices;
use kartlab::play::versions::built_in;
use kartlab::video::{
    FFMPEG_VARIABLE, FPS, Kind, Production, Request, VIDEO_SIZE, VideoWriter, find_ffmpeg,
};

#[derive(Args)]
pub struct Options {
    /// progression, race o demo
    #[arg(value_enum)]
    kind: KindName,
    /// Carpeta del run (por defecto, el último)
    #[arg(long)]
    run: Option<PathBuf>,
    /// Vídeo de salida (por defecto, videos/<tipo>.mp4)
    #[arg(long)]
    out: Option<PathBuf>,
    /// Circuito: harbor, canyon, plateau, eval:N, semilla o fichero .json (por defecto harbor;
    /// en demo, eval:3)
    #[arg(long)]
    track: Option<String>,
    /// progression: máximo por versión (30); race y demo: tope total
    #[arg(long)]
    seconds: Option<f64>,
    /// race: vueltas de la mejor (2); demo: vueltas (3)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    laps: Option<u32>,
    /// Cámara (por defecto retransmisión, y persecución en demo)
    #[arg(long, value_enum)]
    camera: Option<CameraName>,
    #[arg(long, value_enum, default_value_t = VariantName::Day)]
    variant: VariantName,
    /// Pasos de las versiones separados por comas (por defecto escala logarítmica:
    /// 0,10000,30000,100000,300000,1000000 y el final)
    #[arg(long, value_delimiter = ',')]
    steps: Option<Vec<u64>>,
    /// No bajar la prioridad del proceso
    #[arg(long)]
    normal_priority: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum KindName {
    Progression,
    Race,
    Demo,
}

#[derive(Clone, Copy, ValueEnum)]
enum CameraName {
    Broadcast,
    Chase,
    Top,
}

#[derive(Clone, Copy, ValueEnum)]
enum VariantName {
    Day,
    Sunset,
    Night,
}

pub fn run(options: &Options) -> Result<(), String> {
    let paths = Paths::discover();
    let kind = match options.kind {
        KindName::Progression => Kind::Progression,
        KindName::Race => Kind::Race,
        KindName::Demo => Kind::Demo,
    };
    let run = match &options.run {
        Some(path) => choices::existing_run(path)?,
        None => RunPaths::latest(&paths.runs())
            .or_else(|| built_in(&paths))
            .ok_or("No hay ningún run válido. Usa --run runs/<carpeta>.")?,
    };
    // Said before loading anything.
    let ffmpeg = find_ffmpeg(std::env::var_os(FFMPEG_VARIABLE).as_deref())?;
    let mut request = Request::new(kind, run);
    request.track.clone_from(&options.track);
    request.seconds = options.seconds;
    request.laps = options.laps;
    request.camera = options.camera.map(|camera| match camera {
        CameraName::Broadcast => CameraKind::Broadcast,
        CameraName::Chase => CameraKind::Chase,
        CameraName::Top => CameraKind::Top,
    });
    request.variant = match options.variant {
        VariantName::Day => Variant::Day,
        VariantName::Sunset => Variant::Sunset,
        VariantName::Night => Variant::Night,
    };
    if let Some(steps) = &options.steps {
        request.targets.clone_from(steps);
    }
    let out = options.out.clone().unwrap_or_else(|| {
        let name = match kind {
            Kind::Progression => "progression.mp4",
            Kind::Race => "race.mp4",
            Kind::Demo => "demo.mp4",
        };
        paths.videos().join(name)
    });
    let production = Production::load(request)?;
    if let Some(warning) = &production.warning {
        println!("{warning}");
    }
    if !options.normal_priority {
        lower_priority(); // ffmpeg inherits it: the machine stays usable while rendering
    }
    // Ctrl+C stops between two frames, so that no half-written file is left.
    let interrupted = Arc::new(AtomicBool::new(false));
    let flag = interrupted.clone();
    ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed))
        .map_err(|error| format!("no se puede atender Ctrl+C: {error}"))?;

    let started = Instant::now();
    let mut writer = VideoWriter::new(&ffmpeg, &out)?;
    production.draw(&mut |canvas| {
        if interrupted.load(Ordering::Relaxed) {
            return Err("interrumpido: no se ha guardado el vídeo".to_owned());
        }
        writer.write(canvas)?;
        let frames = writer.frames();
        if frames.is_multiple_of(u64::from(FPS) * 10) {
            let elapsed = started.elapsed().as_secs_f64();
            println!(
                "  {:6.0} s de vídeo, {elapsed:5.0} s de render ({:4.1} fotogramas/s)",
                frames as f64 / f64::from(FPS),
                frames as f64 / elapsed
            );
        }
        Ok(())
    })?;
    let frames = writer.frames();
    writer.finish()?;
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{}: {}x{}, {FPS} fps, {frames} fotogramas, {:.1} s",
        out.display(),
        VIDEO_SIZE.0,
        VIDEO_SIZE.1,
        frames as f64 / f64::from(FPS)
    );
    println!(
        "Render: {elapsed:.0} s ({:.1} fotogramas/s)",
        frames as f64 / elapsed
    );
    Ok(())
}
