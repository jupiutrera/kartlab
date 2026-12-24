//! `kartlab render-bench`: milliseconds of each part of a frame, without a window.
//!
//! One kart and three ghosts drive with the autopilot while each camera draws the canvas, which
//! is then magnified as the window does it. The copy to a real window is not included (F3 in
//! the game shows the live numbers).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::Args;
use kart_core::autopilot::Autopilot;
use kart_core::drift::DriftState;
use kart_core::kart::{DT, KartParams};
use kart_core::race::{Racer, Start};
use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::palette::Variant;
use kart_render::surface::Surface;
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W};
use kartlab::app::window::present;
use kartlab::play::choices;

/// The window sizes the magnification is measured for.
const WINDOWS: [(u32, u32); 2] = [(1280, 720), (1920, 1080)];
/// Frames drawn before measuring, so that the sprites are in their caches.
const WARM_UP: usize = 120;

#[derive(Args)]
pub struct Options {
    /// Circuito: harbor, canyon, plateau, eval:N o semilla
    #[arg(long, default_value = "harbor")]
    track: String,
    /// Circuito en fichero JSON (sustituye a --track)
    #[arg(long)]
    track_file: Option<PathBuf>,
    /// Metro donde empiezan los karts
    #[arg(long, default_value_t = 0.0, value_name = "S")]
    at: f64,
    /// Fotogramas que se miden
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u32).range(1..))]
    frames: u32,
    /// Modo ligero
    #[arg(long)]
    light: bool,
    /// El kart principal hace derrape y turbo en bucle
    #[arg(long)]
    drift: bool,
}

pub fn run(options: &Options) -> Result<(), String> {
    let choice = options
        .track_file
        .as_ref()
        .map_or_else(|| options.track.clone(), |file| file.display().to_string());
    let track = choices::track(&choice)?;
    println!(
        "Lienzo de {CANVAS_W}x{CANVAS_H}, {} fotogramas por cámara",
        options.frames
    );
    println!("{:>12}  media    p99  partes (ms)", "cámara");
    let mut canvas = Surface::new(CANVAS_W, CANVAS_H);
    for (name, camera) in [
        ("persecución", CameraKind::Chase),
        ("retransmisión", CameraKind::Broadcast),
        ("cenital", CameraKind::Top),
    ] {
        let (parts, mut totals) = measure(options, &track, camera, &mut canvas);
        let detail: Vec<String> = parts
            .iter()
            .map(|(part, ms)| format!("{part} {:.2}", ms / totals.len() as f64))
            .collect();
        let mean = totals.iter().sum::<f64>() / totals.len() as f64;
        totals.sort_by(f64::total_cmp);
        let p99 = percentile(&totals, 0.99);
        println!("{name:>12} {mean:6.2} {p99:6.2}  {}", detail.join("  "));
    }
    // The magnification costs the same whatever the picture.
    for (width, height) in WINDOWS {
        let mut out = vec![0; (width * height) as usize];
        let start = Instant::now();
        for _ in 0..options.frames {
            present(&canvas, &mut out, width, height);
            std::hint::black_box(&mut out);
        }
        let mean = start.elapsed().as_secs_f64() * 1000.0 / f64::from(options.frames);
        println!("Escalado a {width}x{height}: {mean:.2}");
    }
    Ok(())
}

/// The milliseconds of every part, added up, and of every whole frame.
fn measure(
    options: &Options,
    track: &Arc<Track>,
    camera: CameraKind,
    canvas: &mut Surface,
) -> (Vec<(&'static str, f64)>, Vec<f64>) {
    let mut view = GameView::new(track.clone(), camera, Variant::Day);
    view.world.set_light_mode(options.light);
    let mut racers: Vec<Racer> = (0..4)
        .map(|k| {
            let start = Start {
                s: options.at - 10.0 * f64::from(k),
                ..Start::default()
            };
            Racer::new(track.clone(), start)
        })
        .collect();
    let pilot = Autopilot::new(track, &KartParams::default());
    let mut trails: [Vec<(f64, f64)>; 4] = Default::default();
    let mut drift = DriftState::default();
    let mut parts: Vec<(&'static str, f64)> = Vec::new();
    let mut totals = Vec::new();
    for frame in 0..WARM_UP + options.frames as usize {
        for (racer, trail) in racers.iter_mut().zip(&mut trails) {
            let (steer, throttle) = pilot.act(racer);
            racer.step(steer, throttle);
            if frame.is_multiple_of(6) {
                trail.truncate(13);
                trail.insert(0, (racer.kart.x, racer.kart.y));
            }
        }
        let mut karts: Vec<KartVisual> = racers
            .iter()
            .zip(&trails)
            .enumerate()
            .map(|(k, (racer, trail))| KartVisual {
                kart: racer.kart,
                ramp: k,
                label: (k > 0).then(|| format!("{}k pasos", k * 100)),
                ghost: k > 0,
                on_grass: racer.on_grass(),
                throttle: 1.0,
                trail: trail.clone(),
                ground: racer.level_z(),
                ..KartVisual::default()
            })
            .collect();
        if options.drift {
            stage_drift(&mut drift, frame);
            karts[0].drift = Some(drift);
        }
        let start = Instant::now();
        let pose = view.update(&karts, 0, DT);
        let effects = start.elapsed().as_secs_f64() * 1000.0;
        let now = frame as f64 * DT;
        let times = view.world.render(canvas, &pose, &karts, now);
        let interface = Instant::now();
        let racer = &racers[0];
        let info = HudInfo {
            laps: i64::from(racer.laps()),
            lap_time: racer.lap_time(),
            best_lap: racer.best_lap(),
            speed: racer.speed(),
            camera,
            ..HudInfo::default()
        };
        view.hud.begin_frame();
        view.hud.draw(canvas, &karts, &info, DT, now);
        let interface = interface.elapsed().as_secs_f64() * 1000.0;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if frame < WARM_UP {
            continue;
        }
        totals.push(elapsed);
        let measured = [("efectos", effects)]
            .into_iter()
            .chain(times.parts())
            .chain([("interfaz", interface)]);
        for (name, ms) in measured {
            match parts.iter_mut().find(|(known, _)| *known == name) {
                Some((_, sum)) => *sum += ms,
                None => parts.push((name, ms)),
            }
        }
    }
    (parts, totals)
}

/// A 2 s sweep followed by a 1 s push, over and over, to exercise the pictures of a drift.
fn stage_drift(drift: &mut DriftState, frame: usize) {
    let phase = frame % 180;
    if phase < 120 {
        drift.active = true;
        drift.direction = 1.0;
        drift.time = phase as f64 / 60.0;
        drift.push_left = 0.0;
    } else {
        if drift.active {
            drift.push_id += 1;
            drift.push_speed = 6.0;
            drift.push_total = 1.3;
        }
        drift.active = false;
        drift.push_left = (1.3 - (phase - 120) as f64 / 60.0).max(0.01);
    }
}

/// The value under which `share` of the sorted `values` are, between two of them if need be.
fn percentile(values: &[f64], share: f64) -> f64 {
    let at = share * (values.len() - 1) as f64;
    let low = at.floor() as usize;
    let high = at.ceil() as usize;
    values[low] + (values[high] - values[low]) * (at - at.floor())
}
