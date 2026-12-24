//! Offline videos of a training run: progression, ghost race and demo on an unseen track.
//!
//! One physics step (1/60 s) is one frame, and the policy always answers the same, so the same
//! run and track give the same video, however long it takes to draw. The pictures are 320x180
//! canvases; [`VideoWriter`] turns them into 1920x1080 at exactly 60 fps.

pub mod ffmpeg;

use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::kart::DT;
use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::palette::Variant;
use kart_render::surface::Surface;
use kart_render::ui;
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W};
use kart_train::config::TrainConfig;
use kart_train::run::RunPaths;

pub use ffmpeg::{FFMPEG_VARIABLE, VideoWriter, find_ffmpeg};

use crate::panels::chart::{MetricsReader, RewardChart};
use crate::panels::overlays::{self, CARD_SECONDS, Standing, ease_in_out, version_name};
use crate::play::choices;
use crate::play::drivers::{Event, PolicyDriver, Version, format_steps};
use crate::play::runs::checkpoints;
use crate::play::versions::{PROGRESSION_TARGETS, load_best_version, pick_checkpoints};

pub const VIDEO_SIZE: (i32, i32) = (1920, 1080);
pub const FPS: u32 = 60;

/// Seconds from black at the start of a segment, and to black at its end.
const FADE_IN: f64 = 0.8;
const FADE_OUT: f64 = 0.5;
const COUNTDOWN_SECONDS: f64 = 3.0;
/// Race: how long the karts keep going after the winner's last lap (s).
const FINISH_SECONDS: f64 = 4.0;
/// Start grid: metres behind the line, per row, and off the centre.
const GRID_FIRST: f64 = 4.0;
const GRID_ROW: f64 = 7.0;
const GRID_SIDE: f64 = 2.4;
/// Progression: a version that gets stuck this many times has shown enough.
const MAX_RESTARTS: i32 = 2;
/// The last (best) version gets this many times the time limit, to finish a lap.
const FINAL_FACTOR: f64 = 2.0;
/// Demo: how long the results card stays up at the end (s).
const SUMMARY_SECONDS: f64 = 3.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The same track driven by versions of more and more steps, one after another.
    Progression,
    /// Every version at once, without collisions, from the same line.
    Race,
    /// The best version on a track it never saw while training.
    Demo,
}

/// What to record. `None` is the default of the kind of video.
#[derive(Clone, Debug)]
pub struct Request {
    pub kind: Kind,
    pub run: RunPaths,
    /// `harbor`, `canyon`, `plateau`, `eval:N`, a seed or a track file.
    pub track: Option<String>,
    /// Progression: most seconds per version. Race and demo: most seconds in all.
    pub seconds: Option<f64>,
    /// Race: laps of the best version. Demo: laps.
    pub laps: Option<u32>,
    pub camera: Option<CameraKind>,
    pub variant: Variant,
    /// The training steps of the versions shown (progression and race).
    pub targets: Vec<u64>,
}

impl Request {
    pub fn new(kind: Kind, run: RunPaths) -> Self {
        Self {
            kind,
            run,
            track: None,
            seconds: None,
            laps: None,
            camera: None,
            variant: Variant::Day,
            targets: PROGRESSION_TARGETS.to_vec(),
        }
    }

    pub fn track_choice(&self) -> &str {
        self.track.as_deref().unwrap_or(match self.kind {
            Kind::Demo => "eval:3",
            _ => "harbor",
        })
    }
}

/// Where the frames go.
type Sink<'a> = dyn FnMut(&Surface) -> Result<(), String> + 'a;

/// A video, loaded and ready to be drawn.
pub struct Production {
    request: Request,
    track: Arc<Track>,
    env: EnvConfig,
    /// The versions that will drive, fewest steps first.
    versions: Vec<Version>,
    /// Something the user should know before using the video.
    pub warning: Option<String>,
}

impl Production {
    /// Read the track and the models: everything that can fail before the first frame.
    pub fn load(request: Request) -> Result<Self, String> {
        let choice = request.track_choice().to_owned();
        let track = choices::track(&choice)?;
        let (env, trained_on) = TrainConfig::load(&request.run.config())?.env_config()?;
        let versions = if request.kind == Kind::Demo {
            vec![load_best_version(&request.run)?]
        } else {
            let available = checkpoints(&request.run);
            if available.is_empty() {
                return Err(format!(
                    "{} no tiene versiones guardadas",
                    request.run.root.display()
                ));
            }
            pick_checkpoints(&available, &request.targets)
                .into_iter()
                .map(|steps| Version::load(&request.run.checkpoint(steps)))
                .collect::<Result<_, _>>()?
        };
        let warning =
            (request.kind == Kind::Demo && trained_on.as_deref() == Some(&choice)).then(|| {
                format!(
                    "Aviso: el circuito '{choice}' es el del entrenamiento, \
                     no es un circuito inédito."
                )
            });
        Ok(Self {
            request,
            track,
            env,
            versions,
            warning,
        })
    }

    /// Draw every frame of the video, in order, into `sink`.
    pub fn draw(&self, sink: &mut dyn FnMut(&Surface) -> Result<(), String>) -> Result<(), String> {
        match self.request.kind {
            Kind::Progression => self.progression(sink),
            Kind::Race => self.race(sink),
            Kind::Demo => self.demo(sink),
        }
    }

    fn driver(&self, version: &Version) -> Result<PolicyDriver, String> {
        PolicyDriver::new(version.clone(), self.track.clone(), &self.env)
    }

    fn stage<'a, 'b>(&self, camera: CameraKind, sink: &'a mut Sink<'b>) -> Stage<'a, 'b> {
        Stage {
            track: self.track.clone(),
            camera: self.request.camera.unwrap_or(camera),
            variant: self.request.variant,
            game: None,
            canvas: Surface::new(CANVAS_W, CANVAS_H),
            scene_frame: 0,
            sink,
        }
    }

    // -- progression ------------------------------------------------------------------------

    /// Each segment lasts one lap or `seconds` (twice that for the final version). Bad versions
    /// keep rolling on the grass; the driver restarts them at the line after getting stuck, and
    /// the segment ends after the second restart.
    fn progression(&self, sink: &mut Sink) -> Result<(), String> {
        let max_seconds = self.request.seconds.unwrap_or(30.0);
        let mut metrics = MetricsReader::new(self.request.run.metrics());
        metrics.refresh();
        let chart = RewardChart {
            size: (92, 56),
            log_x: true,
        };
        let names: Vec<String> = self
            .versions
            .iter()
            .map(|v| format_steps(v.steps))
            .collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let name = self.track.name.as_str();
        let mut stage = self.stage(CameraKind::Broadcast, sink);
        let mut previous = 0.0;
        for (index, version) in self.versions.iter().enumerate() {
            stage.new_scene();
            let mut driver = self.driver(version)?;
            let factor = if index + 1 == self.versions.len() {
                FINAL_FACTOR
            } else {
                1.0
            };
            let max_frames = frames_of(max_seconds * factor);
            let mut end = None;
            let mut frame = 0;
            while end.is_none_or(|end| frame < end) {
                let event = driver.step();
                if end.is_none()
                    && (event == Some(Event::Lap)
                        || frame + 1 >= max_frames
                        || driver.restarts >= MAX_RESTARTS)
                {
                    end = Some(frame + frames_of(FADE_OUT));
                }
                let racer = driver.racer();
                let info = HudInfo {
                    laps: i64::from(racer.laps()),
                    lap_time: racer.lap_time(),
                    best_lap: driver.best_lap,
                    speed: racer.speed(),
                    label: if version.steps == 0 {
                        "Versión sin entrenar".to_owned()
                    } else {
                        format!("Versión {}", version.label())
                    },
                    extra: vec![
                        name.to_owned(),
                        format!("{} de {}", index + 1, self.versions.len()),
                    ],
                    // The counter, the card and the timeline say all of it.
                    label_panel: false,
                    ..HudInfo::default()
                };
                stage.world(&[driver.visual()], info);
                let steps = version.steps as f64;
                let shown = (previous + (steps - previous) * ease_in_out(seconds_of(frame) / 1.4))
                    .round_ties_even() as u64;
                let (game, canvas) = stage.parts();
                let hud = &mut game.hud;
                overlays::counter(canvas, hud, shown, "pasos de entrenamiento");
                overlays::chart_panel(canvas, hud, chart, metrics.rows(), Some(version.steps));
                overlays::timeline(canvas, hud, &names, index, 0);
                let title = if version.steps == 0 {
                    "Sin entrenar".to_owned()
                } else {
                    format!("Versión {}", version_name(version.steps))
                };
                let age = seconds_of(frame);
                overlays::card(canvas, hud, &title, &[name], age, CARD_SECONDS);
                stage.commit(fade(frame, end))?;
                frame += 1;
            }
            previous = version.steps as f64;
        }
        Ok(())
    }

    // -- ghost race -------------------------------------------------------------------------

    /// The best version is the solid kart the camera follows; the rest are ghosts. They start on
    /// a two-column grid with the best one at the back, so it has to overtake the rest.
    fn race(&self, sink: &mut Sink) -> Result<(), String> {
        let laps = self.request.laps.unwrap_or(2);
        let max_seconds = self.request.seconds.unwrap_or(240.0);
        // Best first: it takes the first colour.
        let mut racers = Vec::new();
        for (rank, version) in self.versions.iter().rev().enumerate() {
            let mut driver = self.driver(version)?;
            driver.ramp = rank;
            racers.push((driver, 0_u32));
        }
        for (slot, (driver, _)) in racers.iter_mut().rev().enumerate() {
            let side = if slot % 2 == 0 { -1.0 } else { 1.0 };
            driver.place(-GRID_FIRST - GRID_ROW * (slot / 2) as f64, side * GRID_SIDE);
        }
        let name = self.track.name.as_str();
        let laps_text = ui::plural(laps.into(), "vuelta", "vueltas");
        let start = frames_of(COUNTDOWN_SECONDS);
        let max_frames = start + frames_of(max_seconds);
        let mut stage = self.stage(CameraKind::Broadcast, sink);
        stage.new_scene();
        let mut end = None;
        let mut frame = 0;
        while end.is_none_or(|end| frame < end) {
            let racing = frame >= start;
            if racing {
                for (driver, done) in &mut racers {
                    if driver.step() == Some(Event::Lap) {
                        *done += 1;
                    }
                }
                if end.is_none() && (racers[0].1 >= laps || frame + 1 >= max_frames) {
                    end = Some(frame + frames_of(FINISH_SECONDS));
                }
            }
            let visuals: Vec<KartVisual> = racers
                .iter()
                .enumerate()
                .map(|(rank, (driver, _))| KartVisual {
                    // No labels under the countdown digit.
                    label: racing.then(|| short_label(driver.version.steps)),
                    ghost: rank != 0,
                    ..driver.visual()
                })
                .collect();
            let (best, done) = &racers[0];
            let info = HudInfo {
                laps: i64::from((*done).min(laps - 1)),
                lap_time: best.racer().lap_time(),
                best_lap: best.best_lap,
                speed: best.racer().speed(),
                label: "Carrera de versiones".to_owned(),
                extra: vec![name.to_owned(), laps_text.clone()],
                ..HudInfo::default()
            };
            stage.world(&visuals, info);

            let mut order: Vec<_> = racers.iter().collect();
            order.sort_by(|(a, _), (b, _)| {
                let distance = |driver: &PolicyDriver| driver.racer().progress.distance;
                distance(b).total_cmp(&distance(a))
            });
            let texts: Vec<(usize, String, String)> = order
                .iter()
                .map(|(driver, done)| {
                    let lap = format!("{}/{laps}", (done + 1).min(laps));
                    (driver.ramp, version_name(driver.version.steps), lap)
                })
                .collect();
            let rows: Vec<Standing> = texts
                .iter()
                .map(|(ramp, label, note)| Standing {
                    ramp: *ramp,
                    label,
                    note,
                })
                .collect();
            let (game, canvas) = stage.parts();
            let hud = &mut game.hud;
            overlays::standings(canvas, hud, &rows, (3, 3), None);
            overlays::countdown(canvas, hud, frame as i64, start as i64, FPS.into());
            if let Some(end) = end {
                let age = frame - (end - frames_of(FINISH_SECONDS));
                let title = format!("Ganador: {}", texts[0].1);
                let line = format!("{name}, {laps_text}");
                overlays::card(
                    canvas,
                    hud,
                    &title,
                    &[&line],
                    seconds_of(age),
                    FINISH_SECONDS,
                );
            }
            stage.commit(fade(frame, end))?;
            frame += 1;
        }
        Ok(())
    }

    // -- demo on an unseen track ------------------------------------------------------------

    fn demo(&self, sink: &mut Sink) -> Result<(), String> {
        let laps = self.request.laps.unwrap_or(3) as usize;
        let max_frames = frames_of(self.request.seconds.unwrap_or(300.0));
        let summary = frames_of(SUMMARY_SECONDS);
        let intro = CARD_SECONDS + 1.0;
        let version = &self.versions[0];
        let mut driver = self.driver(version)?;
        let name = self.track.name.as_str();
        let unseen = "Nunca visto en el entrenamiento";
        let mut lap_times: Vec<f64> = Vec::new();
        let mut stage = self.stage(CameraKind::Chase, sink);
        stage.new_scene();
        let mut end = None;
        let mut frame = 0;
        while end.is_none_or(|end| frame < end) {
            if driver.step() == Some(Event::Lap) {
                lap_times.extend(driver.racer().lap_times.last());
            }
            let finished = lap_times.len() >= laps;
            if end.is_none() && (finished || frame + 1 >= max_frames) {
                end = Some(frame + summary);
            }
            let racer = driver.racer();
            let info = HudInfo {
                laps: lap_times.len().min(laps - 1) as i64,
                // Frozen at the flag.
                lap_time: match lap_times.last() {
                    Some(&last) if finished => last,
                    _ => racer.lap_time(),
                },
                best_lap: driver.best_lap,
                speed: racer.speed(),
                label: format!("Versión {}", version_name(version.steps)),
                extra: vec![name.to_owned(), "Nunca visto".to_owned()],
                ..HudInfo::default()
            };
            stage.world(&[driver.visual()], info);
            let (game, canvas) = stage.parts();
            let hud = &mut game.hud;
            let age = seconds_of(frame);
            overlays::card(canvas, hud, "Circuito nuevo", &[name, unseen], age, intro);
            if let Some(end) = end {
                let age = seconds_of(frame - (end - summary));
                let title = format!(
                    "{} de {}",
                    lap_times.len(),
                    ui::plural(laps as u64, "vuelta", "vueltas")
                );
                let mut lines: Vec<String> = lap_times
                    .iter()
                    .enumerate()
                    .map(|(i, &time)| format!("Vuelta {}  {}", i + 1, ui::fmt_clock(Some(time))))
                    .collect();
                match lap_times.iter().copied().reduce(f64::min) {
                    Some(best) => {
                        lines.push(format!("Mejor vuelta  {}", ui::fmt_clock(Some(best))));
                    }
                    None => lines.push("Sin vueltas".to_owned()),
                }
                let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
                overlays::card(canvas, hud, &title, &lines, age, seconds_of(summary));
            }
            stage.commit(fade(frame, end))?;
            frame += 1;
        }
        Ok(())
    }
}

/// The canvas and the world of the segment being drawn.
struct Stage<'a, 'b> {
    track: Arc<Track>,
    camera: CameraKind,
    variant: Variant,
    game: Option<GameView>,
    canvas: Surface,
    /// Frames since the segment began: its clock (clouds, the entrance of the HUD).
    scene_frame: usize,
    sink: &'a mut Sink<'b>,
}

impl Stage<'_, '_> {
    /// A fresh world (clean road, camera and HUD entrance).
    fn new_scene(&mut self) {
        let mut game = GameView::new(self.track.clone(), self.camera, self.variant);
        game.auto_light = false;
        self.game = Some(game);
        self.scene_frame = 0;
    }

    fn parts(&mut self) -> (&mut GameView, &mut Surface) {
        let game = self.game.as_mut().expect("a scene has begun");
        (game, &mut self.canvas)
    }

    /// The world and the HUD, with the camera on the first kart.
    fn world(&mut self, karts: &[KartVisual], info: HudInfo) {
        let now = seconds_of(self.scene_frame);
        let (game, canvas) = self.parts();
        let pose = game.update(karts, 0, DT);
        game.draw(canvas, &pose, karts, Some(info), DT, now);
    }

    /// The finished frame goes out, `black` of the way to black.
    fn commit(&mut self, black: f64) -> Result<(), String> {
        let now = seconds_of(self.scene_frame);
        let (game, canvas) = self.parts();
        overlays::dim(canvas, black);
        game.finish(canvas, None, now);
        (self.sink)(&self.canvas)?;
        self.scene_frame += 1;
        Ok(())
    }
}

fn frames_of(seconds: f64) -> usize {
    (seconds * f64::from(FPS)).round_ties_even() as usize
}

fn seconds_of(frames: usize) -> f64 {
    frames as f64 / f64::from(FPS)
}

/// How black a frame of a segment that fades in and, once its `end` is known, out.
fn fade(frame: usize, end: Option<usize>) -> f64 {
    let fade_in = 1.0 - ease_in_out(frame as f64 / (FADE_IN * f64::from(FPS)));
    end.map_or(fade_in, |end| {
        let left = (end - frame) as f64 / (FADE_OUT * f64::from(FPS));
        fade_in.max(ease_in_out(1.0 - left))
    })
}

fn short_label(steps: u64) -> String {
    if steps == 0 {
        "0".to_owned()
    } else {
        format_steps(steps)
    }
}
