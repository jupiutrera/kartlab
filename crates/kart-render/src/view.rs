//! The game as seen by the player: the world, the camera that follows a kart and the HUD.
//!
//! Every mode that shows the 3D world (driving, races, watching the AI, videos) goes through a
//! [`GameView`]. A frame is [`GameView::update`], [`GameView::draw`], whatever the mode paints on
//! top, and [`GameView::finish`].

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

use kart_core::sensors::RaySensor;
use kart_core::track::Track;

use crate::camera::{Camera, CameraKind, CameraPose};
use crate::hud::{Hud, HudInfo};
use crate::palette::Variant;
use crate::scene::{Rays, WorldRenderer};
use crate::surface::Surface;
use crate::visual::KartVisual;

/// Under this many frames per second, the view goes to its light mode by itself.
const LIGHT_MODE_FPS: f64 = 50.0;
/// Frames the average is taken over.
const FPS_SAMPLES: usize = 120;
/// The rays shown are those of the AI: 11 over half a turn, up to 60 m.
const RAYS: (usize, f64, f64) = (11, PI, 60.0);

/// A blow shakes the picture this long (s) and at most this much (px).
const SHAKE_SECONDS: f64 = 0.15;
const SHAKE_PIXELS: f64 = 2.0;
/// How long a camera has been following a kart when it is settled, in frames of 1/60 s.
const SETTLE_FRAMES: u32 = 60;

pub struct GameView {
    pub world: WorldRenderer,
    pub hud: Hud,
    /// A blow shakes the camera. Some players get dizzy: it can be turned off.
    pub shakes: bool,
    /// Show the time of every part of the frame.
    pub diagnostics: bool,
    /// Go to the light mode if the computer cannot keep up.
    pub auto_light: bool,
    camera: CameraKind,
    cameras: [Camera; 3],
    /// Which kart the camera follows.
    followed: usize,
    /// How hard the last blow was (0 to 1) and how long ago (s).
    blow: Option<(f64, f64)>,
    /// When the view opened: the HUD slides in and the clouds start from there.
    opened: Option<f64>,
    fps: VecDeque<f64>,
    /// Milliseconds of each part, smoothed so that they can be read.
    timings: Vec<(&'static str, f64)>,
    sensor: RaySensor,
    /// Where on the centerline the kart with the rays was: the road goes over itself on a bridge.
    ray_hint: Option<usize>,
}

impl GameView {
    pub fn new(track: Arc<Track>, camera: CameraKind, variant: Variant) -> Self {
        let seed = track.decoration_seed;
        let (count, fov, range) = RAYS;
        Self {
            hud: Hud::new(&track),
            shakes: true,
            blow: None,
            diagnostics: false,
            auto_light: true,
            camera,
            cameras: CameraKind::ALL.map(Camera::new),
            followed: 0,
            opened: None,
            fps: VecDeque::with_capacity(FPS_SAMPLES),
            timings: Vec::new(),
            sensor: RaySensor::new(&track, count, fov, range),
            ray_hint: None,
            world: WorldRenderer::new(track, camera.lens(), variant, false, seed),
        }
    }

    pub fn track(&self) -> &Arc<Track> {
        self.world.track()
    }

    pub fn camera(&self) -> CameraKind {
        self.camera
    }

    pub fn set_camera(&mut self, camera: CameraKind) {
        self.camera = camera;
        self.cameras[camera as usize].reset();
        self.world.set_lens(camera.lens());
    }

    /// Put every camera on its kart at once, without easing, and forget what the karts were
    /// doing: after a restart.
    pub fn reset_cameras(&mut self) {
        self.cameras.iter_mut().for_each(Camera::reset);
        self.world.forget_effects();
        self.blow = None;
    }

    /// After [`Self::reset_cameras`] the camera moves back from the kart little by little. With a
    /// kart that is already on its way, put it in its place at once.
    pub fn settle(&mut self, kart: &KartVisual) {
        let track = self.world.track().clone();
        let camera = &mut self.cameras[self.camera as usize];
        let dt = 1.0 / 60.0;
        for ago in (1..=SETTLE_FRAMES).rev() {
            let mut kart = kart.kart;
            kart.x -= kart.vx * f64::from(ago) * dt;
            kart.y -= kart.vy * f64::from(ago) * dt;
            camera.update(&kart, dt, &track);
        }
    }

    /// The kart that the camera follows hits something at a point: sparks and a shake, by how
    /// hard (0 to 1).
    pub fn blow(&mut self, point: (f64, f64, f64), force: f64) {
        self.world.strike(point, force);
        self.blow = Some((force.clamp(0.0, 1.0), 0.0));
    }

    /// How far a blow turns the camera at this moment (rad).
    fn shake(&mut self, dt: f64) -> f64 {
        let Some((force, age)) = &mut self.blow else {
            return 0.0;
        };
        let left = 1.0 - *age / SHAKE_SECONDS;
        *age += dt;
        // From above the picture would turn around its middle instead of moving.
        if left <= 0.0 || !self.shakes || self.camera == CameraKind::Top {
            self.blow = None;
            return 0.0;
        }
        // From side to side every two steps of the simulation.
        let side = if (*age * 30.0) as i64 % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let pixels = side * left * SHAKE_PIXELS * (0.5 + 0.5 * *force);
        pixels / self.world.projection().focal
    }

    pub fn variant(&self) -> Variant {
        self.world.variant()
    }

    /// 30 frames per second are enough in the light mode.
    pub fn target_fps(&self) -> f64 {
        if self.world.light_mode() { 30.0 } else { 60.0 }
    }

    pub fn notify(&mut self, text: impl Into<String>, now: f64) {
        let now = self.since_opened(now);
        self.hud.notify(text, now);
    }

    /// Time since the view opened. The first question opens it.
    pub fn since_opened(&mut self, now: f64) -> f64 {
        now - *self.opened.get_or_insert(now)
    }

    /// Move the camera, the marks and the particles `dt` seconds. The camera follows
    /// `karts[focus]`.
    pub fn update(&mut self, karts: &[KartVisual], focus: usize, dt: f64) -> CameraPose {
        self.world.update_effects(karts, dt);
        self.followed = focus;
        let track = self.world.track().clone();
        let mut pose = self.cameras[self.camera as usize].update(&karts[focus].kart, dt, &track);
        pose.heading += self.shake(dt);
        pose
    }

    /// Show what the sensors of a kart measure, or stop showing it.
    pub fn show_rays(&mut self, kart: Option<&KartVisual>) {
        let Some(visual) = kart else {
            self.world.rays = None;
            self.ray_hint = None;
            return;
        };
        let kart = &visual.kart;
        let index = self
            .track()
            .locate_following(kart.x, kart.y, self.ray_hint)
            .index;
        self.ray_hint = Some(index);
        let mut lengths = vec![0.0; self.sensor.angles.len()];
        self.sensor
            .cast(kart.x, kart.y, kart.heading, index, &mut lengths);
        self.world.rays = Some(Rays {
            x: kart.x,
            y: kart.y,
            heading: kart.heading,
            angles: self.sensor.angles.clone(),
            lengths,
            range: self.sensor.max_range,
            ground: visual.ground,
        });
    }

    /// Paint the world and, with `info`, the HUD.
    pub fn draw(
        &mut self,
        canvas: &mut Surface,
        pose: &CameraPose,
        karts: &[KartVisual],
        info: Option<HudInfo>,
        dt: f64,
        now: f64,
    ) {
        let now = self.since_opened(now);
        let times = self.world.render(canvas, pose, karts, now);
        for (name, ms) in times.parts() {
            self.time(name, ms);
        }
        let start = Instant::now();
        self.hud.begin_frame();
        if let Some(info) = info {
            let info = HudInfo {
                followed: self.followed,
                camera: self.camera,
                variant: self.variant(),
                ..info
            };
            self.hud.draw(canvas, karts, &info, dt, now);
        }
        self.time("interfaz", start.elapsed().as_secs_f64() * 1000.0);
    }

    /// The last touch of a frame, once every panel is on it: the notice goes where none of them
    /// is. `fps` is what the window manages; `None` just after something held it up.
    pub fn finish(&mut self, canvas: &mut Surface, fps: Option<f64>, now: f64) {
        let since = self.since_opened(now);
        self.hud.draw_notice(canvas, since);
        if self.diagnostics {
            self.hud
                .draw_diagnostics(canvas, fps, &self.timings, self.world.light_mode());
        }
        match fps {
            Some(fps) => self.watch_fps(fps, now),
            None => self.forget_fps(),
        }
    }

    /// Add a part to the times that the diagnostics show.
    pub fn time(&mut self, name: &'static str, ms: f64) {
        match self.timings.iter_mut().find(|(known, _)| *known == name) {
            Some((_, smooth)) => *smooth = *smooth * 0.9 + ms * 0.1,
            None => self.timings.push((name, ms)),
        }
    }

    /// Stop showing a part that is no longer drawn.
    pub fn forget_time(&mut self, name: &str) {
        self.timings.retain(|(known, _)| *known != name);
    }

    pub fn timings(&self) -> &[(&'static str, f64)] {
        &self.timings
    }

    /// Forget how fast the last frames were: something that was not the view held them up.
    pub fn forget_fps(&mut self) {
        self.fps.clear();
    }

    fn watch_fps(&mut self, fps: f64, now: f64) {
        if self.fps.len() == FPS_SAMPLES {
            self.fps.pop_front();
        }
        self.fps.push_back(fps);
        let average = self.fps.iter().sum::<f64>() / self.fps.len() as f64;
        if self.auto_light
            && !self.world.light_mode()
            && self.fps.len() == FPS_SAMPLES
            && average < LIGHT_MODE_FPS
        {
            self.world.set_light_mode(true);
            self.notify("Modo ligero: Sí (30 fps)", now);
        }
    }
}
