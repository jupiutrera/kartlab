//! A training seen live: every new version drives as soon as it is saved.
//!
//! The screen only reads the run folder, which the trainer writes with atomic renames: leaving
//! it never affects a training, and once it ends the last version keeps driving. A new version
//! enters at the end of a lap, or when the kart is restarted after getting stuck.

use std::collections::VecDeque;
use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::palette::{Variant, kart_ink, rgb};
use kart_render::rect::Rect;
use kart_render::sparks::push_ink;
use kart_render::surface::Surface;
use kart_render::topdown::{TopDownView, TopKart};
use kart_render::ui::{self, Icon, Text, ease_out, fmt_clock, fmt_count};
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W, font};
use kart_train::config::TrainConfig;
use kart_train::run::RunPaths;

use crate::app::{Activity, Context, Event, Key, Stepper};
use crate::panels::brain::{BrainPanel, Side};
use crate::panels::chart::{MetricsReader, RewardChart};
use crate::panels::overlays::{draw_help, help_plate, run_title};
use crate::play::choices::kart_color;
use crate::play::drivers::{PolicyDriver, Version, format_steps};
use crate::play::runs::checkpoints;
use crate::sound::Music;

const TITLE: &str = "KART LAB: entrenamiento en directo";
const POLL_SECONDS: f64 = 1.0;
const METRICS_POLL_SECONDS: f64 = 2.0;
const NOTICE_SECONDS: f64 = 3.0;
/// The side panel of the view from above, in canvas pixels.
const PANEL_W: i32 = 96;
/// The map of the view from above.
const MAP: Rect = Rect::new(0, 0, CANVAS_W - PANEL_W, CANVAS_H);
/// The reward chart over the 3D view and in the side panel.
const CHART_3D: RewardChart = RewardChart {
    size: (88, 40),
    log_x: false,
};
/// Tallest and shortest chart of the side panel: it takes what the texts leave.
const PANEL_CHART_H: (i32, i32) = (54, 30);
/// Below this average the view from above drops to 30 frames per second.
const LIGHT_MODE_FPS: f64 = 50.0;
const FPS_SAMPLES: usize = 120;
const HELP: [(&str, &str); 10] = [
    ("Esc", "volver"),
    ("T", "vista cenital"),
    ("C", "cámara"),
    ("V", "luz"),
    ("G", "rayos"),
    ("B", "panel cerebro"),
    ("F9", "sonido"),
    ("F11", "pantalla completa"),
    ("F12", "captura"),
    ("H", "ayuda"),
];
const HELP_LEFT: usize = 5;
const WAITING: &str = "Esperando la primera versión…";

#[derive(Clone, Debug)]
pub struct LiveOptions {
    pub run: RunPaths,
    /// `None`: the track of the training.
    pub track: Option<Arc<Track>>,
    /// Earlier versions that drive along.
    pub ghosts: usize,
    pub from_above: bool,
    pub camera: CameraKind,
    pub variant: Variant,
    pub rays: bool,
    pub brain: bool,
}

impl LiveOptions {
    pub fn new(run: RunPaths) -> Self {
        Self {
            run,
            track: None,
            ghosts: 2,
            from_above: false,
            camera: CameraKind::Broadcast,
            variant: Variant::Day,
            rays: false,
            brain: false,
        }
    }
}

/// Where a version label goes: centred above its kart, nudged so that it stays whole inside the
/// map, and stacked away from the labels already placed. Under the kart if there is no room
/// above it.
pub fn place_label(width: i32, kart: (f64, f64), bounds: Rect, placed: &[Rect]) -> Rect {
    let (x, y) = (
        kart.0.round_ties_even() as i32,
        kart.1.round_ties_even() as i32,
    );
    let mut rect = Rect::new(x - width / 2, y - 5 - 9, width, 9);
    let mut step = -rect.h;
    if rect.y < bounds.y + 1 {
        rect.y = y + 5; // at the top edge: below the kart instead
        step = rect.h;
    }
    let inner = bounds.inflated(-6, -2); // room for the outline of the letters
    let start = rect.clamped(&inner);
    let inside = |rect: &Rect| rect.clip(&inner) == *rect;
    for direction in [step, -step] {
        // Karts side by side: stack the labels, away from the edge.
        let mut rect = start;
        while placed.iter().any(|other| rect.overlaps(other)) && inside(&rect) {
            rect.y += direction;
        }
        if inside(&rect) {
            return rect;
        }
    }
    start // no room either way: overlap another label rather than leave the map
}

pub struct LiveScreen {
    options: LiveOptions,
    track: Arc<Track>,
    env: EnvConfig,
    game: Option<GameView>,
    above: Option<TopDownView>,
    current: Option<PolicyDriver>,
    /// Earlier versions, the oldest first.
    ghosts: VecDeque<PolicyDriver>,
    /// The version that enters at the end of the lap.
    pending: Option<Version>,
    /// Steps of the newest version loaded.
    loaded: Option<u64>,
    /// The toast of the view from above, and since when; `None` until a frame shows it.
    notice: Option<(String, Option<f64>)>,
    metrics: MetricsReader,
    /// Seconds until the folder and the metrics are read again.
    next_poll: f64,
    next_metrics: f64,
    from_above: bool,
    camera: CameraKind,
    variant: Variant,
    rays: bool,
    brain: bool,
    brain_panel: Option<BrainPanel>,
    show_help: bool,
    help: Option<Surface>,
    fps: VecDeque<f64>,
    slow: bool,
    stepper: Stepper,
    previous_title: Option<String>,
}

impl LiveScreen {
    /// An error is a run that cannot be shown, in words for the player.
    pub fn new(options: LiveOptions) -> Result<Self, String> {
        let config = TrainConfig::load(&options.run.config())?;
        let (env, choice) = config.env_config()?;
        let track = match &options.track {
            Some(track) => track.clone(),
            None => resolve_track(choice.as_deref().unwrap_or("eval:1"))?,
        };
        let mut screen = Self {
            metrics: MetricsReader::new(options.run.metrics()),
            from_above: options.from_above,
            camera: options.camera,
            variant: options.variant,
            rays: options.rays,
            brain: options.brain,
            track,
            env,
            game: None,
            above: None,
            current: None,
            ghosts: VecDeque::new(),
            pending: None,
            loaded: None,
            notice: None,
            next_poll: 0.0,
            next_metrics: 0.0,
            brain_panel: None,
            show_help: false,
            help: None,
            fps: VecDeque::with_capacity(FPS_SAMPLES),
            slow: false,
            stepper: Stepper::default(),
            previous_title: None,
            options,
        };
        screen.build_view();
        screen.preload_ghosts();
        screen.poll()?;
        Ok(screen)
    }

    pub fn track(&self) -> &Arc<Track> {
        &self.track
    }

    /// The version that drives now.
    pub fn current(&self) -> Option<&PolicyDriver> {
        self.current.as_ref()
    }

    /// The earlier versions that drive along, the oldest first.
    pub fn ghosts(&self) -> impl Iterator<Item = &PolicyDriver> {
        self.ghosts.iter()
    }

    /// The version waiting for the end of the lap.
    pub fn pending(&self) -> Option<&Version> {
        self.pending.as_ref()
    }

    pub fn game(&self) -> Option<&GameView> {
        self.game.as_ref()
    }

    pub fn brain_open(&self) -> bool {
        self.brain
    }

    pub fn from_above(&self) -> bool {
        self.from_above
    }

    fn build_view(&mut self) {
        if self.from_above {
            self.above
                .get_or_insert_with(|| TopDownView::new(&self.track, MAP.size()));
        } else if self.game.is_none() {
            self.game = Some(GameView::new(self.track.clone(), self.camera, self.variant));
        }
    }

    // -- versions ----------------------------------------------------------------------------

    fn load(&self, steps: u64) -> Result<Version, String> {
        let mut version = Version::load(&self.options.run.checkpoint(steps))?;
        version.steps = steps;
        Ok(version)
    }

    fn drive(&self, version: Version) -> Result<PolicyDriver, String> {
        PolicyDriver::new(version, self.track.clone(), &self.env)
    }

    /// Take the newest version there is, if it has not been taken yet. A file that cannot be
    /// read is tried again the next time.
    fn poll(&mut self) -> Result<(), String> {
        let Some(latest) = self.options.run.read_latest() else {
            return Ok(());
        };
        if self.loaded.is_some_and(|loaded| latest.steps <= loaded) {
            return Ok(());
        }
        let Ok(version) = self.load(latest.steps) else {
            return Ok(());
        };
        self.loaded = Some(latest.steps);
        if self.current.is_none() {
            self.install(version)?;
        } else {
            self.pending = Some(version);
        }
        Ok(())
    }

    /// Start with earlier versions as ghosts, about 1/30, 1/10 and 1/3 of the steps of the
    /// latest, so that the contrast shows from the start.
    fn preload_ghosts(&mut self) {
        let Some(latest) = self.options.run.read_latest() else {
            return;
        };
        let older: Vec<u64> = checkpoints(&self.options.run)
            .into_iter()
            .filter(|&steps| steps < latest.steps)
            .collect();
        if older.is_empty() {
            return;
        }
        let fractions = [1.0 / 30.0, 1.0 / 10.0, 1.0 / 3.0];
        let first = fractions.len().saturating_sub(self.options.ghosts);
        let mut picks = Vec::new();
        for fraction in &fractions[first..] {
            let target = (latest.steps as f64 * fraction).ln_1p();
            let distance = |steps: u64| ((steps as f64).ln_1p() - target).abs();
            let best = older
                .iter()
                .copied()
                .min_by(|&a, &b| distance(a).total_cmp(&distance(b)));
            if let Some(best) = best
                && !picks.contains(&best)
            {
                picks.push(best);
            }
        }
        picks.sort_unstable();
        for steps in picks {
            if let Ok(driver) = self.load(steps).and_then(|version| self.drive(version)) {
                self.demote(driver);
            }
        }
    }

    /// Make a driver a ghost: blue, purple or teal, one per earlier version.
    fn demote(&mut self, mut driver: PolicyDriver) {
        driver.ramp = 1 + self.ghosts.len() % 3;
        driver.set_tracking(false);
        self.ghosts.push_back(driver);
        if self.ghosts.len() > self.options.ghosts.max(1) {
            self.ghosts.pop_front();
        }
    }

    fn install(&mut self, version: Version) -> Result<(), String> {
        let text = format!("Nueva versión: {}", version.label());
        let driver = self.drive(version)?;
        if let Some(previous) = self.current.replace(driver)
            && self.options.ghosts > 0
        {
            self.demote(previous);
        }
        self.notice = Some((text, None));
        Ok(())
    }

    fn physics_step(&mut self) {
        if self.current.is_none() {
            return;
        }
        for ghost in &mut self.ghosts {
            ghost.step();
        }
        let event = self.current.as_mut().and_then(PolicyDriver::step);
        if event.is_some()
            && let Some(version) = self.pending.take()
            && let Err(problem) = self.install(version)
        {
            self.notice = Some((problem, None));
        }
    }

    // -- drawing -----------------------------------------------------------------------------

    /// What the run is doing: in a sentence, in a word, its icon and its colour.
    fn status(&self) -> (&'static str, &'static str, Icon, u8) {
        if self.current.is_none() {
            (WAITING, "ESPERANDO", Icon::Ring, ui::ORANGE)
        } else if self.options.run.summary().exists() {
            (
                "Entrenamiento terminado",
                "TERMINADO",
                Icon::Check,
                ui::GREEN,
            )
        } else {
            ("Entrenando", "ENTRENANDO", Icon::Play, ui::YELLOW)
        }
    }

    fn best_lap(&self) -> Option<f64> {
        self.ghosts
            .iter()
            .chain(&self.current)
            .filter_map(|driver| driver.best_lap)
            .reduce(f64::min)
    }

    fn draw_brain(
        &mut self,
        canvas: &mut Surface,
        area: Rect,
        (top, bottom): (i32, i32),
        now: f64,
    ) {
        let Some(current) = self.current.as_ref().filter(|_| self.brain) else {
            return;
        };
        let env = &self.env;
        let panel = self.brain_panel.get_or_insert_with(|| {
            let mut panel = BrainPanel::new(env.ray_count, env.ray_fov_deg, env.ray_range);
            panel.open(now);
            panel
        });
        let at = panel.position(area, Side::Left, top, bottom, now);
        let hud = self.game.as_mut().map(|game| &mut game.hud);
        panel.draw(canvas, hud, at, &current.brain());
    }

    fn draw_3d(&mut self, canvas: &mut Surface, ctx: &Context) {
        let Some(current) = &self.current else {
            canvas.fill(rgb(ui::NIGHT));
            Text::new(WAITING).ink(ui::ORANGE).center().draw(
                canvas,
                CANVAS_W / 2,
                CANVAS_H / 2 - 3,
            );
            return;
        };
        let karts: Vec<KartVisual> = self
            .ghosts
            .iter()
            .chain([current])
            .enumerate()
            .map(|(i, driver)| KartVisual {
                label: Some(driver.version.label()),
                ghost: i < self.ghosts.len(),
                ..driver.visual()
            })
            .collect();
        let racer = current.racer();
        let rows = self.metrics.rows();
        let mut extra = vec![
            run_title(&self.options.run.root),
            self.status().0.to_owned(),
        ];
        if let Some(last) = rows.last() {
            let value = |name| last.get(name).copied().unwrap_or(0.0);
            extra.push(format!(
                "{} pasos, {}",
                format_steps(value("steps") as u64),
                fmt_clock(Some(value("time_s")))
            ));
            let rate = value("steps_per_s").round_ties_even() as u64;
            extra.push(format!("{} pasos/s", fmt_count(rate)));
        }
        if let Some(pending) = &self.pending {
            extra.push(format!("Siguiente: {}", pending.label()));
        }
        extra.push("H: ayuda".to_owned());
        let info = HudInfo {
            laps: i64::from(racer.laps()),
            lap_time: racer.lap_time(),
            best_lap: self.best_lap(),
            speed: racer.speed(),
            push: current.drift().and_then(push_ink),
            label: format!("Versión {}", current.version.label()),
            extra,
            minimap: !self.brain, // the panel takes its corner
            ..HudInfo::default()
        };
        let marker = current.version.steps;
        let Some(mut game) = self.game.take() else {
            return;
        };
        let focus = karts.len() - 1;
        let pose = game.update(&karts, focus, ctx.dt);
        game.show_rays(self.rays.then(|| &karts[focus]));
        game.draw(canvas, &pose, &karts, Some(info), ctx.dt, ctx.now);
        let (w, h) = CHART_3D.size;
        let x = CANVAS_W - w - 4;
        // Half way down, or lower to leave some air under the panel of the version.
        let above = game.hud.reserved().iter();
        let above = above.filter(|panel| panel.right() > x && panel.y < CANVAS_H / 2);
        let y = above.map(|panel| panel.y + panel.h + 3).max().unwrap_or(0);
        let at = Rect::new(x, y.max((CANVAS_H - h) / 2), w, h);
        let at = game.hud.reserve(at);
        CHART_3D.draw(canvas, (at.x, at.y), self.metrics.rows(), Some(marker));
        self.game = Some(game);
        let whole = canvas.rect();
        // Under the lap panel.
        self.draw_brain(canvas, whole, (47, CANVAS_H - 3), ctx.now);
        self.draw_help(canvas);
        if let Some(game) = &mut self.game {
            game.finish(canvas, ctx.fps, ctx.now);
        }
    }

    fn draw_above(&mut self, canvas: &mut Surface, ctx: &Context) {
        let Some(view) = &mut self.above else {
            return;
        };
        let drivers: Vec<&PolicyDriver> = self.ghosts.iter().chain(&self.current).collect();
        let karts: Vec<TopKart> = drivers
            .iter()
            .map(|driver| TopKart {
                road: driver.racer().level_z(),
                ..TopKart::new(driver.racer().kart, kart_color(driver.ramp))
            })
            .collect();
        view.draw(canvas, &karts, (0.0, 0.0), false, &[]);
        let clip = canvas.set_clip(MAP);
        let mut placed = Vec::new();
        // The current version keeps its spot.
        for driver in drivers.iter().rev() {
            let racer = driver.racer();
            if view.hidden(&racer.kart, racer.level_z()) {
                continue; // in the tunnel: the view hides the kart, so its label goes too
            }
            let label = driver.version.label();
            let at = view.to_screen(racer.kart.x, racer.kart.y);
            let rect = place_label(ui::measure(&label), at, MAP, &placed);
            placed.push(rect);
            Text::new(&label)
                .ink(kart_ink(driver.ramp))
                .outline(ui::NIGHT)
                .draw(canvas, rect.x, rect.y + 2);
        }
        canvas.set_clip(clip);
        self.draw_brain(canvas, MAP, (3, CANVAS_H - 3), ctx.now);
        self.draw_panel(canvas);
        self.draw_help(canvas);
        self.draw_notice(canvas, ctx.now);
    }

    fn draw_help(&mut self, canvas: &mut Surface) {
        if self.show_help {
            let plate = self
                .help
                .get_or_insert_with(|| help_plate(&HELP, HELP_LEFT));
            draw_help(canvas, plate);
        }
    }

    /// The side panel of the view from above.
    fn draw_panel(&self, canvas: &mut Surface) {
        let panel = Rect::new(MAP.right(), 0, PANEL_W, CANVAS_H);
        ui::plate(canvas, panel, ui::SLATE);
        let (x, right) = (panel.x + 4, panel.right() - 4);
        let inner = right - x;
        let mut y = 4;
        let title = run_title(&self.options.run.root);
        for line in font::wrap(&title, inner, 1).iter().take(2) {
            ui::text(canvas, line, x, y, ui::TEXT);
            y += 9;
        }
        y += 1;
        let (_, word, icon, ink) = self.status();
        ui::icon(canvas, icon, x, y + 1, ink);
        ui::text(canvas, word, x + 8, y + 1, ink);
        y += 11;
        ui::hline(canvas, x, y - 2, inner, ui::NIGHT);
        ui::text(canvas, "CIRCUITO", x, y, ui::STONE_LIGHT);
        y += 9;
        for line in font::wrap_clip(&self.track.name, inner, 2, 1) {
            ui::text(canvas, &line, x, y, ui::TEXT);
            y += 9;
        }
        y += 2;
        let mut row = |y: &mut i32, label: &str, value: String, ink: u8| {
            ui::text(canvas, label, x, *y, ui::STONE_LIGHT);
            Text::new(&value).ink(ink).right().draw(canvas, right, *y);
            *y += 9;
        };
        let rows = self.metrics.rows();
        if let Some(last) = rows.last() {
            let value = |name| last.get(name).copied().unwrap_or(0.0);
            row(
                &mut y,
                "PASOS",
                format_steps(value("steps") as u64),
                ui::TEXT,
            );
            let time = ui::fmt_minutes(value("time_s"));
            row(&mut y, "TIEMPO", time, ui::TEXT);
            let rate = value("steps_per_s").round_ties_even() as u64;
            row(&mut y, "PASOS/S", fmt_count(rate), ui::TEXT);
        }
        y += 2;
        if let Some(current) = &self.current {
            let steps = format_steps(current.version.steps);
            row(&mut y, "VERSIÓN", steps, ui::ORANGE);
            let lap = fmt_clock(Some(current.racer().lap_time()));
            row(&mut y, "VUELTA", lap, ui::TEXT);
            let best = self.best_lap();
            let gold = if best.is_some() {
                ui::YELLOW
            } else {
                ui::STONE
            };
            row(&mut y, "MEJOR", fmt_clock(best), gold);
            if let Some(pending) = &self.pending {
                row(&mut y, "SIGUIENTE", format_steps(pending.steps), ui::TEXT);
            }
        }
        if self.slow {
            ui::icon(canvas, Icon::Warn, x, y + 1, ui::ORANGE);
            ui::text(canvas, "MODO LIGERO: SÍ", x + 8, y + 1, ui::ORANGE);
            y += 10;
        }
        let bottom = panel.bottom() - 4;
        let height = (bottom - y - 2).min(PANEL_CHART_H.0);
        if height >= PANEL_CHART_H.1 {
            let chart = RewardChart {
                size: (PANEL_W - 8, height),
                log_x: false,
            };
            let marker = self.current.as_ref().map(|current| current.version.steps);
            chart.draw(canvas, (x - 1, bottom - height), rows, marker);
        }
    }

    /// The toast: a plate that slides down from the top edge, stays, and slides back up.
    fn draw_notice(&mut self, canvas: &mut Surface, now: f64) {
        let Some((text, Some(since))) = &self.notice else {
            return;
        };
        let age = now - since;
        if age > NOTICE_SECONDS {
            self.notice = None;
            return;
        }
        let height = 13;
        let shown = ease_out(age / 0.4).min(ease_out((NOTICE_SECONDS - age) / 0.4));
        let slide = ((1.0 - shown) * -f64::from(height + 1)).round_ties_even() as i32;
        let width = ui::measure(text) + 10;
        let plate = Rect::new(MAP.center_x() - width / 2, 3 + slide, width, height);
        ui::plate(canvas, plate, ui::NAVY);
        Text::new(text)
            .ink(ui::YELLOW)
            .center()
            .draw(canvas, plate.center_x(), plate.y + 3);
    }

    fn key_down(&mut self, key: Key, ctx: &mut Context) {
        if self.show_help {
            if matches!(key, Key::Escape | Key::Char('h')) {
                self.show_help = false;
            }
            return;
        }
        match key {
            Key::Char('h') => self.show_help = true,
            Key::Escape => {
                if let Some(title) = self.previous_title.take() {
                    ctx.window.title = title;
                }
                ctx.close();
            }
            Key::Char('c') => {
                if let Some(game) = self.game.as_mut().filter(|_| !self.from_above) {
                    self.camera = self.camera.next();
                    game.set_camera(self.camera);
                }
            }
            Key::Char('v') => {
                if let Some(game) = &mut self.game {
                    self.variant = self.variant.next();
                    game.world.set_variant(self.variant);
                }
            }
            Key::Char('b') => {
                self.brain = !self.brain;
                if self.brain
                    && let Some(panel) = &mut self.brain_panel
                {
                    panel.open(ctx.now);
                }
            }
            Key::Char('g') => self.rays = !self.rays,
            Key::Char('t') => {
                self.from_above = !self.from_above;
                self.brain_panel = None; // it slides in again over the other view
                self.build_view();
            }
            _ => {}
        }
    }

    /// Read the folder and the metrics when they are due; without a player, every frame.
    fn read_run(&mut self, ctx: &Context) {
        self.next_poll -= ctx.dt;
        if self.next_poll <= 0.0 || !ctx.interactive {
            self.next_poll = POLL_SECONDS;
            if let Err(problem) = self.poll() {
                self.notice = Some((problem, None));
            }
        }
        self.next_metrics -= ctx.dt;
        if self.next_metrics <= 0.0 || !ctx.interactive {
            self.next_metrics = METRICS_POLL_SECONDS;
            self.metrics.refresh();
        }
    }

    /// The view from above goes to 30 frames per second if the computer cannot keep up: a
    /// steady 30 beats an irregular 60. The 3D view does it by itself.
    fn watch_fps(&mut self, fps: Option<f64>) {
        let Some(fps) = fps.filter(|_| self.from_above) else {
            return self.fps.clear();
        };
        if self.fps.len() == FPS_SAMPLES {
            self.fps.pop_front();
        }
        self.fps.push_back(fps);
        let average = self.fps.iter().sum::<f64>() / self.fps.len() as f64;
        self.slow |= self.fps.len() == FPS_SAMPLES && average < LIGHT_MODE_FPS;
    }
}

impl Activity for LiveScreen {
    fn opened(&mut self, ctx: &mut Context) {
        self.previous_title = Some(std::mem::replace(&mut ctx.window.title, TITLE.to_owned()));
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if let Event::KeyDown(key) = *event {
            self.key_down(key, ctx);
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        ctx.sound.music(Music::Calm);
        self.read_run(ctx);
        let steps = if ctx.interactive {
            self.stepper.steps(ctx.dt)
        } else {
            1
        };
        for _ in 0..steps {
            self.physics_step();
        }
        // V(s) is only computed for the current version, and only while the panel is open.
        if let Some(current) = &mut self.current {
            current.set_tracking(self.brain);
        }
        if let Some((text, since @ None)) = &mut self.notice {
            *since = Some(ctx.now);
            if let Some(game) = &mut self.game {
                game.notify(text.clone(), ctx.now);
            }
        }
        self.watch_fps(ctx.fps);
        if self.from_above {
            self.draw_above(canvas, ctx);
        } else {
            self.draw_3d(canvas, ctx);
        }
    }

    fn target_fps(&self) -> f64 {
        match &self.game {
            Some(game) if !self.from_above => game.target_fps(),
            _ if self.slow => 30.0,
            _ => 60.0,
        }
    }
}
