//! Driving by hand: free, or against the clock and a ghost, in the 3D view or from above.

use std::collections::VecDeque;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::drift::DriftState;
use kart_core::kart::{DT, KartState};
use kart_core::race::{Racer, Start};
use kart_core::rng::Rng;
use kart_core::timetrial::{LapEvent, RecordStore, TimeTrial};
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{
    EVAL_TRACKS, eval_track, sample_train_seed, showcase_track, train_track,
};
use kart_render::bigtext::{AMBER, GOLD};
use kart_render::camera::CameraKind;
use kart_render::hud::{Hud, HudInfo, TrialHud, format_delta};
use kart_render::palette::{Variant, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::topdown::{TopDownView, TopKart};
use kart_render::ui::{self, Text, fmt_clock};
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W, font};

use crate::app::{Activity, Context, Event, Input, Key, Stepper};
use crate::panels::overlays::{HelpRow, build_help, dim, toggle_text};
use crate::panels::racehud::{self, Results};
use crate::paths::Paths;
use crate::play::Banner;
use crate::play::choices::kart_color;
use crate::play::session::{BANNER_SECONDS, COUNTDOWN_FRAMES, Row, State, TrialSession};

const TITLE: &str = "KART LAB: conducción libre";
/// The trail of the view from above: 4 s, a point every 3 physics steps.
const TRAIL_POINTS: usize = 80;
const TRAIL_EVERY: u64 = 3;
/// Smoothing of the camera that follows the kart from above (1/s)...
const CAMERA_RESPONSE: f64 = 4.0;
/// ...which aims this many seconds ahead of it.
const CAMERA_LEAD: f64 = 0.6;
/// The record's ghost is blue, or orange if the player picked blue.
const GHOST_RAMP: usize = 1;
/// No "Fantasma" tag on a ghost closer than this to the player (m).
const LABEL_MIN_GAP: f64 = 5.0;
/// The ghost in the view from above.
const GHOST_INK: u8 = 47;
/// How long a message stays in the view from above (s).
const MESSAGE_SECONDS: f64 = 4.0;
/// Usual height of the big lettering in the view from above, below its panels.
const SIGN_Y: i32 = 105;
const HELP: [(&str, &str); 19] = [
    ("Flechas/WASD", "conducir"),
    ("R", "reiniciar"),
    ("K", "contrarreloj"),
    ("F", "fantasma"),
    ("C", "cámara"),
    ("V", "luz"),
    ("T", "vista cenital"),
    ("G", "rayos"),
    ("P", "pausa"),
    ("Mayús", "derrape y turbo"),
    ("Tab", "piloto automático"),
    ("1 2 3", "Puerto, Cañón, Meseta"),
    ("E", "otra evaluación"),
    ("N", "circuito aleatorio"),
    ("L", "modo ligero"),
    ("F3", "diagnóstico"),
    ("F11", "pantalla completa"),
    ("H", "ayuda"),
    ("Esc", "volver"),
];
/// Rows of the left column of the help.
const HELP_LEFT: usize = 9;

#[derive(Clone, Debug)]
pub struct DriveOptions {
    pub track: Arc<Track>,
    /// Arc position and lateral offset where every restart puts the kart, on this track only.
    pub start: (f64, f64),
    pub kart_ramp: usize,
    /// Against the clock: the record, its ghost and laps that count.
    pub time_trial: bool,
    /// The time trial is a countdown and a fixed number of laps, not endless laps.
    pub race_format: bool,
    pub autopilot: bool,
    /// Start in the view from above instead of the 3D one.
    pub from_above: bool,
    pub camera: CameraKind,
    pub variant: Variant,
}

impl DriveOptions {
    pub fn new(track: Arc<Track>) -> Self {
        Self {
            track,
            start: (0.0, 0.0),
            kart_ramp: 0,
            time_trial: false,
            race_format: true,
            autopilot: false,
            from_above: false,
            camera: CameraKind::Chase,
            variant: Variant::Day,
        }
    }
}

/// Steering and throttle from the arrows or WASD (steering above zero turns left).
pub fn keyboard_controls(input: &Input) -> (f64, f64) {
    let held = |arrow, letter| f64::from(u8::from(input.any_down(&[arrow, Key::Char(letter)])));
    (
        held(Key::Left, 'a') - held(Key::Right, 'd'),
        held(Key::Up, 'w') - held(Key::Down, 's'),
    )
}

/// The view from above, with a HUD of its own that only keeps track of the panels.
struct Above {
    view: TopDownView,
    hud: Hud,
}

pub struct DriveScreen {
    options: DriveOptions,
    store: RecordStore,
    /// The track being driven: the chosen one, with the line of its record.
    track: Arc<Track>,
    start: (f64, f64),
    racer: Racer,
    autopilot: Autopilot,
    autopilot_on: bool,
    /// Steering and throttle of the last step.
    controls: (f64, f64),
    drift: DriftState,
    rng: Rng,
    eval_index: usize,
    time_trial: bool,
    trial: Option<TimeTrial>,
    session: Option<TrialSession>,
    from_above: bool,
    camera: CameraKind,
    /// From above: follow the kart, or show the whole track.
    follow: bool,
    variant: Variant,
    paused: bool,
    show_help: bool,
    show_rays: bool,
    show_ghost: bool,
    diagnostics: bool,
    game: Option<GameView>,
    above: Option<Above>,
    /// Where the camera from above looks.
    focus: (f64, f64),
    trail: VecDeque<(f64, f64)>,
    steps: u64,
    /// Where on the centerline the ghost was: the road goes over itself on a bridge.
    ghost_hint: Option<usize>,
    /// The ghost of the last frame.
    ghost: Option<KartVisual>,
    /// The last message and since when; `None` until a frame shows it.
    message: Option<(String, Option<f64>)>,
    stepper: Stepper,
    /// The loading notice is on screen: the 3D view is built on the next frame.
    loading: bool,
    /// The time since the last frame was spent building, not driving.
    built: bool,
    help: Option<Surface>,
    previous_title: Option<String>,
}

impl DriveScreen {
    /// Records are read from and written to `paths.records()`.
    pub fn new(paths: &Paths, options: DriveOptions) -> Self {
        Self::with_records(RecordStore::new(paths.records()), options)
    }

    pub fn with_records(store: RecordStore, options: DriveOptions) -> Self {
        let track = options.track.clone();
        let racer = Racer::new(track.clone(), Start::default());
        let autopilot = Autopilot::new(&track, &racer.params);
        let mut screen = Self {
            store,
            start: options.start,
            racer,
            autopilot,
            autopilot_on: options.autopilot,
            controls: (0.0, 0.0),
            drift: DriftState::default(),
            rng: Rng::new(0),
            eval_index: 0,
            time_trial: options.time_trial,
            trial: None,
            session: None,
            from_above: options.from_above,
            camera: options.camera,
            follow: true,
            variant: options.variant,
            paused: false,
            show_help: false,
            show_rays: false,
            show_ghost: true,
            diagnostics: false,
            game: None,
            above: None,
            focus: (0.0, 0.0),
            trail: VecDeque::with_capacity(TRAIL_POINTS),
            steps: 0,
            ghost_hint: None,
            ghost: None,
            message: None,
            stepper: Stepper::default(),
            loading: false,
            built: false,
            help: None,
            previous_title: None,
            track: track.clone(),
            options,
        };
        screen.load_track(track);
        screen
    }

    pub fn options(&self) -> &DriveOptions {
        &self.options
    }

    pub fn set_rays(&mut self, on: bool) {
        self.show_rays = on;
    }

    pub fn set_diagnostics(&mut self, on: bool) {
        self.diagnostics = on;
        if let Some(game) = &mut self.game {
            game.diagnostics = on;
        }
    }

    /// Seen from above, show the whole track instead of following the kart.
    pub fn set_follow(&mut self, follow: bool) {
        self.follow = follow;
    }

    pub fn follows(&self) -> bool {
        self.follow
    }

    pub fn track(&self) -> &Arc<Track> {
        &self.track
    }

    pub fn racer(&self) -> &Racer {
        &self.racer
    }

    pub fn controls(&self) -> (f64, f64) {
        self.controls
    }

    pub fn drift(&self) -> &DriftState {
        &self.drift
    }

    pub fn autopilot_on(&self) -> bool {
        self.autopilot_on
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn from_above(&self) -> bool {
        self.from_above
    }

    pub fn trial(&self) -> Option<&TimeTrial> {
        self.trial.as_ref()
    }

    pub fn session(&self) -> Option<&TrialSession> {
        self.session.as_ref()
    }

    /// The 3D view, once it has been on screen.
    pub fn game(&self) -> Option<&GameView> {
        self.game.as_ref()
    }

    /// The record's kart as the last frame drew it.
    pub fn ghost(&self) -> Option<&KartVisual> {
        self.ghost.as_ref()
    }

    /// The last message to the player.
    pub fn message(&self) -> Option<&str> {
        self.message.as_ref().map(|(text, _)| text.as_str())
    }

    // -- tracks and restarts ---------------------------------------------------------------

    fn load_track(&mut self, track: Arc<Track>) {
        // Records of the first version of the program need the line where it had it.
        self.track = self.store.with_record_line(track);
        self.racer = Racer::new(self.track.clone(), Start::default());
        self.autopilot = Autopilot::new(&self.track, &self.racer.params);
        self.trial = self.new_trial();
        self.game = None;
        self.above = None;
        self.restart();
        self.announce_trial();
    }

    /// A track picked with a key: it starts on its line.
    fn change_track(&mut self, track: Result<Arc<Track>, String>) {
        match track {
            Ok(track) => {
                self.start = (0.0, 0.0);
                self.load_track(track);
            }
            Err(problem) => self.notify(problem),
        }
    }

    fn new_trial(&self) -> Option<TimeTrial> {
        self.time_trial
            .then(|| TimeTrial::new(self.track.clone(), self.store.clone()))
    }

    /// Build the view in use, if it is not there yet. The 3D one takes long enough (100 to
    /// 250 ms) to say so first: false while the loading notice is up.
    fn build_view(&mut self, canvas: &mut Surface, ctx: &Context) -> bool {
        if self.from_above {
            self.above.get_or_insert_with(|| Above {
                view: TopDownView::new(&self.track, (CANVAS_W, CANVAS_H)),
                hud: Hud::new(&self.track),
            });
        } else if self.game.is_none() {
            if ctx.interactive && !self.loading {
                self.loading = true;
                canvas.fill(rgb(ui::NIGHT));
                Text::new(&format!("Cargando {}…", self.track.name))
                    .ink(ui::TEXT)
                    .center()
                    .draw(canvas, CANVAS_W / 2, 86);
                return false;
            }
            let mut game = GameView::new(self.track.clone(), self.camera, self.variant);
            game.diagnostics = self.diagnostics;
            self.game = Some(game);
            self.built = true;
        }
        self.loading = false;
        true
    }

    fn restart(&mut self) {
        let (s, lateral) = self.start;
        self.racer.reset(Start {
            s,
            lateral,
            ..Start::default()
        });
        self.ghost_hint = None;
        if let Some(trial) = &mut self.trial {
            trial.begin(&self.racer, !self.autopilot_on);
        }
        self.drift.reset();
        self.session =
            (self.trial.is_some() && self.options.race_format).then(TrialSession::default);
        self.focus = (self.racer.kart.x, self.racer.kart.y);
        self.trail.clear();
        self.steps = 0;
        if let Some(game) = &mut self.game {
            game.reset_cameras();
        }
    }

    // -- time trial -------------------------------------------------------------------------

    fn notify(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), None));
    }

    fn set_time_trial(&mut self, on: bool) {
        self.time_trial = on;
        self.trial = self.new_trial();
        self.ghost = None;
        self.session = None;
        if on {
            self.restart();
            self.announce_trial();
        } else {
            self.notify(toggle_text("Contrarreloj", false));
        }
    }

    fn announce_trial(&mut self) {
        let Some(trial) = &self.trial else {
            return;
        };
        let text = match (&trial.problem, &trial.record) {
            (Some(problem), _) => problem.clone(),
            (None, None) => "Sin récord en este circuito".to_owned(),
            (None, Some(record)) => format!("Récord {}", fmt_clock(Some(record.lap_time))),
        };
        self.notify(text);
    }

    fn on_lap(&mut self, event: LapEvent) {
        let lap = fmt_clock(Some(event.lap_time));
        let gap = event.previous.map_or(String::new(), |previous| {
            format!(" ({})", format_delta(event.lap_time - previous))
        });
        let text = if event.record {
            let mut text = match event.previous {
                None => format!("Primer récord {lap}"),
                Some(_) => format!("Nuevo récord {lap}{gap}"),
            };
            if !event.saved {
                text.push_str(", sin guardar");
            }
            text
        } else if !event.valid {
            format!("Vuelta {lap} (no cuenta)")
        } else {
            format!("Vuelta {lap}{gap}")
        };
        self.notify(text);
        if let Some(session) = &mut self.session {
            session.on_lap(event.lap_time, event.record, event.valid);
        }
    }

    /// The record's kart at the current lap time, if there is one to show.
    fn ghost_state(&self) -> Option<KartState> {
        let record = self.trial.as_ref().filter(|_| self.show_ghost)?;
        let (x, y, heading) = record.ghost_pose(self.racer.lap_time())?;
        Some(KartState::at(x, y, heading))
    }

    /// Height of the road under the ghost: on a bridge it follows its own branch.
    fn ghost_ground(&mut self, ghost: &KartState) -> f64 {
        if self.track.levels.is_none() {
            return 0.0;
        }
        let position = self
            .track
            .locate_following(ghost.x, ghost.y, self.ghost_hint);
        self.ghost_hint = Some(position.index);
        if position.lateral.abs() > self.track.half_width {
            return 0.0; // on the grass beside a ramp
        }
        self.track.height_at(position.s)
    }

    fn update_ghost(&mut self) {
        self.ghost = None;
        let Some(ghost) = self.ghost_state() else {
            return;
        };
        let kart = &self.racer.kart;
        // On top of the player the tag only gets in the way.
        let near = (ghost.x - kart.x).hypot(ghost.y - kart.y) < LABEL_MIN_GAP;
        let ramp = if self.options.kart_ramp == GHOST_RAMP {
            0
        } else {
            GHOST_RAMP
        };
        let ground = self.ghost_ground(&ghost);
        self.ghost = Some(KartVisual {
            kart: ghost,
            ramp,
            label: (!near).then(|| "Fantasma".to_owned()),
            ghost: true,
            ground,
            ..KartVisual::default()
        });
    }

    fn trial_hud(&self) -> Option<TrialHud> {
        self.trial.as_ref().map(|trial| TrialHud {
            record: trial.record.as_ref().map(|record| record.lap_time),
            last: trial.last_lap,
            delta: trial.delta,
        })
    }

    // -- physics ----------------------------------------------------------------------------

    fn physics_step(&mut self, input: &Input) {
        let mut finished = false;
        if let Some(session) = &mut self.session {
            match session.advance() {
                State::Countdown => {
                    self.controls = (0.0, 0.0);
                    // A Shift held through the countdown starts no drift until it is released.
                    self.drift.hold = input.shift();
                    self.drift.reset();
                    return;
                }
                state => finished = state == State::Finished,
            }
        }
        // After the last lap the kart coasts.
        let mut manual = false;
        self.controls = if finished {
            (0.0, 0.0)
        } else if self.autopilot_on {
            self.autopilot.act(&self.racer)
        } else {
            manual = true;
            self.drift.hold = input.shift();
            keyboard_controls(input)
        };
        let (steer, throttle) = self.controls;
        if manual {
            self.racer.step_drifting(steer, throttle, &mut self.drift);
        } else {
            self.racer.step(steer, throttle);
        }
        if !finished
            && let Some(trial) = &mut self.trial
            && let Some(event) = trial.update(&self.racer, !self.autopilot_on)
        {
            self.on_lap(event);
        }
        self.steps += 1;
        if self.steps.is_multiple_of(TRAIL_EVERY) {
            if self.trail.len() == TRAIL_POINTS {
                self.trail.pop_front();
            }
            self.trail.push_back((self.racer.kart.x, self.racer.kart.y));
        }
    }

    // -- drawing ----------------------------------------------------------------------------

    /// Who or what is driving, as the panel calls it.
    fn mode_label(&self) -> &'static str {
        if self.autopilot_on {
            "Piloto automático"
        } else if self.trial.is_some() {
            "Contrarreloj"
        } else {
            "Conducción libre"
        }
    }

    /// The race format over a view: lap bar, countdown, banners and results. True once the
    /// results are up.
    fn draw_session(&self, canvas: &mut Surface, hud: &mut Hud, sign_y: Option<i32>) -> bool {
        let Some(session) = &self.session else {
            return false;
        };
        let racer = &self.racer;
        let finished = session.state() == State::Finished;
        let total = if finished {
            session.total()
        } else {
            racer.time
        };
        let lap_time = if finished { 0.0 } else { racer.lap_time() };
        let best = racer.best_lap().map(|best| fmt_clock(Some(best)));
        racehud::lap_counter(
            canvas,
            hud,
            (i64::from(session.lap_number()), i64::from(session.laps)),
            &fmt_clock(Some(total)),
            &fmt_clock(Some(lap_time)),
            best.as_deref(),
        );
        racehud::countdown(
            canvas,
            hud,
            i64::from(session.frame),
            i64::from(COUNTDOWN_FRAMES),
            60,
            sign_y,
        );
        if let (Some((banner, _)), Some(age)) = (session.banner, session.banner_age())
            && age < BANNER_SECONDS
        {
            let look = if banner == Banner::Finish {
                GOLD
            } else {
                AMBER
            };
            racehud::banner(canvas, hud, banner.text(), age, look, sign_y);
        }
        if !finished {
            return false;
        }
        let rows = self.result_rows(session);
        let lines: Vec<(&str, u8)> = rows
            .iter()
            .map(|(text, ink)| (text.as_str(), *ink))
            .collect();
        let what = Results {
            title: "Resultados",
            place: None,
            lines: &lines,
            footer: "Intro repetir, Esc salir",
        };
        racehud::results(canvas, hud, &what, session.results_age()).is_some()
    }

    /// The rows of the results table with their colours.
    fn result_rows(&self, session: &TrialSession) -> Vec<(String, u8)> {
        let record = self.trial.as_ref().and_then(|trial| trial.record.as_ref());
        session
            .result_lines(record.map(|record| record.lap_time))
            .into_iter()
            .map(|(text, row)| {
                let ink = match row {
                    Row::Best | Row::Record => ui::YELLOW,
                    Row::Dim => ui::STONE_LIGHT,
                    Row::Lap | Row::Total => ui::TEXT,
                };
                (text, ink)
            })
            .collect()
    }

    fn draw_help(&mut self, canvas: &mut Surface) {
        let panel = self.help.get_or_insert_with(help_plate);
        dim(canvas, 0.5);
        let (w, h) = panel.size();
        canvas.blit(panel, (CANVAS_W - w) / 2, (CANVAS_H - h) / 2);
    }

    fn draw_3d(&mut self, canvas: &mut Surface, ctx: &Context) {
        let racer = &self.racer;
        let mut karts = vec![KartVisual {
            kart: racer.kart,
            ramp: self.options.kart_ramp,
            on_grass: racer.on_grass(),
            throttle: self.controls.1,
            drift: (!self.autopilot_on).then_some(self.drift),
            ground: racer.level_z(),
            ..KartVisual::default()
        }];
        karts.extend(self.ghost.clone());
        let Some(mut game) = self.game.take() else {
            return;
        };
        let pose = game.update(&karts, 0, if self.paused { 0.0 } else { ctx.dt });
        game.show_rays(self.show_rays.then(|| &karts[0]));
        let mut extra = vec![self.track.name.clone()];
        if self.trial.is_some() {
            extra.push(toggle_text("Fantasma", self.show_ghost));
        }
        if self.paused {
            extra.push("PAUSA".to_owned());
        }
        if !self.show_help {
            extra.push("H: ayuda".to_owned());
        }
        let racer = &self.racer;
        let mut info = HudInfo {
            laps: i64::from(racer.laps()),
            lap_time: racer.lap_time(),
            best_lap: racer.best_lap(),
            speed: racer.speed(),
            label: self.mode_label().to_owned(),
            extra,
            trial: self.trial_hud(),
            ..HudInfo::default()
        };
        if let Some(session) = &self.session {
            // The lap bar shows the laps; the mode panel only at first.
            info.lap_panel = false;
            info.label_panel = session.state() == State::Countdown || self.show_help || self.paused;
        }
        game.draw(canvas, &pose, &karts, Some(info), ctx.dt, ctx.now);
        self.draw_session(canvas, &mut game.hud, None);
        if self.show_help {
            self.draw_help(canvas);
        }
        game.finish(canvas, ctx.fps, ctx.now);
        self.game = Some(game);
    }

    /// North-up camera that eases towards a point ahead of the kart.
    fn follow_kart(&mut self, dt: f64) {
        let kart = &self.racer.kart;
        let k = 1.0 - (-CAMERA_RESPONSE * dt).exp();
        let (x, y) = self.focus;
        self.focus = (
            x + (kart.x + kart.vx * CAMERA_LEAD - x) * k,
            y + (kart.y + kart.vy * CAMERA_LEAD - y) * k,
        );
    }

    fn draw_above(&mut self, canvas: &mut Surface, ctx: &Context) {
        self.follow_kart(ctx.dt);
        let Some(mut above) = self.above.take() else {
            return;
        };
        let racer = &self.racer;
        let mut karts = vec![TopKart {
            drift: (!self.autopilot_on).then_some(&self.drift),
            road: racer.level_z(),
            ..TopKart::new(racer.kart, kart_color(self.options.kart_ramp))
        }];
        karts.extend(self.ghost.as_ref().map(|ghost| TopKart {
            road: ghost.ground,
            ..TopKart::new(ghost.kart, rgb(GHOST_INK))
        }));
        above.view.draw(
            canvas,
            &karts,
            self.focus,
            self.follow,
            self.trail.make_contiguous(),
        );
        above.hud.begin_frame();
        // Below the lap bar of the race format.
        let top = if self.session.is_some() { 27 } else { 3 };
        self.draw_blocks(canvas, &mut above.hud, top, ctx.fps);
        let results_up = self.draw_session(canvas, &mut above.hud, Some(SIGN_Y));
        if !results_up {
            self.draw_message(canvas, ctx.now);
        }
        if self.show_help {
            self.draw_help(canvas);
        }
        self.above = Some(above);
    }

    /// The data of the view from above: the lap on the left, the state on the right.
    fn draw_blocks(&self, canvas: &mut Surface, hud: &mut Hud, top: i32, fps: Option<f64>) {
        let racer = &self.racer;
        let mut rows: Vec<(&str, String, u8)> = Vec::new();
        if self.session.is_none() {
            let last = racer.lap_times.last().copied();
            let best = racer.best_lap();
            let gold = if best.is_some() {
                ui::YELLOW
            } else {
                ui::STONE
            };
            rows.extend([
                ("VUELTA", (racer.laps() + 1).to_string(), ui::TEXT),
                ("TIEMPO", fmt_clock(Some(racer.lap_time())), ui::TEXT),
                ("ÚLTIMA", fmt_clock(last), ui::STONE_LIGHT),
                ("MEJOR", fmt_clock(best), gold),
            ]);
        }
        rows.push((
            "KM/H",
            format!("{:.0}", racer.speed().abs() * 3.6),
            ui::TEXT,
        ));
        rows.push(if racer.on_grass() {
            ("SUELO", "hierba".to_owned(), ui::ORANGE)
        } else {
            ("SUELO", "asfalto".to_owned(), ui::STONE_LIGHT)
        });
        if let Some(trial) = self.trial_hud() {
            let gap = trial
                .delta
                .map_or_else(|| "-:--,--".to_owned(), format_delta);
            let gold = if trial.record.is_some() {
                ui::YELLOW
            } else {
                ui::STONE
            };
            rows.push(("RÉCORD", fmt_clock(trial.record), gold));
            rows.push(("DIF.", gap, ui::TEXT));
        }
        let w = 84;
        // A long name takes two or three lines.
        let name = font::wrap_clip(&self.track.name, w - 8, 3, 1);
        let h = 5 + 9 * (name.len() + rows.len()) as i32;
        ui::plate(canvas, hud.reserve(Rect::new(3, top, w, h)), ui::SLATE);
        let mut y = top + 4;
        for line in &name {
            ui::text(canvas, line, 7, y, ui::WHITE);
            y += 9;
        }
        for (label, value, ink) in &rows {
            ui::text(canvas, label, 7, y, ui::STONE_LIGHT);
            Text::new(value)
                .ink(*ink)
                .right()
                .tabular()
                .draw(canvas, 3 + w - 4, y);
            y += 9;
        }
        let camera = if self.follow {
            "Cámara: seguimiento"
        } else {
            "Cámara: circuito"
        };
        let mut state = vec![
            (self.mode_label().to_owned(), ui::YELLOW),
            (camera.to_owned(), ui::STONE_LIGHT),
        ];
        if let Some(fps) = fps.filter(|&fps| fps > 0.0) {
            state.push((format!("{fps:.0} fps"), ui::STONE_LIGHT));
        }
        if self.paused {
            state.push(("PAUSA".to_owned(), ui::ORANGE));
        }
        if !self.show_help {
            state.push(("H: ayuda".to_owned(), ui::STONE_LIGHT));
        }
        let width = state
            .iter()
            .map(|(text, _)| ui::measure(text))
            .max()
            .unwrap_or(0)
            + 10;
        let height = 5 + 9 * state.len() as i32;
        let x = CANVAS_W - 3 - width;
        ui::plate(
            canvas,
            hud.reserve(Rect::new(x, top, width, height)),
            ui::SLATE,
        );
        for ((text, ink), row) in state.iter().zip(0..) {
            ui::text(canvas, text, x + 5, top + 4 + 9 * row, *ink);
        }
    }

    /// The last message, as a plate near the bottom of the view from above.
    fn draw_message(&self, canvas: &mut Surface, now: f64) {
        let Some((text, Some(since))) = &self.message else {
            return;
        };
        if now - since >= MESSAGE_SECONDS {
            return;
        }
        let text = font::ellipsize(text, 230);
        let w = ui::measure(&text) + 10;
        let plate = Rect::new((CANVAS_W - w) / 2, 158, w, 13);
        ui::plate(canvas, plate, ui::NAVY);
        Text::new(&text)
            .ink(ui::YELLOW)
            .center()
            .draw(canvas, CANVAS_W / 2, 161);
    }

    fn key_down(&mut self, key: Key, ctx: &mut Context) {
        let finished = self
            .session
            .as_ref()
            .is_some_and(|session| session.state() == State::Finished);
        match key {
            Key::Escape => {
                if let Some(title) = self.previous_title.take() {
                    ctx.window.title = title;
                }
                ctx.close();
            }
            Key::Char('r') => self.restart(),
            Key::Enter if finished => self.restart(),
            Key::Char('1') => self.showcase("harbor"),
            Key::Char('2') => self.showcase("canyon"),
            Key::Char('3') => self.showcase("plateau"),
            Key::Char('e') => {
                let track = eval_track(self.eval_index);
                self.eval_index = (self.eval_index + 1) % EVAL_TRACKS;
                self.change_track(track);
            }
            Key::Char('n') => {
                let seed = sample_train_seed(&mut self.rng);
                self.change_track(train_track(seed, &TrackParams::default()));
            }
            Key::Char('c') if self.from_above => self.follow = !self.follow,
            Key::Char('c') => {
                self.camera = self.camera.next();
                if let Some(game) = &mut self.game {
                    game.set_camera(self.camera);
                }
            }
            Key::Char('t') => self.from_above = !self.from_above,
            Key::Char('v') if !self.from_above || self.game.is_some() => {
                self.variant = self.variant.next();
                if let Some(game) = &mut self.game {
                    game.world.set_variant(self.variant);
                }
            }
            Key::Char('k') => self.set_time_trial(!self.time_trial),
            Key::Char('f') => {
                self.show_ghost = !self.show_ghost;
                if self.trial.is_some() {
                    self.notify(toggle_text("Fantasma", self.show_ghost));
                }
            }
            Key::Char('g') => self.show_rays = !self.show_rays,
            Key::F(3) => self.set_diagnostics(!self.diagnostics),
            Key::Char('l') => {
                if let Some(game) = &mut self.game {
                    game.auto_light = false;
                    let light = !game.world.light_mode();
                    game.world.set_light_mode(light);
                }
            }
            Key::Tab => {
                self.autopilot_on = !self.autopilot_on;
                self.drift.reset();
            }
            Key::Char('p') => self.paused = !self.paused,
            Key::Char('h') => self.show_help = !self.show_help,
            _ => {}
        }
    }

    fn showcase(&mut self, key: &str) {
        let track = showcase_track(key).ok_or_else(|| format!("No existe el circuito «{key}»"));
        self.change_track(track);
    }
}

/// The help of the screen, in two columns.
fn help_plate() -> Surface {
    let column = |rows: &[(&'static str, &'static str)]| -> Vec<HelpRow<'static>> {
        rows.iter()
            .map(|&(key, action)| HelpRow {
                key,
                action,
                heading: false,
            })
            .collect()
    };
    build_help(
        None,
        &[column(&HELP[..HELP_LEFT]), column(&HELP[HELP_LEFT..])],
    )
}

impl Activity for DriveScreen {
    fn opened(&mut self, ctx: &mut Context) {
        self.previous_title = Some(std::mem::replace(&mut ctx.window.title, TITLE.to_owned()));
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if let Event::KeyDown(key) = *event {
            self.key_down(key, ctx);
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        // What the last frame spent building is not time to catch up with.
        let late = std::mem::take(&mut self.built);
        if !self.build_view(canvas, ctx) {
            return;
        }
        if !self.paused {
            // Without a player a frame is exactly one step.
            let steps = if ctx.interactive {
                self.stepper.steps(if late { DT } else { ctx.dt })
            } else {
                1
            };
            for _ in 0..steps {
                self.physics_step(&ctx.input);
            }
        }
        if let Some((text, since @ None)) = &mut self.message {
            *since = Some(ctx.now);
            if !self.from_above
                && let Some(game) = &mut self.game
            {
                game.notify(text.clone(), ctx.now);
            }
        }
        self.update_ghost();
        if self.from_above {
            self.draw_above(canvas, ctx);
        } else {
            self.draw_3d(canvas, ctx);
        }
    }

    fn target_fps(&self) -> f64 {
        match &self.game {
            Some(game) if !self.from_above => game.target_fps(),
            _ => 1.0 / DT,
        }
    }
}
