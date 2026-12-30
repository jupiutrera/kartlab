//! Driving by hand: free, or against the clock and a ghost, in the 3D view or from above.

use std::collections::VecDeque;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::drift::DriftState;
use kart_core::kart::{DT, KartState};
use kart_core::race::{Racer, Start};
use kart_core::rng::Rng;
use kart_core::timetrial::{GHOST_HOLD, LapEvent, Record, RecordStore, TimeTrial};
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{
    EVAL_TRACKS, eval_track, sample_train_seed, showcase_track, train_track,
};
use kart_render::bigtext::{AMBER, BRONZE, GOLD, SILVER};
use kart_render::camera::CameraKind;
use kart_render::hud::{Goal, Hud, HudInfo, TrialHud, format_delta};
use kart_render::palette::{Variant, kart_ink, rgb};
use kart_render::rect::Rect;
use kart_render::sparks::push_ink;
use kart_render::surface::Surface;
use kart_render::topdown::{TopDownView, TopKart};
use kart_render::ui::{self, Text, ease_out, fmt_clock};
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W, font};
use kart_train::run::RunPaths;

use crate::app::{Activity, Context, Event, Input, Key, MouseButton, Stepper, Wish};
use crate::panels::choices::{Choice, Choices};
use crate::panels::overlays::{draw_help, help_plate, toggle_text};
use crate::panels::racehud::{self, Results};
use crate::panels::widgets::medal_ink;
use crate::paths::Paths;
use crate::play::Banner;
use crate::play::choices::kart_color;
use crate::play::duel::{Duel, Verdict};
use crate::play::goals::{self, Goals};
use crate::play::keys::Keys;
use crate::play::launch::Launch;
use crate::play::pilots;
use crate::play::practice::{self, BestLap, Practice};
use crate::play::rival::{
    self, LapRecorder, Medal, RIVAL_LAPS, RivalLaps, Stretch, compare, losses,
};
use crate::play::session::{BANNER_SECONDS, COUNTDOWN_FRAMES, Row, State, TrialSession};
use crate::play::settings::Settings;
use crate::play::tips::{Learned, Tips};
use crate::play::wrongway::WrongWay;
use crate::screens::duel as duel_hud;
use crate::screens::hands;
use crate::screens::losses::LossesScreen;
use crate::screens::menu::MenuScreen;
use crate::screens::practice as practice_hud;
use crate::sound::{self, Cue, Music, Sound};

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
/// The ghost of the AI is teal, or pink if the player picked teal.
const RIVAL_RAMPS: [usize; 2] = [3, 4];
/// The karts of a duel: the beginners, and then each generation the next colour.
const DUEL_RAMPS: [usize; 4] = [3, 4, 5, 2];
/// The arms of the X where a beginner ended (m).
const WRECK_REACH: f64 = 1.6;
/// The keys to try things out, which do nothing with something at stake: most of them are next to
/// the ones that drive.
const NOT_AT_STAKE: [&str; 4] = ["Tab", "1 2 3", "E", "N"];
/// Nor has a duel any use for these: the record, the other ghosts, starting again at once.
const NOT_IN_A_DUEL: [&str; 4] = ["R", "K", "F", "I"];
/// No tag on a ghost closer than this to the player (m).
const LABEL_MIN_GAP: f64 = 5.0;
/// The ghosts in the view from above: the record and the AI.
const GHOST_INKS: [u8; 2] = [47, 41];
/// How long a message stays in the view from above (s).
const MESSAGE_SECONDS: f64 = 4.0;
/// The data of the mode leave after this long (s) and take this long to leave.
const DATA_SECONDS: f64 = 4.0;
const DATA_LEAVE: f64 = 0.35;
/// Usual height of the big lettering in the view from above, below its panels.
const SIGN_Y: i32 = 105;
/// The countdown goes higher, so that the kart is seen.
const COUNT_Y: i32 = 50;
/// There, the bottom of a tip: above the messages.
const TIP_ABOVE: i32 = 154;
const HELP: [(&str, &str); 21] = [
    ("Flechas/WASD", "conducir"),
    ("Mayús/Espacio", "derrapar"),
    ("Esc o P", "pausa"),
    ("R", "reiniciar"),
    ("K", "contrarreloj"),
    ("F", "fantasma"),
    ("I", "fantasma IA"),
    ("C", "cámara"),
    ("V", "luz"),
    ("T", "vista cenital"),
    ("G", "rayos"),
    ("Tab", "piloto automático"),
    ("1 2 3", "circuitos fijos"),
    ("E", "otra evaluación"),
    ("N", "circuito aleatorio"),
    ("L", "modo ligero"),
    ("F3", "diagnóstico"),
    ("F9", "sonido"),
    ("F11", "pantalla completa"),
    ("F12", "captura"),
    ("H", "ayuda"),
];
/// Rows of the left column of the help.
const HELP_LEFT: usize = 11;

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
    /// The run of the AI to beat against the clock; `None` is the best one there is.
    pub rival: Option<RunPaths>,
    /// How many times faster than the clock on the wall everything goes, for a player.
    pub tempo: f64,
    /// A blow shakes the camera.
    pub shakes: bool,
    /// What the player drives with, besides the arrows and Space.
    pub keys: Keys,
    /// What there is no need to tell the player.
    pub tips_done: Learned,
    /// The menu opened this, and can open it again on another circuit.
    pub from_menu: bool,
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
            rival: None,
            tempo: 1.0,
            shakes: true,
            keys: Keys::default(),
            tips_done: Learned::ALL,
            from_menu: false,
        }
    }

    /// Take what the player has changed in the settings, and only that: the rest may come from
    /// the command line.
    pub fn take_changes(&mut self, before: &Settings, now: &Settings) {
        if now.light != before.light {
            self.variant = now.light;
        }
        if now.camera != before.camera {
            self.camera = now.camera_kind().unwrap_or(CameraKind::Chase);
        }
        if now.tempo != before.tempo {
            self.tempo = now.tempo.factor();
        }
        if now.shake != before.shake {
            self.shakes = now.shake;
        }
        if now.keys != before.keys {
            self.keys = now.keys;
        }
        if now.tips_done != before.tips_done {
            self.tips_done = now.tips_done;
        }
    }
}

/// The point of a kart that touches the wall of a bridge or of a tunnel.
pub fn wall_side(racer: &Racer) -> (f64, f64, f64) {
    let kart = &racer.kart;
    let (sin, cos) = kart.heading.sin_cos();
    let side = 0.6 * racer.position.lateral.signum();
    (kart.x - sin * side, kart.y + cos * side, racer.level_z())
}

/// The view from above, with a HUD of its own that only keeps track of the panels.
struct Above {
    view: TopDownView,
    hud: Hud,
}

/// The ghost of a recorded lap.
#[derive(Default)]
struct Ghost {
    /// Where on the centerline it was: the road goes over itself on a bridge.
    hint: Option<usize>,
    /// As the last frame drew it.
    visual: Option<KartVisual>,
}

pub struct DriveScreen {
    options: DriveOptions,
    /// Where the runs of the AI are; `None` drives without it.
    paths: Option<Paths>,
    /// Where the settings are; `None`: they are not changed from here.
    home: Option<Paths>,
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
    launch: Launch,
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
    /// The menu over the game while it is paused.
    pause: Option<Choices>,
    /// The buttons under the results.
    ending: Option<Choices>,
    /// The options open over the picture of the next frame.
    opening_settings: bool,
    /// The settings before the player went to change them.
    settings_before: Option<Settings>,
    show_help: bool,
    show_rays: bool,
    show_ghost: bool,
    show_rival: bool,
    diagnostics: bool,
    game: Option<GameView>,
    above: Option<Above>,
    /// Where the camera from above looks.
    focus: (f64, f64),
    trail: VecDeque<(f64, f64)>,
    steps: u64,
    ghost: Ghost,
    rival_ghost: Ghost,
    /// The laps of the AI on this track, if it can drive it.
    rival: Option<RivalLaps>,
    /// What there is to do on this circuit besides a fast lap.
    goals: Option<Goals>,
    /// An AI that learns while the player races against it.
    duel: Option<Duel>,
    /// The beginners of the duel, on its first lap.
    beginners: Vec<Ghost>,
    /// Which of them have left their X on the ground, one bit each.
    wrecks: u32,
    /// A stretch to go over again and again.
    practice: Option<Practice>,
    /// An attempt has just started: the camera has to be behind the kart already.
    settle: bool,
    /// The laps of this session: the last one, and the best of them.
    recorder: LapRecorder,
    last: Option<Record>,
    best: Option<BestLap>,
    /// The medal just won, and the step it was won on.
    medal: Option<(Medal, u64)>,
    wall: sound::Contact,
    wrong_way: WrongWay,
    tips: Tips,
    /// What the data of the mode said in the last frame, and since when.
    data: Option<(String, f64)>,
    /// The last message and since when; `None` until a frame shows it.
    message: Option<(String, Option<f64>)>,
    stepper: Stepper,
    /// How long after the last step the frame is (s).
    ahead: f64,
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
        Self::build(
            RecordStore::new(paths.records()),
            Some(paths.clone()),
            options,
        )
    }

    /// As [`Self::new`], with the records in another place.
    pub fn with_store(paths: &Paths, store: RecordStore, options: DriveOptions) -> Self {
        Self::build(store, Some(paths.clone()), options)
    }

    /// Without the AI: there is no rival and there are no medals.
    pub fn with_records(store: RecordStore, options: DriveOptions) -> Self {
        Self::build(store, None, options)
    }

    /// Against an AI that learns the circuit at the same time.
    pub fn with_duel(paths: &Paths, options: DriveOptions, duel: Duel) -> Self {
        let options = DriveOptions {
            time_trial: false,
            ..options
        };
        // Where there are no records: an old one would move the finish line, and the AI has
        // learned with the one of the circuit.
        let store = RecordStore::new(pilots::duel_folder(paths, &options.track));
        let mut screen = Self::with_records(store, options);
        screen.duel = Some(duel);
        screen.home = Some(paths.clone());
        screen.restart();
        screen
    }

    /// One stretch of the circuit again and again. Esc goes back to where it was opened from.
    pub fn with_practice(paths: &Paths, options: DriveOptions, practice: Practice) -> Self {
        let options = DriveOptions {
            time_trial: false,
            autopilot: false,
            from_menu: false,
            ..options
        };
        let mut screen = Self::with_records(RecordStore::new(paths.records()), options);
        screen.practice = Some(practice);
        screen.home = Some(paths.clone());
        screen.restart();
        screen.notify("R repite el intento, Esc pausa");
        screen
    }

    fn build(store: RecordStore, paths: Option<Paths>, options: DriveOptions) -> Self {
        let track = options.track.clone();
        let racer = Racer::new(track.clone(), Start::default());
        let autopilot = Autopilot::new(&track, &racer.params);
        let mut screen = Self {
            store,
            home: paths.clone(),
            paths,
            start: options.start,
            racer,
            autopilot,
            autopilot_on: options.autopilot,
            controls: (0.0, 0.0),
            drift: DriftState::default(),
            launch: Launch::default(),
            rng: Rng::new(0),
            eval_index: 0,
            time_trial: options.time_trial,
            trial: None,
            session: None,
            from_above: options.from_above,
            camera: options.camera,
            follow: true,
            variant: options.variant,
            pause: None,
            ending: None,
            opening_settings: false,
            settings_before: None,
            show_help: false,
            show_rays: false,
            show_ghost: true,
            show_rival: true,
            diagnostics: false,
            game: None,
            above: None,
            focus: (0.0, 0.0),
            trail: VecDeque::with_capacity(TRAIL_POINTS),
            steps: 0,
            ghost: Ghost::default(),
            rival_ghost: Ghost::default(),
            rival: None,
            goals: None,
            duel: None,
            beginners: Vec::new(),
            wrecks: 0,
            practice: None,
            settle: false,
            recorder: LapRecorder::default(),
            last: None,
            best: None,
            medal: None,
            wall: sound::Contact::default(),
            wrong_way: WrongWay::default(),
            tips: Tips::new(options.tips_done, options.keys),
            data: None,
            message: None,
            stepper: Stepper::default(),
            ahead: 0.0,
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

    pub fn set_autopilot(&mut self, on: bool) {
        self.autopilot_on = on;
        self.drift.reset();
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
        self.pause.is_some()
    }

    pub fn help_open(&self) -> bool {
        self.show_help
    }

    /// The buttons under the results, once they are up.
    pub fn ending(&self) -> Option<&Choices> {
        self.ending.as_ref()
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
        self.ghost.visual.as_ref()
    }

    /// The kart of the AI as the last frame drew it.
    pub fn rival_ghost(&self) -> Option<&KartVisual> {
        self.rival_ghost.visual.as_ref()
    }

    /// The player is told to be going the wrong way round.
    pub fn wrong_way(&self) -> bool {
        self.wrong_way.age().is_some()
    }

    /// What the player is told while driving.
    pub fn tips(&self) -> &Tips {
        &self.tips
    }

    /// The duel, if this is one.
    pub fn duel(&self) -> Option<&Duel> {
        self.duel.as_ref()
    }

    /// The stretch the player goes over, if this is what they do.
    pub fn practice(&self) -> Option<&Practice> {
        self.practice.as_ref()
    }

    /// The laps of the AI to beat, if it can drive this track.
    pub fn rival(&self) -> Option<&RivalLaps> {
        self.rival.as_ref()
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
        self.goals = self.new_goals();
        self.rival = None;
        self.find_rival();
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

    fn new_goals(&self) -> Option<Goals> {
        let paths = self.paths.as_ref().filter(|_| self.time_trial)?;
        Some(Goals::new(paths, &self.track))
    }

    /// Against the clock, let the AI drive its laps here (some hundredths of a second).
    fn find_rival(&mut self) {
        if self.time_trial
            && self.rival.is_none()
            && let Some(paths) = &self.paths
        {
            let found = rival::find(paths, &self.track, self.options.rival.as_ref());
            self.rival = found.map(|(_, laps)| laps);
        }
    }

    /// Build the view in use, if it is not there yet. The 3D one takes long enough (100 to
    /// 250 ms) to say so first: false while the loading notice is up.
    fn build_view(&mut self, canvas: &mut Surface, ctx: &Context) -> bool {
        if self.from_above {
            if self.above.is_none() {
                let mut view = TopDownView::new(&self.track, (CANVAS_W, CANVAS_H));
                for [from, to] in self.practice_lines() {
                    let colour = rgb(practice_hud::LINE);
                    view.paint_line(from, to, practice_hud::LINE_WIDTH, colour);
                }
                let hud = Hud::new(&self.track);
                self.above = Some(Above { view, hud });
            }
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
            game.shakes = self.options.shakes;
            for [from, to] in self.practice_lines() {
                let (width, ink) = (practice_hud::LINE_WIDTH, practice_hud::LINE);
                game.world.texture.line(from, to, width, ink);
            }
            self.game = Some(game);
            self.wrecks = 0;
            self.built = true;
        }
        self.loading = false;
        true
    }

    /// The two lines of the stretch, across the road. On a bridge they would be on the ground
    /// under it.
    fn practice_lines(&self) -> Vec<[(f64, f64); 2]> {
        let lines = self.practice.iter().flat_map(Practice::lines);
        lines
            .filter(|&s| self.track.height_at(s) == 0.0)
            .map(|s| practice_hud::across(&self.track, s))
            .collect()
    }

    fn restart(&mut self) {
        let (s, lateral) = self.start;
        let start = Start {
            s,
            lateral,
            ..Start::default()
        };
        let practice = self.practice.as_mut();
        self.settle = practice.is_some();
        self.racer.reset(practice.map_or(start, Practice::begin));
        self.ghost = Ghost::default();
        self.rival_ghost = Ghost::default();
        if let Some(trial) = &mut self.trial {
            trial.begin(&self.racer, !self.autopilot_on);
        }
        if let Some(goals) = &mut self.goals {
            goals.begin();
        }
        self.recorder.begin(&self.racer);
        self.last = None;
        self.best = None;
        self.medal = None;
        self.ending = None;
        self.wall = sound::Contact::default();
        self.wrong_way = WrongWay::default();
        self.tips.restart();
        self.launch = Launch::default();
        self.drift.reset();
        self.session =
            (self.trial.is_some() && self.options.race_format).then(TrialSession::default);
        if let Some(duel) = &mut self.duel {
            duel.restart();
            // It lasts as many laps as the player does.
            self.session = Some(TrialSession::new(u32::MAX));
        }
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
        self.goals = self.new_goals();
        self.ghost = Ghost::default();
        self.rival_ghost = Ghost::default();
        (self.session, self.ending) = (None, None);
        self.help = None; // other keys
        if on {
            self.find_rival();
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
            _ if self.paths.is_some() && self.rival.is_none() => {
                "La IA aún no sabe este circuito".to_owned()
            }
            (None, None) => "Sin récord en este circuito".to_owned(),
            (None, Some(record)) => format!("Récord {}", fmt_clock(Some(record.lap_time))),
        };
        self.notify(text);
    }

    /// The medal of a lap time on this track.
    fn medal_of(&self, lap: Option<f64>) -> Option<Medal> {
        Medal::of(lap?, self.rival.as_ref()?.best().lap_time)
    }

    fn on_lap(&mut self, event: LapEvent, sound: &mut Sound) {
        let medal = self.medal_of(event.record.then_some(event.lap_time));
        let won = medal.filter(|_| medal > self.medal_of(event.previous));
        self.medal = won.map(|medal| (medal, self.steps));
        let clean = self
            .goals
            .as_mut()
            .is_some_and(|goals| goals.on_lap(event.valid));
        let lap = fmt_clock(Some(event.lap_time));
        let gap = event.previous.map_or(String::new(), |previous| {
            format!(" ({})", format_delta(event.lap_time - previous))
        });
        let mut text = if event.record {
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
        if clean {
            text.push_str(", sin hierba");
        }
        self.notify(text);
        let mut cue = if event.record || clean {
            Cue::Record
        } else {
            Cue::Lap
        };
        if let Some(session) = &mut self.session {
            session.on_lap(event.lap_time, event.record, event.valid);
            cue = match session.banner {
                _ if won.is_some() || clean => Cue::Record,
                Some((Banner::Finish, _)) if session.state() == State::Finished => Cue::Finish,
                Some((Banner::LastLap, _)) => Cue::LastLap,
                _ => cue,
            };
        }
        sound.play(cue);
    }

    /// The player ends a lap of a duel.
    fn on_duel_lap(&mut self, sound: &mut Sound) {
        let (Some(duel), Some(session)) = (&mut self.duel, &mut self.session) else {
            return;
        };
        let lap = *self.racer.lap_times.last().expect("a lap was completed");
        session.valid &= !self.autopilot_on;
        let verdict = duel.on_lap(lap);
        let (banner, cue) = match verdict {
            Verdict::Waiting => (None, Cue::Lap),
            Verdict::Beaten => (Some(Banner::Beaten), Cue::Record),
            Verdict::Lost => (Some(Banner::Lost), Cue::LastLap),
            Verdict::Won => (Some(Banner::Won), Cue::Finish),
            Verdict::Over => (Some(Banner::Over), Cue::Finish),
        };
        session.banner = banner.map(|banner| (banner, session.steps));
        if duel.is_over() {
            session.finished_step = Some(session.steps);
        }
        let mut text = duel_hud::announcement(duel, verdict);
        if session.valid && !duel.save_mark() {
            text.push_str(", marca sin guardar");
        }
        self.notify(text);
        sound.play(cue);
    }

    /// Follow what a step driven by hand does for the goals of the circuit.
    fn follow_goals(&mut self, before: &DriftState, sound: &mut Sound) {
        let Some(goals) = &mut self.goals else {
            return;
        };
        let open = !goals.done.turbos;
        let Some(count) = goals.follow(&self.racer, before, &self.drift) else {
            return;
        };
        // Said while there is something to do, and where it can be done.
        if open && goals.done.turbos {
            sound.play(Cue::Record);
            self.notify("Objetivo: tres turbos en una vuelta");
        } else if open && self.offers_turbos() {
            self.notify(format!("Turbos amarillos: {count} de {}", goals::TURBOS));
        }
    }

    /// The AI does the turbos of the goal on this circuit, so the player can too.
    fn offers_turbos(&self) -> bool {
        self.rival
            .as_ref()
            .is_some_and(|laps| laps.turbos >= goals::TURBOS)
    }

    /// The goals of the circuit, with the gold that comes with the record.
    pub fn goals(&self) -> Vec<goals::Goal> {
        let Some(goals) = &self.goals else {
            return Vec::new();
        };
        let record = self.trial.as_ref().and_then(|trial| trial.record.as_ref());
        let medal = self.medal_of(record.map(|record| record.lap_time));
        let gold = self.rival.as_ref().map(|_| medal == Some(Medal::Gold));
        goals.done.list(gold, self.offers_turbos())
    }

    /// Something happens in an attempt at a stretch.
    fn on_practice(&mut self, event: practice::Event, sound: &mut Sound) {
        let Some(practice) = &self.practice else {
            return;
        };
        let cue = match event {
            practice::Event::Enter => Cue::Count,
            practice::Event::Done { beaten: true, .. } => Cue::Record,
            practice::Event::Done { best: true, .. } => Cue::Lap,
            practice::Event::Done { .. } => Cue::Back,
        };
        sound.play(cue);
        if let practice::Event::Done { time, .. } = event {
            let text = practice_hud::announcement(practice, time);
            self.notify(text);
        }
    }

    /// The player's own lap and that of the AI, both from the start of the attempt.
    fn update_practice(&mut self) {
        let mine = self.options.kart_ramp;
        let ramp = if mine == GHOST_RAMP { 0 } else { GHOST_RAMP };
        let ghost = std::mem::take(&mut self.ghost);
        let rival_ghost = std::mem::take(&mut self.rival_ghost);
        let Some(practice) = &self.practice else {
            return;
        };
        let (lap, time) = practice.my_ghost();
        let lap = self.show_ghost.then_some(lap);
        let ghost = self.follow_at(time, lap, "Tu vuelta", ramp, ghost);
        let ramp = RIVAL_RAMPS[usize::from(mine == RIVAL_RAMPS[0])];
        let (lap, time) = practice.ai_ghost();
        let lap = self.show_rival.then_some(lap);
        let rival_ghost = self.follow_at(time, lap, "IA", ramp, rival_ghost);
        (self.ghost, self.rival_ghost) = (ghost, rival_ghost);
    }

    /// The karts of the duel at this moment of the lap, and the X of the beginners that are out.
    fn update_duel(&mut self) {
        let Some(duel) = &self.duel else {
            return;
        };
        let mine = self.options.kart_ramp;
        let ramp = |k: usize| {
            let free = DUEL_RAMPS.into_iter().filter(|&ramp| ramp != mine);
            free.cycle().nth(k).unwrap_or_default()
        };
        // They are already on the track during the countdown.
        let waiting = self
            .session
            .as_ref()
            .map_or(0, |session| COUNTDOWN_FRAMES.saturating_sub(session.frame));
        let clock = self.racer.lap_time() - f64::from(waiting) * DT;
        let mut beginners = std::mem::take(&mut self.beginners);
        beginners.resize_with(duel.beginners().len(), Ghost::default);
        for (k, generation) in duel.beginners().iter().enumerate() {
            let ghost = std::mem::take(&mut beginners[k]);
            let tag = duel_hud::tag(duel, generation);
            let time = clock + generation.head_start();
            beginners[k] = self.follow_at(time, Some(&generation.drive), &tag, ramp(k), ghost);
        }
        self.beginners = beginners;
        let rival = duel.rival().filter(|_| !duel.is_over());
        let tag = rival.map_or(String::new(), |rival| duel_hud::tag(duel, rival));
        let ghost = std::mem::take(&mut self.rival_ghost);
        let lap = rival.map(|rival| &rival.drive);
        let ghost = self.follow_lap(lap, &tag, ramp(duel.beaten as usize), ghost);
        self.rival_ghost = ghost;
        let first_lap = self.racer.laps() == 0;
        if let (Some(game), Some(duel)) = (&mut self.game, &self.duel) {
            for (k, generation) in duel.ladder.beginners.iter().enumerate() {
                let ended = clock + generation.head_start() >= generation.lap_time();
                if self.wrecks >> k & 1 == 0 && (!first_lap || ended) {
                    let (x, y) = generation.wreck();
                    game.world
                        .texture
                        .cross(x, y, WRECK_REACH, kart_ink(ramp(k)));
                    self.wrecks |= 1 << k;
                }
            }
        }
    }

    /// The gap to the generation on the track (s): negative is ahead of it.
    fn duel_delta(&self) -> Option<f64> {
        let rival = self.duel.as_ref()?.rival()?;
        let racer = &self.racer;
        let driven = racer.progress.distance - f64::from(racer.laps()) * self.track.length;
        (driven > 1.0).then(|| racer.lap_time() - rival.drive.time_at(driven))
    }

    /// Height of the road under a ghost: on a bridge it follows its own branch.
    fn ghost_ground(&self, ghost: &KartState, hint: &mut Option<usize>) -> f64 {
        if self.track.levels.is_none() {
            return 0.0;
        }
        let position = self.track.locate_following(ghost.x, ghost.y, *hint);
        *hint = Some(position.index);
        if position.lateral.abs() > self.track.half_width {
            return 0.0; // on the grass beside a ramp
        }
        self.track.height_at(position.s)
    }

    /// The ghost of a lap at the current lap time, if it has not finished long ago.
    fn follow_lap(&self, lap: Option<&Record>, name: &str, ramp: usize, ghost: Ghost) -> Ghost {
        self.follow_at(self.racer.lap_time(), lap, name, ramp, ghost)
    }

    /// The same at some other time of that lap: none before it starts.
    fn follow_at(
        &self,
        time: f64,
        lap: Option<&Record>,
        name: &str,
        ramp: usize,
        mut ghost: Ghost,
    ) -> Ghost {
        let time = time + self.ahead;
        let state = lap
            .filter(|lap| (0.0..=lap.lap_time + GHOST_HOLD).contains(&time))
            .map(|lap| {
                let (x, y, heading) = lap.pose_at(time);
                KartState::at(x, y, heading)
            });
        ghost.visual = state.map(|state| {
            let kart = &self.racer.kart;
            // On top of the player the tag only gets in the way.
            let near = (state.x - kart.x).hypot(state.y - kart.y) < LABEL_MIN_GAP;
            KartVisual {
                kart: state,
                ramp,
                label: (!near).then(|| name.to_owned()),
                ghost: true,
                ground: self.ghost_ground(&state, &mut ghost.hint),
                ..KartVisual::default()
            }
        });
        ghost
    }

    fn update_ghosts(&mut self) {
        if self.duel.is_some() {
            return self.update_duel();
        }
        if self.practice.is_some() {
            return self.update_practice();
        }
        let mine = self.options.kart_ramp;
        let ramp = if mine == GHOST_RAMP { 0 } else { GHOST_RAMP };
        let record = self
            .trial
            .as_ref()
            .filter(|_| self.show_ghost)
            .and_then(|trial| trial.record.as_ref());
        let ghost = std::mem::take(&mut self.ghost);
        let ghost = self.follow_lap(record, "Fantasma", ramp, ghost);
        let ramp = RIVAL_RAMPS[usize::from(mine == RIVAL_RAMPS[0])];
        // Lap against lap: its first one starts from standstill too.
        let lap = self
            .rival
            .as_ref()
            .filter(|_| self.trial.is_some() && self.show_rival)
            .map(|laps| laps.after(self.racer.laps()));
        let rival_ghost = std::mem::take(&mut self.rival_ghost);
        self.rival_ghost = self.follow_lap(lap, "IA", ramp, rival_ghost);
        self.ghost = ghost;
    }

    fn trial_hud(&self) -> Option<TrialHud> {
        let trial = self.trial.as_ref()?;
        let record = trial.record.as_ref().map(|record| record.lap_time);
        let goal = self.rival.as_ref().map(|laps| {
            let ai = laps.best();
            let next = Medal::next(record, ai.lap_time);
            next.map_or(
                Goal {
                    name: "ORO CONSEGUIDO",
                    time: None,
                    ink: medal_ink(Medal::Gold),
                },
                |medal| Goal {
                    name: medal.name(),
                    time: Some(medal.target(ai.lap_time)),
                    ink: medal_ink(medal),
                },
            )
        });
        Some(TrialHud {
            laps: self.session.as_ref().map(|session| session.laps.into()),
            record,
            delta: trial.delta,
            goal,
        })
    }

    // -- physics ----------------------------------------------------------------------------

    fn physics_step(&mut self, input: &Input, sound: &mut Sound) {
        if self.practice.as_ref().is_some_and(Practice::is_over) {
            self.restart();
        }
        let mut finished = false;
        if let Some(session) = &mut self.session {
            if let Some(beep) = sound::countdown(session.frame, COUNTDOWN_FRAMES) {
                sound.play(beep);
            }
            match session.advance() {
                State::Countdown => {
                    self.controls = (0.0, 0.0);
                    // A button held through the countdown starts no drift until it is released.
                    let hands = hands::controls(input, &self.options.keys);
                    self.drift.hold = hands.drift;
                    self.drift.reset();
                    if !self.autopilot_on {
                        self.tips.wait_for_the_start();
                        let left = COUNTDOWN_FRAMES + 1 - session.frame;
                        if let Some(level) = self.launch.wait(hands.throttle > 0.0, left) {
                            sound.play(Cue::Charge(level));
                        }
                    }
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
            let hands = hands::controls(input, &self.options.keys);
            self.drift.hold = hands.drift;
            (hands.steer, hands.throttle)
        };
        let (steer, throttle) = self.controls;
        if manual {
            let before = self.drift;
            self.launch.go(&mut self.drift);
            self.racer.step_drifting(steer, throttle, &mut self.drift);
            if let Some(cue) = sound::sweep_cue(&before, &self.drift) {
                sound.play(cue);
            }
            self.follow_goals(&before, sound);
            self.wrong_way.follow(&self.racer);
            self.tips
                .follow(&self.racer, throttle, &before, &self.drift);
        } else {
            self.racer.step(steer, throttle);
            self.wrong_way = WrongWay::default();
            self.tips.restart();
        }
        self.steps += 1;
        if self.racer.wall_hit && self.wall.is_blow(self.steps) {
            let force = sound::speed_of(&self.racer);
            sound.play(Cue::Wall(force));
            if let Some(game) = &mut self.game {
                game.blow(wall_side(&self.racer), f64::from(force));
            }
        }
        if !finished {
            self.follow_laps(sound);
        }
        if self.steps.is_multiple_of(TRAIL_EVERY) {
            if self.trail.len() == TRAIL_POINTS {
                self.trail.pop_front();
            }
            self.trail.push_back((self.racer.kart.x, self.racer.kart.y));
        }
    }

    fn follow_laps(&mut self, sound: &mut Sound) {
        if let Some(practice) = &mut self.practice {
            if let Some(event) = practice.follow(&self.racer) {
                self.on_practice(event, sound);
            }
            return;
        }
        let laps = self.racer.laps();
        let lap = self.recorder.update(&self.racer);
        let Some(trial) = &mut self.trial else {
            if lap.is_some_and(|_| laps > 0) {
                if self.duel.is_some() {
                    self.on_duel_lap(sound);
                } else {
                    sound.play(Cue::Lap);
                }
            }
            return;
        };
        if let Some(event) = trial.update(&self.racer, !self.autopilot_on) {
            let before = std::mem::replace(&mut self.last, lap.clone());
            let best = self.best.as_ref().map(|best| best.lap.lap_time);
            if event.valid
                && best.is_none_or(|best| event.lap_time < best)
                && let Some(lap) = lap
            {
                self.best = Some(BestLap { lap, before });
            }
            self.on_lap(event, sound);
        }
    }

    // -- drawing ----------------------------------------------------------------------------

    /// Who or what is driving, as the panel calls it.
    fn mode_label(&self) -> &'static str {
        if self.autopilot_on {
            "Piloto automático"
        } else if self.duel.is_some() {
            "Duelo"
        } else if self.practice.is_some() {
            "Entrenar un tramo"
        } else if self.trial.is_some() {
            "Contrarreloj"
        } else {
            "Conducción libre"
        }
    }

    /// The race format over a view: the panel of the duel, countdown, banners and results. True
    /// once the results are up.
    fn draw_session(&mut self, canvas: &mut Surface, hud: &mut Hud, sign_y: Option<i32>) -> bool {
        let Some(session) = &self.session else {
            return false;
        };
        let finished = session.state() == State::Finished;
        if let Some(duel) = &self.duel
            && !finished
        {
            duel_hud::panel(canvas, hud, duel, self.duel_delta());
        }
        racehud::countdown(
            canvas,
            hud,
            i64::from(session.frame),
            i64::from(COUNTDOWN_FRAMES),
            60,
            sign_y.map(|_| COUNT_Y),
        );
        if let Some((medal, step)) = self.medal
            && let age = (self.steps - step) as f64 * DT
            && age < BANNER_SECONDS
        {
            // Of all that happens on the line, the medal is what does not happen every day.
            let look = match medal {
                Medal::Gold => GOLD,
                Medal::Silver => SILVER,
                Medal::Bronze => BRONZE,
            };
            racehud::banner(canvas, hud, medal.shout(), age, look, sign_y);
        } else if let (Some((banner, _)), Some(age)) = (session.banner, session.banner_age())
            && age < BANNER_SECONDS
        {
            let look = if banner.is_good() { GOLD } else { AMBER };
            racehud::banner(canvas, hud, banner.text(), age, look, sign_y);
        }
        if !finished {
            return false;
        }
        let rows = match &self.duel {
            Some(duel) => duel_hud::result_rows(duel, session.valid),
            None => self.result_rows(session),
        };
        let lines: Vec<(&str, u8)> = rows
            .iter()
            .map(|(text, ink)| (text.as_str(), *ink))
            .collect();
        let goals = self.goals();
        let what = Results {
            title: "Resultados",
            place: None,
            lines: &lines,
            goals: &goals,
        };
        let age = session.results_age();
        let next = self.ending.take();
        let mut next = next.unwrap_or_else(|| Choices::over(self.after_the_end()));
        let card = racehud::results(canvas, hud, &what, &mut next, age);
        self.ending = card.map(|_| next);
        card.is_some()
    }

    /// What can be done once it is over.
    fn after_the_end(&self) -> Vec<Choice> {
        let mut next = vec![Choice::Repeat];
        if self.can_compare() {
            next.push(Choice::Compare);
        }
        if self.options.from_menu {
            next.extend([Choice::NextTrack, Choice::Menu]);
        } else {
            next.push(Choice::Quit);
        }
        next
    }

    /// The rows of the results table with their colours.
    fn result_rows(&self, session: &TrialSession) -> Vec<(String, u8)> {
        let record = self.trial.as_ref().and_then(|trial| trial.record.as_ref());
        let record = record.map(|record| record.lap_time);
        let mut rows: Vec<(String, u8)> = session
            .result_lines(record)
            .into_iter()
            .map(|(text, row)| {
                let ink = match row {
                    Row::Best | Row::Record => ui::YELLOW,
                    Row::Dim => ui::STONE_LIGHT,
                    Row::Lap | Row::Total => ui::TEXT,
                };
                (text, ink)
            })
            .collect();
        if let Some(ai) = &self.rival {
            // With the other times, before what is said about them.
            let times = [("Total IA", ai.total()), ("Mejor IA", ai.best().lap_time)];
            let at = rows.len() - 1;
            rows.splice(
                at..at,
                times.map(|(name, time)| {
                    let time = fmt_clock(Some(time));
                    (format!("{name}  {time}"), ui::TEXT)
                }),
            );
            match self.medal_of(record) {
                Some(Medal::Gold) => {} // it is among the goals
                Some(medal) => {
                    rows.push((format!("Medalla: {}", medal.name()), medal_ink(medal)));
                }
                None => rows.push(("Sin medalla".to_owned(), ui::STONE_LIGHT)),
            }
            if let Some(worst) = self.losses().first() {
                let lost = ui::fmt_decimal(worst.lost, 2);
                let text = format!("La IA te saca {lost} s en tu peor tramo");
                rows.push((text, ui::TEXT));
            }
        } else if self.paths.is_some()
            && let Some(advice) = rival::advice(&self.track)
        {
            rows.push((advice.to_owned(), ui::STONE_LIGHT));
        }
        rows
    }

    /// Whether there are two laps to compare.
    fn can_compare(&self) -> bool {
        self.rival.is_some() && self.best.is_some()
    }

    /// The lap of the AI to compare the best one with: the first lap of both starts from
    /// standstill.
    fn matching_lap(&self) -> Option<(&BestLap, &Record)> {
        let best = self.best.as_ref()?;
        let laps = best.before.as_ref().map_or(0, |_| RIVAL_LAPS);
        Some((best, self.rival.as_ref()?.after(laps)))
    }

    /// Where the best lap loses time, the worst first.
    fn losses(&self) -> Vec<Stretch> {
        self.matching_lap().map_or(Vec::new(), |(best, ai)| {
            losses(&compare(&best.lap, ai, self.track.length))
        })
    }

    /// A record, the lives of a duel or the time of an attempt depend on what the player does.
    fn at_stake(&self) -> bool {
        self.trial.is_some() || self.duel.is_some() || self.practice.is_some()
    }

    /// Whether K changes between driving freely and against the clock.
    fn may_change_mode(&self) -> bool {
        !self.options.time_trial && self.duel.is_none() && self.practice.is_none()
    }

    /// The help or the menu over the game, if one is open.
    fn draw_over(&mut self, canvas: &mut Surface) {
        if self.show_help {
            let plate = self.help.take().unwrap_or_else(|| {
                let keys = &self.options.keys;
                let (steering, drifting) = (keys.steering(), keys.drifting());
                let mut rows: Vec<(&str, &str)> = HELP.to_vec();
                (rows[0].0, rows[1].0) = (&steering, &drifting);
                rows.retain(|(key, _)| {
                    !(self.at_stake() && NOT_AT_STAKE.contains(key)
                        || self.duel.is_some() && NOT_IN_A_DUEL.contains(key)
                        || *key == "K" && !self.may_change_mode())
                });
                let left = if rows.len() == HELP.len() {
                    HELP_LEFT
                } else {
                    rows.len().div_ceil(2)
                };
                help_plate(&rows, left)
            });
            draw_help(canvas, &plate);
            self.help = Some(plate);
        } else if let Some(pause) = &mut self.pause
            && !self.opening_settings
        {
            pause.draw_paused(canvas, &self.track.name);
        }
    }

    fn draw_3d(&mut self, canvas: &mut Surface, ctx: &Context) {
        let racer = &self.racer;
        let sparks = self.launch.sparks().unwrap_or(self.drift);
        let player = KartVisual {
            kart: racer.kart,
            ramp: self.options.kart_ramp,
            on_grass: racer.on_grass(),
            throttle: self.controls.1,
            drift: (!self.autopilot_on).then_some(sparks),
            ground: racer.level_z(),
            ..KartVisual::default()
        };
        let mut karts = vec![player.ahead(self.ahead)];
        karts.extend(self.ghost.visual.clone());
        karts.extend(self.rival_ghost.visual.clone());
        karts.extend(self.beginners.iter().filter_map(|g| g.visual.clone()));
        let Some(mut game) = self.game.take() else {
            return;
        };
        let dt = if self.stopped() {
            0.0
        } else {
            self.game_time(ctx)
        };
        if std::mem::take(&mut self.settle) {
            game.settle(&karts[0]);
        }
        let pose = game.update(&karts, 0, dt);
        game.show_rays(self.show_rays.then(|| &karts[0]));
        let mut extra = vec![self.track.name.clone()];
        if self.trial.is_some() {
            extra.push(toggle_text("Fantasma", self.show_ghost));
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
            push: push_ink(&self.drift),
            label: self.mode_label().to_owned(),
            extra,
            trial: self.trial_hud(),
            ..HudInfo::default()
        };
        if let Some(session) = &self.session {
            // The results say it all, and the panel of the duel says it before the start.
            info.lap_panel = match session.state() {
                State::Countdown => self.duel.is_none(),
                State::Racing => true,
                State::Finished => false,
            };
            info.label_panel = session.state() == State::Countdown || self.stopped();
        } else {
            info.lap_panel = self.practice.is_none(); // it has its own
            let (camera, variant) = (self.camera.short_name(), self.variant.name());
            let what = format!("{} {:?} {camera} {variant}", info.label, info.extra);
            info.label_in = self.data_in(what, ctx.now);
            info.label_panel = info.label_in > 0.0;
        }
        info.label_panel &= self.pause.is_none(); // the menu goes there
        game.draw(canvas, &pose, &karts, Some(info), ctx.dt, ctx.now);
        if let Some(practice) = &self.practice {
            practice_hud::panel(canvas, &mut game.hud, practice);
        }
        self.draw_session(canvas, &mut game.hud, None);
        if let Some(age) = self.wrong_way.age() {
            racehud::wrong_way(canvas, &mut game.hud, age, None);
        } else {
            racehud::tip(canvas, &mut game.hud, &self.tips, racehud::TIP_BOTTOM);
        }
        self.draw_over(canvas);
        game.finish(canvas, ctx.fps, ctx.now);
        self.game = Some(game);
    }

    /// How much of the data of the mode is in (0 to 1). After a while they leave, and come back
    /// when `what` they say changes or the game stops.
    fn data_in(&mut self, what: String, now: f64) -> f64 {
        let stopped = self.stopped();
        let said = self.data.take();
        let since = said.filter(|(said, _)| !stopped && *said == what);
        let since = since.map_or(now, |(_, since)| since);
        self.data = Some((what, since));
        ease_out((DATA_SECONDS + since - now) / DATA_LEAVE)
    }

    /// How long the last frame was in the game, which may go faster than the clock on the wall.
    fn game_time(&self, ctx: &Context) -> f64 {
        if ctx.interactive {
            ctx.dt * self.options.tempo
        } else {
            ctx.dt
        }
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
        self.follow_kart(self.game_time(ctx));
        let Some(mut above) = self.above.take() else {
            return;
        };
        let racer = &self.racer;
        let mut kart = racer.kart;
        kart.x += kart.vx * self.ahead;
        kart.y += kart.vy * self.ahead;
        let sparks = self.launch.sparks().unwrap_or(self.drift);
        let mut karts = vec![TopKart {
            drift: (!self.autopilot_on).then_some(&sparks),
            road: racer.level_z(),
            ..TopKart::new(kart, kart_color(self.options.kart_ramp))
        }];
        let ghosts = [&self.ghost, &self.rival_ghost].into_iter().zip(GHOST_INKS);
        let beginners = self.beginners.iter().map(|ghost| (ghost, GHOST_INKS[1]));
        karts.extend(ghosts.chain(beginners).filter_map(|(ghost, ink)| {
            let visual = ghost.visual.as_ref()?;
            Some(TopKart {
                road: visual.ground,
                ..TopKart::new(visual.kart, rgb(ink))
            })
        }));
        above.view.draw(
            canvas,
            &karts,
            self.focus,
            self.follow,
            self.trail.make_contiguous(),
        );
        above.hud.begin_frame();
        // Below the bar of the duel, which goes away at the end.
        let dueling = self.duel.as_ref().is_some_and(|duel| !duel.is_over());
        let top = if dueling { 27 } else { 3 };
        self.draw_blocks(canvas, &mut above.hud, top, ctx);
        let results_up = self.draw_session(canvas, &mut above.hud, Some(SIGN_Y));
        if let Some(age) = self.wrong_way.age() {
            racehud::wrong_way(canvas, &mut above.hud, age, Some(SIGN_Y));
        } else {
            racehud::tip(canvas, &mut above.hud, &self.tips, TIP_ABOVE);
        }
        if !results_up {
            self.draw_message(canvas, ctx.now);
        }
        self.draw_over(canvas);
        self.above = Some(above);
    }

    /// The data of the view from above: the lap on the left, the state on the right.
    fn draw_blocks(&mut self, canvas: &mut Surface, hud: &mut Hud, top: i32, ctx: &Context) {
        let racer = &self.racer;
        let trial = self.trial_hud();
        let mut rows: Vec<(&str, String, u8)> = Vec::new();
        // The panel of the duel and the results have the laps.
        if let Some(practice) = &self.practice {
            let (time, ink) = practice_hud::time(practice);
            rows.push(("INTENTO", practice.attempt.to_string(), ui::TEXT));
            rows.push(("TIEMPO", time, ink));
            rows.extend(practice_hud::rows(practice));
        } else if self.duel.is_none() && !self.finished() {
            let lap = match trial.and_then(|trial| trial.laps) {
                Some(laps) => format!("{}/{laps}", racer.laps() + 1),
                None => (racer.laps() + 1).to_string(),
            };
            rows.push(("VUELTA", lap, ui::TEXT));
            rows.push(("TIEMPO", fmt_clock(Some(racer.lap_time())), ui::TEXT));
        }
        if !self.at_stake() {
            let last = racer.lap_times.last().copied();
            let best = racer.best_lap();
            let gold = if best.is_some() {
                ui::YELLOW
            } else {
                ui::STONE
            };
            rows.push(("ÚLTIMA", fmt_clock(last), ui::STONE_LIGHT));
            rows.push(("MEJOR", fmt_clock(best), gold));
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
        if let Some(trial) = trial {
            let gap = trial
                .delta
                .map_or_else(|| "-:--,--".to_owned(), format_delta);
            let gold = if trial.record.is_some() {
                ui::YELLOW
            } else {
                ui::STONE
            };
            rows.push(("DIF.", gap, ui::TEXT));
            rows.push(("RÉCORD", fmt_clock(trial.record), gold));
            if let Some(goal) = trial.goal {
                rows.push(match goal.time {
                    Some(time) => (goal.name, fmt_clock(Some(time)), goal.ink),
                    None => ("Medalla", "Oro".to_owned(), goal.ink),
                });
            }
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
        let label = self.mode_label();
        let shown = self.data_in(format!("{label} {camera}"), ctx.now);
        if shown <= 0.0 {
            return;
        }
        let mut state = vec![
            (label.to_owned(), ui::YELLOW),
            (camera.to_owned(), ui::STONE_LIGHT),
        ];
        if let Some(fps) = ctx.fps.filter(|&fps| fps > 0.0) {
            state.push((format!("{fps:.0} fps"), ui::STONE_LIGHT));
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
        let out = (1.0 - shown) * f64::from(width + 3);
        let x = CANVAS_W - 3 - width + out.round_ties_even() as i32;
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

    /// The music that goes with this moment: none for the countdown and the results.
    fn music(&self) -> Music {
        match &self.session {
            None => Music::Race,
            Some(session) if session.state() == State::Racing => {
                Music::of_lap(session.lap_number(), session.laps)
            }
            Some(_) => Music::Silence,
        }
    }

    // -- pause, results and keys ------------------------------------------------------------

    fn finished(&self) -> bool {
        let session = self.session.as_ref();
        session.is_some_and(|session| session.state() == State::Finished)
    }

    /// Nothing moves: the game is paused or the help is open.
    fn stopped(&self) -> bool {
        self.pause.is_some() || self.show_help
    }

    /// Stop the game and ask what to do. Once it is over there is nothing to stop.
    fn pause_game(&mut self) {
        if self.pause.is_none() && !self.finished() {
            let settings = self.home.is_some();
            self.pause = Some(Choices::paused(settings, self.options.from_menu));
        }
    }

    fn leave(&mut self, wish: Option<Wish>, ctx: &mut Context) {
        if let Some(title) = self.previous_title.take() {
            ctx.window.title = title;
        }
        match wish {
            Some(wish) => ctx.close_for(wish),
            None => ctx.close(),
        }
    }

    fn choose(&mut self, choice: Choice, ctx: &mut Context) {
        match choice {
            Choice::Resume => self.pause = None,
            Choice::Restart | Choice::Repeat => {
                self.pause = None;
                self.restart();
            }
            Choice::Settings => self.opening_settings = true,
            Choice::Compare => self.compare(ctx),
            Choice::OtherTrack => self.leave(Some(Wish::OtherTrack), ctx),
            Choice::NextTrack => self.leave(Some(Wish::NextTrack), ctx),
            Choice::Rules => self.leave(Some(Wish::Rules), ctx),
            Choice::Quit | Choice::Menu => self.leave(None, ctx),
        }
    }

    /// The map of where the best lap wins and loses against the AI.
    fn compare(&mut self, ctx: &mut Context) {
        let Some((best, ai)) = self.matching_lap() else {
            return;
        };
        let mut map = LossesScreen::new(&self.track, &best.lap, ai);
        if let Some(home) = &self.home {
            let options = DriveOptions {
                track: self.track.clone(),
                camera: self.camera,
                variant: self.variant,
                from_above: self.from_above,
                ..self.options.clone()
            };
            map = map.with_practice(home, options, best.clone(), ai.clone());
            // The options can be changed from there too.
            self.settings_before = Some(Settings::load(&home.settings()));
        }
        ctx.open(Box::new(map));
    }

    /// The options, over the picture of the paused game.
    fn open_settings(&mut self, picture: &Surface, ctx: &mut Context) {
        if let Some(home) = &self.home {
            self.settings_before = Some(Settings::load(&home.settings()));
            let options = MenuScreen::options_over(home.clone(), picture.clone());
            ctx.open(Box::new(options));
        }
    }

    /// Take what the player has just changed in the options, and only that.
    fn take_settings(&mut self) {
        let (Some(before), Some(home)) = (self.settings_before.take(), &self.home) else {
            return;
        };
        let now = Settings::load(&home.settings());
        // V and C may have changed these two in the game.
        (self.options.variant, self.options.camera) = (self.variant, self.camera);
        self.options.take_changes(&before, &now);
        (self.variant, self.camera) = (self.options.variant, self.options.camera);
        if now.keys != before.keys {
            self.tips.keys = now.keys;
            self.help = None;
        }
        if now.tips_done != before.tips_done {
            self.tips = Tips::new(now.tips_done, now.keys);
        }
        if let Some(game) = &mut self.game {
            game.world.set_variant(self.variant);
            game.shakes = self.options.shakes;
            if game.camera() != self.camera {
                game.set_camera(self.camera);
            }
        }
    }

    fn key_down(&mut self, key: Key, ctx: &mut Context) {
        let finished = self.finished();
        let at_stake = self.at_stake();
        let duel = self.duel.is_some();
        match key {
            Key::Escape if finished => {
                ctx.sound.play(Cue::Back);
                self.leave(None, ctx);
            }
            Key::Escape | Key::Char('p') if !finished => {
                ctx.sound.play(Cue::Accept);
                self.pause_game();
            }
            // Too close to the keys that drive to do anything with something at stake.
            Key::Tab | Key::Char('1'..='3' | 'e' | 'n') if at_stake => {}
            Key::Char('r' | 'f' | 'i') if duel => {}
            Key::Char('k') if !self.may_change_mode() => {}
            Key::Char('r') => self.restart(),
            Key::Enter if finished => {
                ctx.sound.play(Cue::Accept);
                self.restart();
            }
            Key::Char('m') if finished && self.can_compare() => {
                ctx.sound.play(Cue::Accept);
                self.compare(ctx);
            }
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
            Key::Char('i') => {
                self.show_rival = !self.show_rival;
                if self.trial.is_some() {
                    let text = if self.rival.is_some() {
                        toggle_text("Fantasma de la IA", self.show_rival)
                    } else {
                        "La IA aún no sabe este circuito".to_owned()
                    };
                    self.notify(text);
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
            Key::Tab => self.set_autopilot(!self.autopilot_on),
            Key::Char('h') => self.show_help = true,
            _ => {}
        }
    }

    fn showcase(&mut self, key: &str) {
        let track = showcase_track(key).ok_or_else(|| format!("No existe el circuito «{key}»"));
        self.change_track(track);
    }
}

impl Activity for DriveScreen {
    fn opened(&mut self, ctx: &mut Context) {
        self.previous_title = Some(std::mem::replace(&mut ctx.window.title, TITLE.to_owned()));
    }

    fn resumed(&mut self, _ctx: &mut Context) {
        self.take_settings();
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if *event == Event::FocusLost {
            return self.pause_game();
        }
        if self.show_help {
            let closes = matches!(
                event,
                Event::KeyDown(Key::Escape | Key::Char('h'))
                    | Event::MouseDown(_, MouseButton::Left)
            );
            self.show_help = !closes;
            return;
        }
        let paused = self.pause.is_some();
        if let Some(choices) = self.pause.as_mut().or(self.ending.as_mut())
            && let Some(choice) = choices.event(event, &mut ctx.sound)
        {
            return self.choose(choice, ctx);
        }
        match *event {
            Event::KeyDown(Key::Escape | Key::Char('p')) if paused => {
                ctx.sound.play(Cue::Back);
                self.pause = None;
            }
            Event::KeyDown(Key::Char('h')) if paused => self.show_help = true,
            Event::KeyDown(key) if !paused => self.key_down(key, ctx),
            _ => {}
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        if let Some(duel) = &mut self.duel {
            if ctx.interactive {
                duel.follow();
            } else {
                duel.wait();
            }
        }
        // What the last frame spent building is not time to catch up with.
        let late = std::mem::take(&mut self.built);
        if !self.build_view(canvas, ctx) {
            return;
        }
        if !self.stopped() {
            // Without a player a frame is exactly one step.
            let steps = if ctx.interactive {
                let dt = if late { DT } else { self.game_time(ctx) };
                self.stepper.steps(dt)
            } else {
                1
            };
            self.ahead = self.stepper.left_over();
            for _ in 0..steps {
                self.physics_step(&ctx.input, &mut ctx.sound);
            }
            self.tips.save(self.home.as_ref());
            let sweep = (!self.autopilot_on).then_some(&self.drift);
            let ride = sound::ride_of(&self.racer, self.controls.1, sweep);
            ctx.sound.ride(ride);
            ctx.sound.music(self.music());
        }
        if let Some((text, since @ None)) = &mut self.message {
            *since = Some(ctx.now);
            if !self.from_above
                && let Some(game) = &mut self.game
            {
                game.notify(text.clone(), ctx.now);
            }
        }
        self.update_ghosts();
        if self.from_above {
            self.draw_above(canvas, ctx);
        } else {
            self.draw_3d(canvas, ctx);
        }
        if std::mem::take(&mut self.opening_settings) {
            self.open_settings(canvas, ctx);
        }
    }

    fn target_fps(&self) -> f64 {
        match &self.game {
            Some(game) if !self.from_above => game.target_fps(),
            _ => 1.0 / DT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::keys::Action;
    use crate::screens::viewer::help::RACE_ROWS;

    /// A key with a use on a screen where the player drives cannot be one to drive with too.
    #[test]
    fn the_keys_in_the_help_cannot_be_chosen_to_drive_with() {
        let rows = HELP.iter().skip(2).chain(RACE_ROWS.iter().skip(2));
        for (names, _) in rows {
            for name in names.split(' ') {
                // "Esc o P": the keys are in capitals.
                let mut letters = name.chars();
                let (Some(letter), None) = (letters.next(), letters.next()) else {
                    continue;
                };
                if !letter.is_lowercase() {
                    let key = Key::Char(letter.to_ascii_lowercase());
                    let taken = Keys::default().assign(Action::Brake, key);
                    assert!(taken.is_err(), "{names}");
                }
            }
        }
    }
}
