//! The exhibition viewer: a title screen and the modes that show a run.
//!
//! The app owns the 3D view, the clock, the versions of the run and the keys that are the same
//! everywhere (camera, pause, slow motion...). Each mode is a [`Scene`] with its own karts and
//! panels.

mod attract;
pub mod help;
mod progression;
mod race;
mod scene;
mod versus;
mod watch;

use std::sync::Arc;
use std::time::Instant;

use kart_core::env::EnvConfig;
use kart_core::kart::{DT, KartState};
use kart_core::rng::Rng;
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{
    EVAL_TRACKS, eval_track, sample_train_seed, showcase_track, train_track,
};
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::palette::Variant;
use kart_render::rect::Rect;
use kart_render::sparks::push_ink;
use kart_render::surface::Surface;
use kart_render::ui;
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_train::run::RunPaths;

pub use attract::Attract;
pub use progression::Progression;
pub use race::Race;
pub use versus::Versus;
pub use watch::{Watch, bar};

use crate::app::{Activity, Context, Event, Key, MouseButton, Notches, Stepper, Wish};
use crate::panels::brain::{BrainPanel, Side};
use crate::panels::chart::{MetricsReader, RewardChart};
use crate::panels::choices::{Choice, Choices};
use crate::panels::overlays::{dim, draw_help, ease_in_out, toggle_text};
use crate::panels::title::{MenuEntry, TitleScreen};
use crate::paths::Paths;
use crate::play::drivers::format_steps;
use crate::play::keys::Keys;
use crate::play::rival;
use crate::play::runs::env_config;
use crate::play::settings::Settings;
use crate::play::standings::{Controls, RaceOptions};
use crate::play::swarm::pick_versions;
use crate::play::tips::{Learned, Tips};
use crate::play::versions::{Pick, VersionLibrary};
use crate::screens::hands;
use crate::screens::menu::MenuScreen;
use crate::screens::swarm::SwarmScreen;
use crate::sound::Cue;
use scene::{Scene, Shared, Shot};

/// S goes through these.
const SPEEDS: [f64; 3] = [1.0, 0.5, 0.25];
/// Black fades between scenes (s).
const FADE_OUT: f64 = 0.22;
const FADE_IN: f64 = 0.32;
/// The light changes slowly behind the title.
const TITLE_VARIANT_SECONDS: f64 = 22.0;
/// The title screen and M go through these; the race against the AI is opened on its own.
const MODES: [(Mode, MenuEntry); 3] = [
    (
        Mode::Watch,
        MenuEntry {
            key: "watch",
            name: "Ver a la IA",
            description: "Mira conducir a una versión",
        },
    ),
    (
        Mode::Race,
        MenuEntry {
            key: "race",
            name: "Carrera de versiones",
            description: "Las versiones corren juntas",
        },
    ),
    (
        Mode::Progression,
        MenuEntry {
            key: "progression",
            name: "Progresión",
            description: "Desde sin entrenar hasta la última",
        },
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// One version drives.
    Watch,
    /// Several versions race each other.
    Race,
    /// The versions one after another, from untrained to the last.
    Progression,
    /// The player against AI karts.
    Versus,
}

#[derive(Clone, Debug)]
pub struct ViewerOptions {
    pub run: RunPaths,
    pub track: Arc<Track>,
    /// `None`: the title screen.
    pub mode: Option<Mode>,
    /// Opened by the menu: Esc goes back to it instead of to the title screen.
    pub embedded: bool,
    /// `None`: every mode chooses its own.
    pub camera: Option<CameraKind>,
    pub variant: Variant,
    /// Steps of the version to start with, in [`Mode::Watch`].
    pub version: Option<u64>,
    /// Laps of the race of versions.
    pub laps: u32,
    /// The race against the AI.
    pub versus: RaceOptions,
    pub rays: bool,
    pub brain: bool,
    pub diagnostics: bool,
    /// Where the specialists are. With this, the race against the AI takes the rival of the
    /// circuit as [`rival::opponent`] says; without it, `run` races.
    pub pilots: Option<Paths>,
    /// Where the settings are; `None`: they are not changed from here.
    pub home: Option<Paths>,
    /// The menu opened the race against the AI, and can open it again on another circuit or with
    /// other options.
    pub from_menu: bool,
    /// How many times faster than the clock on the wall everything goes, for a player.
    pub tempo: f64,
    /// A blow shakes the camera.
    pub shakes: bool,
    /// What the player drives with, besides the arrows and Space.
    pub keys: Keys,
    /// What there is no need to tell the player.
    pub tips_done: Learned,
}

impl ViewerOptions {
    /// The title screen, with nothing chosen.
    pub fn new(run: RunPaths, track: Arc<Track>) -> Self {
        Self {
            run,
            track,
            mode: None,
            embedded: false,
            camera: None,
            variant: Variant::Day,
            version: None,
            laps: 2,
            versus: RaceOptions::default(),
            rays: false,
            brain: false,
            diagnostics: false,
            pilots: None,
            home: None,
            from_menu: false,
            tempo: 1.0,
            shakes: true,
            keys: Keys::default(),
            tips_done: Learned::ALL,
        }
    }

    /// With all that the player has chosen in the settings, except the options of the race.
    pub fn of_player(run: RunPaths, track: Arc<Track>, settings: &Settings) -> Self {
        Self {
            camera: settings.camera_kind(),
            variant: settings.light,
            tempo: settings.tempo.factor(),
            shakes: settings.shake,
            keys: settings.keys,
            tips_done: settings.tips_done,
            ..Self::new(run, track)
        }
    }
}

/// What is on screen: the title, over the best model driving, or one of the modes.
pub enum Show {
    Title(Attract),
    Watch(Watch),
    Race(Race),
    Progression(Progression),
    Versus(Versus),
}

impl Show {
    fn scene(&mut self) -> &mut dyn Scene {
        match self {
            Self::Title(scene) => scene,
            Self::Watch(scene) => scene,
            Self::Race(scene) => scene,
            Self::Progression(scene) => scene,
            Self::Versus(scene) => scene,
        }
    }

    pub fn mode(&self) -> Option<Mode> {
        match self {
            Self::Title(_) => None,
            Self::Watch(_) => Some(Mode::Watch),
            Self::Race(_) => Some(Mode::Race),
            Self::Progression(_) => Some(Mode::Progression),
            Self::Versus(_) => Some(Mode::Versus),
        }
    }
}

/// What happens at the darkest point of a fade.
#[derive(Clone, Copy)]
enum Then {
    Title,
    Mode(Mode),
    /// Something of the scene on screen: see [`Scene::faded`].
    Scene,
}

/// The panel, and the one of [`Mode::Watch`], for what this AI sees.
fn brain_panels(config: &EnvConfig) -> [BrainPanel; 2] {
    let panel = || BrainPanel::new(config.ray_count, config.ray_fov_deg, config.ray_range);
    [panel(), panel().with_sabotage_keys()]
}

struct Loading {
    track: Arc<Track>,
    /// The notice has been painted: the next frame may stop to build.
    shown: bool,
}

struct Fade {
    age: f64,
    /// `None` once done: only the way back from black is left.
    then: Option<Then>,
}

pub struct ViewerScreen {
    shared: Shared,
    show: Show,
    title: TitleScreen,
    title_since: f64,
    embedded: bool,
    camera_choice: Option<CameraKind>,
    /// The light the player chose; the title goes through the others on its own.
    variant: Variant,
    start_version: Option<u64>,
    rays: bool,
    brain: bool,
    /// The panel, and the one of [`Mode::Watch`], with the keys of the sabotage.
    brain_panels: [BrainPanel; 2],
    /// The panel has been switched on and has yet to slide in.
    brain_opening: bool,
    /// A track to build the view of, once the loading notice is on screen.
    loading: Option<Loading>,
    /// The last frame held the game up: its time is not to be caught up.
    stalled: bool,
    paused: bool,
    /// The menu over the race against the AI while it is paused.
    pause: Option<Choices>,
    home: Option<Paths>,
    /// The options open over the picture of the next frame.
    opening_settings: bool,
    /// The settings before the player went to change them.
    settings_before: Option<Settings>,
    tempo: f64,
    speed: usize,
    help_open: bool,
    /// The plate with the keys, once the help has been opened in this mode.
    help: Option<Surface>,
    keys: Keys,
    fade: Option<Fade>,
    stepper: Stepper,
    wheel: Notches,
    eval_index: Option<usize>,
    rng: Rng,
    /// Whether the run has been asked to close.
    closed: bool,
}

impl ViewerScreen {
    /// An error is a run or a track that cannot be shown, in words for the player.
    pub fn new(options: ViewerOptions) -> Result<Self, String> {
        let (run, notice) = match &options.pilots {
            Some(paths) if options.mode == Some(Mode::Versus) => {
                rival::opponent(paths, &options.track, options.run)
            }
            _ => (options.run, None),
        };
        let library = VersionLibrary::new(run.clone());
        if library.steps().is_empty() {
            return Err("Esta IA aún no tiene versiones guardadas.".to_owned());
        }
        if options.mode == Some(Mode::Versus) && options.track.flat_crossings() > 0 {
            return Err("La carrera no admite circuitos con cruces a nivel.".to_owned());
        }
        let config = env_config(&run)?;
        let mut metrics = MetricsReader::new(run.metrics());
        metrics.refresh();
        let brain_panels = brain_panels(&config);
        let mut game = GameView::new(
            options.track.clone(),
            options.camera.unwrap_or(CameraKind::Broadcast),
            options.variant,
        );
        game.diagnostics = options.diagnostics;
        game.shakes = options.shakes;
        game.since_opened(0.0);
        let shared = Shared {
            game,
            library,
            config,
            track: options.track,
            metrics,
            chart: RewardChart {
                size: (92, 56),
                log_x: true,
            },
            now: 0.0,
            laps: options.laps.max(1),
            versus: options.versus,
            controls: Controls::default(),
            tips: Tips::new(options.tips_done, options.keys),
            paused: false,
            interrupted: false,
            from_menu: options.from_menu,
            brain: options.brain,
            cues: Vec::new(),
        };
        let mut screen = Self {
            shared,
            show: Show::Title(Attract::default()),
            title: TitleScreen::new(MODES.iter().map(|&(_, entry)| entry).collect()),
            title_since: 0.0,
            embedded: options.embedded,
            camera_choice: options.camera,
            variant: options.variant,
            start_version: options.version,
            rays: options.rays,
            brain: options.brain,
            brain_panels,
            brain_opening: true,
            loading: None,
            stalled: false,
            paused: false,
            pause: None,
            home: options.home,
            opening_settings: false,
            settings_before: None,
            tempo: options.tempo,
            speed: 0,
            help_open: false,
            help: None,
            keys: options.keys,
            fade: None,
            stepper: Stepper::default(),
            wheel: Notches::default(),
            eval_index: None,
            rng: Rng::new(0),
            closed: false,
        };
        let mode = options.mode.or(options.embedded.then_some(Mode::Watch));
        match mode {
            Some(mode) => {
                if let Some(at) = MODES.iter().position(|&(m, _)| m == mode) {
                    screen.title.move_by(at as i32);
                }
                screen.enter_mode(mode);
            }
            None => screen.enter_title(),
        }
        if let Some(notice) = notice {
            screen.shared.notify(notice);
        }
        Ok(screen)
    }

    /// The run that is shown, or that races against the player on this track.
    pub fn run(&self) -> &RunPaths {
        &self.shared.library.run
    }

    /// The mode on screen, with its karts.
    pub fn show(&self) -> &Show {
        &self.show
    }

    pub fn show_mut(&mut self) -> &mut Show {
        &mut self.show
    }

    pub fn view(&self) -> &GameView {
        &self.shared.game
    }

    pub fn track(&self) -> &Arc<Track> {
        &self.shared.track
    }

    /// Steps of the versions there are.
    pub fn versions(&self) -> &[u64] {
        self.shared.library.steps()
    }

    /// What the followed kart and the others look like in the next frame.
    pub fn karts(&self) -> Vec<KartVisual> {
        self.shot().map_or_else(Vec::new, |shot| shot.karts)
    }

    /// The HUD of the next frame.
    pub fn hud_info(&self) -> Option<HudInfo> {
        self.shot().map(|shot| shot.info)
    }

    /// The entry of the title screen that is chosen.
    pub fn title_entry(&self) -> MenuEntry {
        self.title.entry()
    }

    pub fn paused(&self) -> bool {
        self.paused || self.pause.is_some()
    }

    /// How fast time goes: 1, 0.5 or 0.25.
    pub fn speed(&self) -> f64 {
        SPEEDS[self.speed]
    }

    pub fn help_open(&self) -> bool {
        self.help_open
    }

    /// The scene's shot, with what the HUD says in every mode.
    fn shot(&self) -> Option<Shot> {
        let mut shot = self.scene_shot()?;
        if !matches!(self.show, Show::Title(_)) {
            let extra = &mut shot.info.extra;
            if self.paused {
                extra.push("PAUSA".to_owned());
            }
            if self.speed != 0 {
                extra.push(format!("Cámara lenta: {}", speed_label(self.speed())));
            }
            extra.push("H: ayuda".to_owned());
            shot.info.label_panel &= self.pause.is_none(); // the menu goes there
        }
        Some(shot)
    }

    fn scene_shot(&self) -> Option<Shot> {
        match &self.show {
            Show::Title(scene) => scene.shot(&self.shared),
            Show::Watch(scene) => scene.shot(&self.shared),
            Show::Race(scene) => scene.shot(&self.shared),
            Show::Progression(scene) => scene.shot(&self.shared),
            Show::Versus(scene) => scene.shot(&self.shared),
        }
    }

    // -- changes of scene and of track -------------------------------------------------------

    fn enter_title(&mut self) {
        self.paused = false;
        self.show = Show::Title(Attract::default());
        self.title.open(self.shared.now);
        self.title_since = self.shared.now;
        self.place_camera();
    }

    fn enter_mode(&mut self, mode: Mode) {
        self.paused = false;
        self.shared.game.world.set_variant(self.variant);
        self.show = match mode {
            Mode::Watch => Show::Watch(Watch::new(&self.shared, self.start_version.take())),
            Mode::Race => Show::Race(Race::new(&self.shared)),
            Mode::Progression => Show::Progression(Progression::new(&self.shared)),
            Mode::Versus => Show::Versus(Versus::default()),
        };
        self.place_camera();
    }

    /// The camera the player chose, or the one of the scene, put on its kart at once.
    fn place_camera(&mut self) {
        let camera = self
            .camera_choice
            .unwrap_or_else(|| self.show.scene().default_camera(&self.shared));
        if self.shared.game.camera() != camera {
            self.shared.game.set_camera(camera);
        }
        self.shared.game.reset_cameras();
    }

    fn fade_to(&mut self, then: Then) {
        if let Some(pending) = self.fade.as_ref().and_then(|fade| fade.then) {
            self.arrive(pending); // the change asked for before still has to happen
        }
        self.fade = Some(Fade {
            age: 0.0,
            then: Some(then),
        });
    }

    fn arrive(&mut self, then: Then) {
        match then {
            Then::Title => self.enter_title(),
            Then::Mode(mode) => self.enter_mode(mode),
            Then::Scene => self.show.scene().faded(&mut self.shared),
        }
    }

    /// How black the screen is now; the change happens at the darkest point.
    fn advance_fade(&mut self, dt: f64) -> f64 {
        let Some(fade) = &mut self.fade else {
            return 0.0;
        };
        let age = fade.age;
        fade.age += dt;
        if age < FADE_OUT {
            return ease_in_out(age / FADE_OUT);
        }
        if let Some(then) = fade.then.take() {
            self.arrive(then);
        }
        if age < FADE_OUT + FADE_IN {
            return 1.0 - ease_in_out((age - FADE_OUT) / FADE_IN);
        }
        self.fade = None;
        0.0
    }

    /// Change to another track. With a player, a notice is shown first: building its view takes
    /// long enough to be noticed.
    fn change_track(&mut self, track: Result<Arc<Track>, String>, interactive: bool) {
        match track {
            Ok(track) if interactive => {
                self.loading = Some(Loading {
                    track,
                    shown: false,
                });
            }
            Ok(track) => self.switch_track(track),
            Err(error) => self.shared.notify(error),
        }
    }

    /// Build the view of a track, keeping how the player has set it, and start again on it.
    fn switch_track(&mut self, track: Arc<Track>) {
        let camera = self.camera_choice.unwrap_or(CameraKind::Broadcast);
        let mut game = GameView::new(track.clone(), camera, self.variant);
        game.world
            .set_light_mode(self.shared.game.world.light_mode());
        game.auto_light = self.shared.game.auto_light;
        game.diagnostics = self.shared.game.diagnostics;
        self.shared.game = game;
        self.shared.track = track;
        self.show.scene().restart(&mut self.shared);
        self.place_camera();
        let name = self.shared.track.name.clone();
        self.shared.notify(name);
    }

    // -- input ---------------------------------------------------------------------------------

    fn key(&mut self, key: Key, ctx: &mut Context) {
        if key == Key::F(3) {
            self.shared.game.diagnostics = !self.shared.game.diagnostics;
        } else if self.help_open {
            if matches!(key, Key::Escape | Key::Char('h') | Key::F(1)) {
                self.help_open = false;
            }
        } else if key == Key::Char('h') {
            (self.help_open, self.help) = (true, None);
        } else if matches!(self.show, Show::Title(_)) {
            self.title_key(key, ctx);
        } else {
            self.scene_key(key, ctx);
        }
    }

    fn title_key(&mut self, key: Key, ctx: &mut Context) {
        match key {
            Key::Escape => self.close(ctx),
            Key::Up | Key::Left | Key::Char('w' | 'a') => self.title.move_by(-1),
            Key::Down | Key::Right | Key::Char('s' | 'd' | 'm') => self.title.move_by(1),
            // A modifier or a function key alone starts nothing.
            Key::F(_) | Key::Other => {}
            key if key.is_modifier() => {}
            _ => self.start_chosen(),
        }
    }

    fn start_chosen(&mut self) {
        if self.fade.is_none() {
            let chosen = self.title.entry();
            if let Some(&(mode, _)) = MODES.iter().find(|(_, entry)| *entry == chosen) {
                self.fade_to(Then::Mode(mode));
            }
        }
    }

    /// The keys of the race against the AI that are not as in the other modes. True if this is one
    /// of them.
    fn race_key(&mut self, key: Key, ctx: &mut Context) -> bool {
        let Show::Versus(race) = &self.show else {
            return false;
        };
        match key {
            Key::Escape if race.is_over() => {
                ctx.sound.play(Cue::Back);
                self.close(ctx);
            }
            Key::Escape | Key::Char('p') => {
                if !race.is_over() {
                    ctx.sound.play(Cue::Accept);
                    self.pause_race();
                }
            }
            // The last one drifts; the others are too close to the keys that drive.
            Key::Char('r' | 'e' | 'n' | '1'..='3') | Key::Space => {}
            _ => return false,
        }
        true
    }

    /// Stop the race against the AI and ask what to do. The other modes only stand still when
    /// they are told to, and once the race is over there is nothing to stop.
    fn pause_race(&mut self) {
        if let Show::Versus(race) = &self.show
            && !race.is_over()
            && self.pause.is_none()
        {
            let settings = self.home.is_some();
            self.pause = Some(Choices::paused(settings, self.shared.from_menu));
        }
    }

    fn choose(&mut self, choice: Choice, ctx: &mut Context) {
        match choice {
            Choice::Resume => self.pause = None,
            Choice::Restart | Choice::Repeat => {
                self.pause = None;
                self.show.scene().restart(&mut self.shared);
                self.shared.game.reset_cameras();
            }
            Choice::Settings => self.opening_settings = true,
            Choice::OtherTrack => self.close_for(Wish::OtherTrack, ctx),
            Choice::NextTrack => self.close_for(Wish::NextTrack, ctx),
            Choice::Rules => self.close_for(Wish::Rules, ctx),
            Choice::Quit | Choice::Menu => self.close(ctx),
            Choice::Compare => {} // there are no laps of the AI to compare with
        }
    }

    /// The options, over the picture of the paused race.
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
        if now.light != before.light {
            self.variant = now.light;
            self.shared.game.world.set_variant(now.light);
        }
        if now.camera != before.camera {
            self.camera_choice = now.camera_kind();
            self.place_camera();
        }
        if now.tempo != before.tempo {
            self.tempo = now.tempo.factor();
        }
        if now.shake != before.shake {
            self.shared.game.shakes = now.shake;
        }
        if now.keys != before.keys {
            self.keys = now.keys;
            self.shared.tips.keys = now.keys;
        }
        if now.tips_done != before.tips_done {
            self.shared.tips = Tips::new(now.tips_done, now.keys);
        }
    }

    fn scene_key(&mut self, key: Key, ctx: &mut Context) {
        if self.race_key(key, ctx) {
            return;
        }
        if key == Key::Escape {
            // Back to whoever opened the viewer.
            if self.embedded {
                self.close(ctx);
            } else {
                self.fade_to(Then::Title);
            }
            return;
        }
        if key == Key::Char('m') {
            let mode = self.show.mode();
            if let Some(at) = MODES.iter().position(|&(m, _)| Some(m) == mode) {
                self.fade_to(Then::Mode(MODES[(at + 1) % MODES.len()].0));
            }
            return;
        }
        if key == Key::Char('j') && matches!(self.show, Show::Progression(_)) {
            return self.open_swarm(ctx);
        }
        if !self.show.scene().key(key, &mut self.shared) {
            self.common_key(key, ctx.interactive);
        }
    }

    /// Versions of the run all at once, on top of the viewer.
    fn open_swarm(&mut self, ctx: &mut Context) {
        let versions = pick_versions(self.shared.library.steps())
            .into_iter()
            .map(|steps| self.shared.library.load(Pick::Steps(steps)))
            .collect::<Result<Vec<_>, _>>();
        let track = self.shared.track.clone();
        let config = self.shared.config.clone();
        let swarm = versions
            .map_err(|_| "No se pudo cargar la IA".to_owned())
            .and_then(|versions| SwarmScreen::new(versions, track, config));
        match swarm {
            Ok(screen) => {
                ctx.sound.play(Cue::Accept);
                ctx.open(Box::new(screen));
            }
            Err(error) => self.shared.notify(error),
        }
    }

    /// The keys that do the same in every mode.
    fn common_key(&mut self, key: Key, interactive: bool) {
        match key {
            Key::Char('p') | Key::Space => self.paused = !self.paused,
            Key::Char('s') => {
                self.speed = (self.speed + 1) % SPEEDS.len();
                let text = if self.speed == 0 {
                    "Velocidad normal".to_owned()
                } else {
                    format!("Cámara lenta: {}", speed_label(self.speed()))
                };
                self.shared.notify(text);
            }
            Key::Char('r') => {
                self.show.scene().restart(&mut self.shared);
                self.shared.game.reset_cameras();
            }
            Key::Char('c') => {
                let next = self
                    .camera_choice
                    .unwrap_or_else(|| self.shared.game.camera())
                    .next();
                self.camera_choice = Some(next);
                self.shared.game.set_camera(next);
                self.shared.notify(format!("Cámara: {}", next.name()));
            }
            Key::Char('v') => {
                self.variant = self.shared.game.variant().next();
                self.shared.game.world.set_variant(self.variant);
                self.shared.notify(format!("Luz: {}", self.variant.name()));
            }
            Key::Char('g') => {
                self.rays = !self.rays;
                self.shared.notify(toggle_text("Sensores", self.rays));
            }
            Key::Char('b') => {
                self.brain = !self.brain;
                if self.brain {
                    self.brain_opening = true;
                }
                self.shared.notify(toggle_text("Cerebro", self.brain));
            }
            Key::Char('l') => {
                let on = !self.shared.game.world.light_mode();
                self.shared.game.auto_light = false;
                self.shared.game.world.set_light_mode(on);
                self.shared.notify(toggle_text("Modo ligero", on));
            }
            Key::Char('1') => self.change_track(showcase("harbor"), interactive),
            Key::Char('2') => self.change_track(showcase("canyon"), interactive),
            Key::Char('3') => self.change_track(showcase("plateau"), interactive),
            Key::Char('e') => {
                let index = self.eval_index.map_or(0, |i| (i + 1) % EVAL_TRACKS);
                self.eval_index = Some(index);
                self.change_track(eval_track(index), interactive);
            }
            Key::Char('n') => {
                let seed = sample_train_seed(&mut self.rng);
                let track = train_track(seed, &TrackParams::default());
                self.change_track(track, interactive);
            }
            _ => {}
        }
    }

    fn close(&mut self, ctx: &mut Context) {
        self.closed = true;
        ctx.close();
    }

    fn close_for(&mut self, wish: Wish, ctx: &mut Context) {
        self.closed = true;
        ctx.close_for(wish);
    }

    // -- the frame -----------------------------------------------------------------------------

    /// Look for new versions and metrics, and change the light behind the title.
    fn housekeeping(&mut self, dt: f64, interactive: bool) {
        if self.shared.library.refresh(dt) {
            self.shared.notify("Hay versiones nuevas");
        }
        if interactive {
            self.shared.metrics.refresh();
        }
        if matches!(self.show, Show::Title(_)) {
            let turns = ((self.shared.now - self.title_since) / TITLE_VARIANT_SECONDS) as usize;
            let wanted = (0..turns % Variant::ALL.len()).fold(self.variant, |v, _| v.next());
            if self.shared.game.variant() != wanted {
                self.shared.game.world.set_variant(wanted);
            }
        }
    }

    /// V(s) is only computed for the kart the panel shows, and only while it is open.
    fn follow_brain(&mut self) {
        let brain = self.brain && !matches!(self.show, Show::Title(_));
        let (drivers, focus) = self.show.scene().drivers();
        for (i, driver) in drivers.iter_mut().enumerate() {
            driver.set_tracking(brain && i == focus);
        }
    }

    fn draw_brain(&mut self, canvas: &mut Surface) {
        let start = Instant::now();
        let now = self.shared.game.since_opened(self.shared.now);
        let watching = matches!(self.show, Show::Watch(_));
        let scene = self.show.scene();
        let side = scene.brain_side();
        let (drivers, focus) = scene.drivers();
        let Some(driver) = drivers.get(focus).filter(|_| self.brain) else {
            self.shared.game.forget_time("cerebro");
            return;
        };
        let panel = &mut self.brain_panels[watching as usize];
        if std::mem::take(&mut self.brain_opening) {
            panel.open(now);
        }
        // On the left it goes under the lap panel; on the right, above the speed.
        let top = if side == Side::Left { 47 } else { 3 };
        let at = panel.position(canvas.rect(), side, top, 157, now);
        let hud = Some(&mut self.shared.game.hud);
        panel.draw(canvas, hud, at, &driver.brain());
        self.shared
            .game
            .time("cerebro", start.elapsed().as_secs_f64() * 1000.0);
    }

    fn draw(&mut self, canvas: &mut Surface, dt: f64, sim_dt: f64, black: f64, fps: Option<f64>) {
        let in_scene = !matches!(self.show, Show::Title(_));
        let shot = self.shot();
        let (karts, focus, info, driving) = match shot {
            Some(mut shot) => {
                let drift = shot.karts[shot.focus].drift.as_ref();
                shot.info.push = drift.and_then(push_ink);
                if self.brain {
                    // The brain panel goes in the place of one of these.
                    let info = &mut shot.info;
                    match self.show.scene().brain_side() {
                        Side::Left => info.minimap = false,
                        Side::Right => info.label_panel = false,
                    }
                }
                (shot.karts, shot.focus, shot.info, true)
            }
            None => (vec![self.parked()], 0, HudInfo::default(), false),
        };
        let ahead = self.stepper.left_over();
        let karts: Vec<KartVisual> = karts.into_iter().map(|kart| kart.ahead(ahead)).collect();
        let now = self.shared.now;
        let pose = self.shared.game.update(&karts, focus, sim_dt);
        let rays = self.rays && in_scene && driving;
        self.shared.game.show_rays(rays.then(|| &karts[focus]));
        let hud = (in_scene && driving).then_some(info);
        self.shared.game.draw(canvas, &pose, &karts, hud, dt, now);
        if in_scene {
            // First, so that the cards know where it is and are never under it.
            self.draw_brain(canvas);
            self.show.scene().overlays(canvas, &mut self.shared);
        } else {
            self.draw_title(canvas);
        }
        if let Some(loading) = &self.loading {
            draw_loading(canvas, &loading.track.name, now);
        }
        if self.help_open {
            let race = matches!(self.show, Show::Versus(_));
            let keys = &self.keys;
            let plate = self.help.get_or_insert_with(|| help::plate(race, keys));
            draw_help(canvas, plate);
        } else if let Some(pause) = &mut self.pause
            && !self.opening_settings
        {
            pause.draw_paused(canvas, &self.shared.track.name);
        }
        dim(canvas, black);
        self.shared.game.finish(canvas, fps, now);
    }

    /// A kart standing on the line, while there is nothing to drive.
    fn parked(&self) -> KartVisual {
        let (x, y, heading) = self.shared.track.pose_at(0.0, 0.0);
        KartVisual {
            kart: KartState {
                x,
                y,
                heading,
                ..KartState::default()
            },
            ..KartVisual::default()
        }
    }

    fn draw_title(&self, canvas: &mut Surface) {
        let steps = self.shared.library.steps();
        let first = match steps.first() {
            Some(0) | None => "sin entrenar".to_owned(),
            Some(&steps) => format_steps(steps),
        };
        let last = format_steps(steps.last().copied().unwrap_or_default());
        let count = ui::plural(steps.len() as u64, "versión", "versiones");
        let versions = format!("{count}, de {first} a {last} pasos");
        let hint = "↑↓ elegir, Intro empezar, H ayuda";
        self.title.draw(canvas, self.shared.now, &versions, hint);
    }
}

fn showcase(key: &str) -> Result<Arc<Track>, String> {
    showcase_track(key).ok_or_else(|| format!("No existe el circuito {key}"))
}

/// A small plate above the bottom edge, with dots that move.
fn draw_loading(canvas: &mut Surface, name: &str, now: f64) {
    let base = format!("Cargando {name}");
    let w = ui::measure(&format!("{base}...")) + 14;
    let (x, y) = ((canvas.width() - w) / 2, 140);
    ui::plate(canvas, Rect::new(x, y, w, 15), ui::NAVY);
    let dots = ".".repeat(1 + (now * 3.0) as usize % 3);
    ui::text(canvas, &format!("{base}{dots}"), x + 7, y + 4, ui::YELLOW);
}

fn speed_label(speed: f64) -> String {
    format!("{speed}×").replace('.', ",")
}

impl Activity for ViewerScreen {
    fn resumed(&mut self, _ctx: &mut Context) {
        self.take_settings();
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if self.closed {
            return;
        }
        if *event == Event::FocusLost {
            return self.pause_race();
        }
        if !self.help_open {
            let paused = self.pause.is_some();
            let ending = self.show.scene().ending();
            if let Some(choices) = self.pause.as_mut().or(ending)
                && let Some(choice) = choices.event(event, &mut ctx.sound)
            {
                return self.choose(choice, ctx);
            }
            if paused {
                match *event {
                    Event::KeyDown(Key::Escape | Key::Char('p')) => {
                        ctx.sound.play(Cue::Back);
                        self.pause = None;
                    }
                    Event::KeyDown(Key::Char('h')) => (self.help_open, self.help) = (true, None),
                    _ => {}
                }
                return;
            }
        }
        let in_scene = !matches!(self.show, Show::Title(_));
        match *event {
            Event::KeyDown(key) => self.key(key, ctx),
            Event::Wheel(_, notches) if in_scene && !self.help_open => {
                let whole = self.wheel.add(notches);
                if whole != 0 {
                    self.show.scene().wheel(whole, &mut self.shared);
                }
            }
            Event::MouseDown(pos, MouseButton::Left) => {
                if self.help_open {
                    self.help_open = false;
                } else if in_scene {
                    self.show.scene().click(pos, &mut self.shared);
                } else {
                    self.start_chosen();
                }
            }
            _ => {}
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        let mut dt = ctx.dt;
        if std::mem::take(&mut self.stalled) {
            dt = dt.min(DT);
        }
        if let Some(loading) = self.loading.take_if(|loading| loading.shown) {
            self.switch_track(loading.track);
            self.stalled = true;
        }
        self.shared.now += dt;
        let black = self.advance_fade(dt);
        self.housekeeping(dt, ctx.interactive);
        self.shared.controls = hands::controls(&ctx.input, &self.keys);
        self.shared.paused = self.paused();
        self.shared.interrupted = self.shared.paused || self.help_open;
        self.shared.brain = self.brain;
        if self.show.scene().update(&mut self.shared) {
            self.fade_to(Then::Scene);
        }
        self.follow_brain();
        let in_scene = !matches!(self.show, Show::Title(_));
        let stopped = in_scene && self.shared.interrupted;
        let sim_dt = if stopped {
            0.0
        } else if in_scene {
            let tempo = if ctx.interactive { self.tempo } else { 1.0 };
            dt * self.speed() * tempo
        } else {
            dt
        };
        let start = Instant::now();
        for _ in 0..self.stepper.steps(sim_dt) {
            if self.show.scene().step(&mut self.shared) {
                self.fade_to(Then::Scene);
            }
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        self.shared.game.time("simulación", ms);
        self.shared.tips.save(self.home.as_ref());
        for cue in self.shared.cues.drain(..) {
            ctx.sound.play(cue);
        }
        if !stopped {
            ctx.sound.music(self.show.scene().music());
        }
        if in_scene
            && !stopped
            && let Some(ride) = self.show.scene().ride()
        {
            ctx.sound.ride(ride);
        }
        self.draw(canvas, dt, sim_dt, black, ctx.fps);
        if let Some(loading) = &mut self.loading {
            loading.shown = true;
        }
        if std::mem::take(&mut self.opening_settings) {
            self.open_settings(canvas, ctx);
        }
    }

    fn target_fps(&self) -> f64 {
        self.shared.game.target_fps()
    }
}
