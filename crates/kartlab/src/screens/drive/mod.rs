//! Driving by hand: free, against the clock, in a duel with an AI that learns or over one
//! stretch again and again. In the 3D view or from above.
//!
//! The screen has what is the same in all of them: the track, the kart and the views. What
//! belongs to one of them is in its [`Mode`], and only there.

mod above;
mod clock;
mod duel;
mod ghosts;
mod keys;
mod mode;
mod options;
mod over;
mod practice;
mod world;

use std::collections::VecDeque;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::drift::DriftState;
use kart_core::kart::DT;
use kart_core::race::{Racer, Start};
use kart_core::rng::Rng;
use kart_core::timetrial::{RecordStore, TimeTrial};
use kart_core::track::Track;
use kart_render::CANVAS_W;
use kart_render::palette::rgb;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out};
use kart_render::view::GameView;
use kart_render::visual::KartVisual;

use self::above::Above;
use self::clock::Clock;
use self::duel::DuelRace;
use self::ghosts::Ghost;
use self::mode::Mode;
pub use self::options::DriveOptions;
use crate::app::{Activity, Context, Event, Input, Key, MouseButton, Stepper};
use crate::panels::choices::Choices;
use crate::panels::overlays::toggle_text;
use crate::paths::Paths;
use crate::play::duel::Duel;
use crate::play::goals;
use crate::play::launch::Launch;
use crate::play::pilots;
use crate::play::practice::Practice;
use crate::play::rival::{self, LapRecorder, RivalLaps};
use crate::play::session::{COUNTDOWN_FRAMES, State, TrialSession};
use crate::play::settings::Settings;
use crate::play::tips::Tips;
use crate::play::wrongway::WrongWay;
use crate::screens::hands;
use crate::sound::{self, Cue, Music, Sound};

const TITLE: &str = "KART LAB: conducción libre";
/// The trail of the view from above: 4 s, a point every 3 physics steps.
const TRAIL_POINTS: usize = 80;
const TRAIL_EVERY: u64 = 3;
/// The data of the mode leave after this long (s) and take this long to leave.
const DATA_SECONDS: f64 = 4.0;
const DATA_LEAVE: f64 = 0.35;

/// The point of a kart that touches the wall of a bridge or of a tunnel.
pub fn wall_side(racer: &Racer) -> (f64, f64, f64) {
    let kart = &racer.kart;
    let (sin, cos) = kart.heading.sin_cos();
    let side = 0.6 * racer.position.lateral.signum();
    (kart.x - sin * side, kart.y + cos * side, racer.level_z())
}

pub struct DriveScreen {
    /// What the player has chosen, up to now. The track is the one being driven, with the line
    /// of its record.
    options: DriveOptions,
    mode: Mode,
    /// Where the runs of the AI are; `None` drives without it.
    paths: Option<Paths>,
    /// Where the settings are; `None`: they are not changed from here.
    home: Option<Paths>,
    store: RecordStore,
    racer: Racer,
    autopilot: Autopilot,
    /// Steering and throttle of the last step.
    controls: (f64, f64),
    drift: DriftState,
    launch: Launch,
    /// The laps of the AI on this track, once the clock has asked for them, if it can drive it.
    rival: Option<RivalLaps>,
    recorder: LapRecorder,
    rng: Rng,
    eval_index: usize,
    /// From above: follow the kart, or show the whole track.
    follow: bool,
    /// The menu over the game while it is paused.
    pause: Option<Choices>,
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
    /// An attempt has just started: the camera has to be behind the kart already.
    settle: bool,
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
    /// The plate with the keys of this mode, once it has been opened.
    help: Option<Surface>,
    previous_title: Option<String>,
}

impl DriveScreen {
    /// Records are read from and written to `paths.records()`.
    pub fn new(paths: &Paths, options: DriveOptions) -> Self {
        Self::with_store(paths, RecordStore::new(paths.records()), options)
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
        // Where there are no records: an old one would move the finish line, and the AI has
        // learned with the one of the circuit.
        let store = RecordStore::new(pilots::duel_folder(paths, &options.track));
        let mode = Mode::Duel(Box::new(DuelRace::new(duel)));
        Self::in_mode(paths, store, options, mode)
    }

    /// One stretch of the circuit again and again. Esc goes back to where it was opened from.
    pub fn with_practice(paths: &Paths, options: DriveOptions, practice: Practice) -> Self {
        let options = DriveOptions {
            autopilot: false,
            from_menu: false,
            ..options
        };
        let store = RecordStore::new(paths.records());
        let mode = Mode::Practice(Box::new(practice));
        let mut screen = Self::in_mode(paths, store, options, mode);
        screen.notify("R repite el intento, Esc pausa");
        screen
    }

    /// In a mode that lasts as long as the screen, and without the AI of the time trials.
    fn in_mode(paths: &Paths, store: RecordStore, options: DriveOptions, mode: Mode) -> Self {
        let options = DriveOptions {
            time_trial: false,
            ..options
        };
        let mut screen = Self::with_records(store, options);
        screen.home = Some(paths.clone());
        screen.mode = mode;
        screen.restart();
        screen
    }

    fn build(store: RecordStore, paths: Option<Paths>, options: DriveOptions) -> Self {
        let track = options.track.clone();
        let racer = Racer::new(track.clone(), Start::default());
        let autopilot = Autopilot::new(&track, &racer.params);
        let mut screen = Self {
            mode: Mode::Free,
            home: paths.clone(),
            paths,
            store,
            racer,
            autopilot,
            controls: (0.0, 0.0),
            drift: DriftState::default(),
            launch: Launch::default(),
            rival: None,
            recorder: LapRecorder::default(),
            rng: Rng::new(0),
            eval_index: 0,
            follow: true,
            pause: None,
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
            settle: false,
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
            options,
        };
        screen.load_track(track);
        if screen.options.time_trial {
            screen.start_the_clock();
        }
        screen
    }

    pub fn set_autopilot(&mut self, on: bool) {
        self.options.autopilot = on;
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

    /// What the player has chosen, with what the keys have changed since.
    pub fn options(&self) -> &DriveOptions {
        &self.options
    }

    pub fn track(&self) -> &Arc<Track> {
        &self.options.track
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
        self.options.autopilot
    }

    pub fn paused(&self) -> bool {
        self.pause.is_some()
    }

    pub fn help_open(&self) -> bool {
        self.show_help
    }

    /// The buttons under the results, once they are up.
    pub fn ending(&self) -> Option<&Choices> {
        self.mode.round()?.ending.as_ref()
    }

    pub fn from_above(&self) -> bool {
        self.options.from_above
    }

    pub fn trial(&self) -> Option<&TimeTrial> {
        self.mode.clock().map(|clock| &clock.trial)
    }

    pub fn session(&self) -> Option<&TrialSession> {
        self.mode.round().map(|round| &round.session)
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
        self.mode.duel().map(|race| &race.duel)
    }

    /// The stretch the player goes over, if this is what they do.
    pub fn practice(&self) -> Option<&Practice> {
        self.mode.practice()
    }

    /// The laps of the AI to beat, if it can drive this track.
    pub fn rival(&self) -> Option<&RivalLaps> {
        self.rival.as_ref()
    }

    /// The goals of the circuit, with the gold that comes with the record.
    pub fn goals(&self) -> Vec<goals::Goal> {
        let clock = self.mode.clock();
        clock.map_or(Vec::new(), |clock| clock.goals(self.rival.as_ref()))
    }

    /// The last message to the player.
    pub fn message(&self) -> Option<&str> {
        self.message.as_ref().map(|(text, _)| text.as_str())
    }

    // -- tracks, modes and restarts -----------------------------------------------------------

    fn load_track(&mut self, track: Arc<Track>) {
        // Records of the first version of the program need the line where it had it.
        let track = self.store.with_record_line(track);
        self.racer = Racer::new(track.clone(), Start::default());
        self.autopilot = Autopilot::new(&track, &self.racer.params);
        self.options.track = track;
        self.rival = None;
        self.game = None;
        self.above = None;
        self.restart();
    }

    /// A track picked with a key: it starts on its line.
    fn change_track(&mut self, track: Result<Arc<Track>, String>) {
        match track {
            Ok(track) => {
                self.options.start = (0.0, 0.0);
                self.load_track(track);
            }
            Err(problem) => self.notify(problem),
        }
    }

    /// From now on the laps count.
    fn start_the_clock(&mut self) {
        let track = &self.options.track;
        if self.rival.is_none()
            && let Some(paths) = &self.paths
        {
            // The AI drives its laps here (some hundredths of a second).
            let found = rival::find(paths, track, self.options.rival.as_ref());
            self.rival = found.map(|(_, laps)| laps);
        }
        let clock = Clock::new(track, &self.store, self.paths.as_ref());
        let greeting = clock.greeting(self.rival.as_ref(), self.paths.is_some());
        self.mode = Mode::Clock(Box::new(clock));
        self.help = None; // other keys
        self.restart();
        self.notify(greeting);
    }

    /// Back to driving around. The kart goes on where it is.
    fn stop_the_clock(&mut self) {
        self.mode = Mode::Free;
        self.help = None;
        self.notify(toggle_text("Contrarreloj", false));
    }

    fn restart(&mut self) {
        let (s, lateral) = self.options.start;
        let line = Start {
            s,
            lateral,
            ..Start::default()
        };
        self.racer.reset(match &mut self.mode {
            Mode::Practice(practice) => practice.begin(),
            _ => line,
        });
        match &mut self.mode {
            Mode::Free => {}
            Mode::Clock(clock) => {
                let by_hand = !self.options.autopilot;
                clock.restart(&self.racer, by_hand, self.options.race_format);
            }
            Mode::Duel(race) => race.restart(),
            Mode::Practice(_) => self.settle = true,
        }
        self.recorder.begin(&self.racer);
        self.ghost = Ghost::default();
        self.rival_ghost = Ghost::default();
        self.wall = sound::Contact::default();
        self.wrong_way = WrongWay::default();
        self.tips.restart();
        self.launch = Launch::default();
        self.drift.reset();
        self.focus = (self.racer.kart.x, self.racer.kart.y);
        self.trail.clear();
        self.steps = 0;
        if let Some(game) = &mut self.game {
            game.reset_cameras();
        }
    }

    // -- physics ------------------------------------------------------------------------------

    fn physics_step(&mut self, input: &Input, sound: &mut Sound) {
        if self.mode.practice().is_some_and(Practice::is_over) {
            self.restart();
        }
        let mut finished = false;
        if let Some(round) = self.mode.round_mut() {
            let session = &mut round.session;
            if let Some(beep) = sound::countdown(session.frame, COUNTDOWN_FRAMES) {
                sound.play(beep);
            }
            match session.advance() {
                State::Countdown => {
                    let left = COUNTDOWN_FRAMES + 1 - session.frame;
                    return self.wait_for_the_start(input, left, sound);
                }
                state => finished = state == State::Finished,
            }
        }
        // After the last lap the kart coasts.
        let mut manual = false;
        self.controls = if finished {
            (0.0, 0.0)
        } else if self.options.autopilot {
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

    /// A step of the countdown, with this many `left`.
    fn wait_for_the_start(&mut self, input: &Input, left: u32, sound: &mut Sound) {
        self.controls = (0.0, 0.0);
        // A button held through the countdown starts no drift until it is released.
        let hands = hands::controls(input, &self.options.keys);
        self.drift.hold = hands.drift;
        self.drift.reset();
        if !self.options.autopilot {
            self.tips.wait_for_the_start();
            if let Some(level) = self.launch.wait(hands.throttle > 0.0, left) {
                sound.play(Cue::Charge(level));
            }
        }
    }

    fn follow_goals(&mut self, before: &DriftState, sound: &mut Sound) {
        let Mode::Clock(clock) = &mut self.mode else {
            return;
        };
        let ai = self.rival.as_ref();
        if let Some((text, cue)) = clock.follow_goals(&self.racer, before, &self.drift, ai) {
            self.notify(text);
            if let Some(cue) = cue {
                sound.play(cue);
            }
        }
    }

    /// What a step does for the laps, or for the attempt at a stretch.
    fn follow_laps(&mut self, sound: &mut Sound) {
        if let Mode::Practice(attempt) = &mut self.mode {
            if let Some(event) = attempt.follow(&self.racer) {
                let (cue, text) = practice::react(attempt, event);
                sound.play(cue);
                if let Some(text) = text {
                    self.notify(text);
                }
            }
            return;
        }
        let by_hand = !self.options.autopilot;
        let lap = self.recorder.update(&self.racer);
        let ended = lap.is_some() && self.racer.laps() > 0;
        let news = match &mut self.mode {
            Mode::Clock(clock) => {
                let ai = self.rival.as_ref();
                clock.follow(&self.racer, by_hand, lap, self.steps, ai)
            }
            Mode::Duel(race) if ended => {
                let lap = self.racer.lap_times.last().expect("a lap was completed");
                Some(race.on_lap(*lap, by_hand))
            }
            _ => {
                if ended {
                    sound.play(Cue::Lap);
                }
                None
            }
        };
        if let Some((text, cue)) = news {
            self.notify(text);
            sound.play(cue);
        }
    }

    // -- the frame ----------------------------------------------------------------------------

    fn notify(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), None));
    }

    /// Nothing moves: the game is paused or the help is open.
    fn stopped(&self) -> bool {
        self.pause.is_some() || self.show_help
    }

    /// Who or what drives, as the panels call it.
    fn who_drives(&self) -> &'static str {
        if self.options.autopilot {
            "Piloto automático"
        } else {
            self.mode.name()
        }
    }

    /// The drift of the player's kart as it is seen, or its launch. The autopilot has none.
    fn sparks(&self) -> Option<DriftState> {
        let seen = self.launch.sparks().unwrap_or(self.drift);
        (!self.options.autopilot).then_some(seen)
    }

    /// The lap of the player, the rival and, in a duel, the beginners.
    fn ghosts(&self) -> impl Iterator<Item = &Ghost> {
        let beginners = self.mode.duel().map(|race| &race.beginners);
        [&self.ghost, &self.rival_ghost]
            .into_iter()
            .chain(beginners.into_iter().flatten())
    }

    /// How long the last frame was in the game, which may go faster than the clock on the wall.
    fn game_time(&self, ctx: &Context) -> f64 {
        if ctx.interactive {
            ctx.dt * self.options.tempo
        } else {
            ctx.dt
        }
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

    /// The music that goes with this moment: none for the countdown and the results.
    fn music(&self) -> Music {
        match self.session() {
            None => Music::Race,
            Some(session) if session.state() == State::Racing => {
                Music::of_lap(session.lap_number(), session.laps)
            }
            Some(_) => Music::Silence,
        }
    }

    /// Build the view in use, if it is not there yet. The 3D one takes long enough (100 to
    /// 250 ms) to say so first: false while the loading notice is up.
    fn build_view(&mut self, canvas: &mut Surface, ctx: &Context) -> bool {
        let track = &self.options.track;
        if self.options.from_above {
            if self.above.is_none() {
                let mut above = Above::new(track);
                for [from, to] in self.stretch() {
                    let (width, colour) = (practice::LINE_WIDTH, rgb(practice::LINE));
                    above.view.paint_line(from, to, width, colour);
                }
                self.above = Some(above);
            }
        } else if self.game.is_none() {
            if ctx.interactive && !self.loading {
                self.loading = true;
                canvas.fill(rgb(ui::NIGHT));
                Text::new(&format!("Cargando {}…", track.name))
                    .ink(ui::TEXT)
                    .center()
                    .draw(canvas, CANVAS_W / 2, 86);
                return false;
            }
            let (camera, variant) = (self.options.camera, self.options.variant);
            let mut game = GameView::new(track.clone(), camera, variant);
            game.diagnostics = self.diagnostics;
            game.shakes = self.options.shakes;
            for [from, to] in self.stretch() {
                let (width, ink) = (practice::LINE_WIDTH, practice::LINE);
                game.world.texture.line(from, to, width, ink);
            }
            self.game = Some(game);
            if let Mode::Duel(race) = &mut self.mode {
                race.clean_ground();
            }
            self.built = true;
        }
        self.loading = false;
        true
    }

    /// The lines on the road, if the player goes over a stretch.
    fn stretch(&self) -> Vec<[(f64, f64); 2]> {
        let attempt = self.mode.practice();
        attempt.map_or(Vec::new(), |attempt| practice::lines(attempt, self.track()))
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
        let ending = self
            .mode
            .round_mut()
            .and_then(|round| round.ending.as_mut());
        if let Some(choices) = self.pause.as_mut().or(ending)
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
        if let Mode::Duel(race) = &mut self.mode {
            if ctx.interactive {
                race.duel.follow();
            } else {
                race.duel.wait();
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
            let sweep = (!self.options.autopilot).then_some(&self.drift);
            let ride = sound::ride_of(&self.racer, self.controls.1, sweep);
            ctx.sound.ride(ride);
            ctx.sound.music(self.music());
        }
        if let Some((text, since @ None)) = &mut self.message {
            *since = Some(ctx.now);
            if !self.options.from_above
                && let Some(game) = &mut self.game
            {
                game.notify(text.clone(), ctx.now);
            }
        }
        self.update_ghosts();
        if self.options.from_above {
            self.draw_above(canvas, ctx);
        } else {
            self.draw_world(canvas, ctx);
        }
        if std::mem::take(&mut self.opening_settings) {
            self.open_settings(canvas, ctx);
        }
    }

    fn target_fps(&self) -> f64 {
        match &self.game {
            Some(game) if !self.options.from_above => game.target_fps(),
            _ => 1.0 / DT,
        }
    }
}
