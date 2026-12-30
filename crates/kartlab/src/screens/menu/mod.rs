//! The main menu and every screen before a game.
//!
//! One activity. Its pages (the list, the options, the training, the pickers) take turns on the
//! canvas, over a 3D backdrop; a game is another activity that the menu opens on top of itself,
//! and when that one closes the menu is where it was.
//!
//! What the list opens is an [`Entry`](entries::Entry): the pages the player goes through before
//! it starts and what it starts. Some of them are in a submenu.

mod backdrop;
mod dialog;
mod entries;
mod hub;
mod kart;
mod launch;
mod list;
mod options;
mod raceoptions;
mod tracks;
mod train;
mod widgets;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use kart_core::track::Track;
use kart_render::surface::Surface;
use kart_render::ui::{self, rgb};
use kart_train::run::RunPaths;

use crate::app::{Activity, Context, Event, Key, MouseButton, Notches, Wish};
use crate::paths::Paths;
use crate::play::settings::Settings;
use crate::play::training::TrainingJob;
use crate::sound::{Cue, Music};
pub use launch::editor_options;

use backdrop::Backdrop;
use dialog::Dialog;
use entries::{AGAINST, ENTRIES, Flow, Step};
use hub::{Hub, Nav};
use tracks::Purpose;
use widgets::{Page, W};

/// The height of the strip at the top where the training line goes.
const STATUS_H: i32 = 10;
/// Printed when the program closes with a trainer still at work.
const STILL_TRAINING: &str =
    "El entrenamiento sigue en marcha. Para pararlo, abre el menú y pulsa Parar.";
const TITLE: &str = "KART LAB";

/// What `--open` takes.
pub fn entry_keys() -> [&'static str; ENTRIES.len()] {
    ENTRIES.each_ref().map(|entry| entry.key)
}

/// How the program that shows the folders of the runs is called.
pub type Opener = Box<dyn FnMut(&Path) -> io::Result<()>>;

/// What the menu is opened with.
pub struct MenuOptions {
    /// Go straight to the entry with this key (`--open`), with the last choices.
    pub open: Option<String>,
    /// With `open`: the circuit, instead of the last one.
    pub track: Option<String>,
    /// Integer scale and fullscreen of this session; the saved ones otherwise.
    pub scale: Option<u32>,
    pub fullscreen: bool,
    /// The 3D view behind the menu.
    pub backdrop: bool,
    /// The program a training runs: `kartlab` itself.
    pub trainer: PathBuf,
    pub opener: Opener,
    /// What the random circuits are drawn from.
    pub seed: u64,
}

impl Default for MenuOptions {
    fn default() -> Self {
        Self {
            open: None,
            track: None,
            scale: None,
            fullscreen: false,
            backdrop: true,
            trainer: std::env::current_exe().unwrap_or_else(|_| "kartlab".into()),
            opener: Box::new(open_folder),
            seed: 0,
        }
    }
}

/// Show a folder in the file manager of the system.
fn open_folder(path: &Path) -> io::Result<()> {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(program).arg(path).spawn()?;
    Ok(())
}

/// A part of the menu on top of another screen. It closes instead of going to the list.
enum Overlay {
    /// The options of a race, and then the race.
    Race,
    /// The options of the program, over the picture of a paused game.
    Options(Surface),
}

pub struct MenuScreen {
    hub: Hub,
    list: list::List,
    /// The page over the list, if any.
    page: Option<Box<dyn Page>>,
    backdrop: Option<Backdrop>,
    want_backdrop: bool,
    open: Option<(String, Option<String>)>,
    overlay: Option<Overlay>,
    /// The game on top of the menu, or the last one there was.
    played: Option<Flow>,
    wheel: Notches,
    frames: u64,
}

impl MenuScreen {
    pub fn new(paths: Paths, options: MenuOptions) -> Self {
        let open = options.open.clone().map(|key| (key, options.track.clone()));
        let want_backdrop = options.backdrop;
        Self {
            hub: Hub::new(paths, options),
            list: list::List::new(),
            page: None,
            backdrop: None,
            want_backdrop,
            open,
            overlay: None,
            played: None,
            wheel: Notches::default(),
            frames: 0,
        }
    }

    /// Only the options of the race, which is run on `track` against the AI of `run`. It closes
    /// after the race, or with Esc.
    pub fn race_against(paths: Paths, run: RunPaths, track: Arc<Track>) -> Self {
        let mut menu = Self::new(paths, MenuOptions::default());
        menu.overlay = Some(Overlay::Race);
        menu.hub.flow = Some(Flow {
            against: Some((run, track)),
            ..Flow::new(&AGAINST)
        });
        menu
    }

    /// Only the options of the program, over the picture of a paused game.
    pub fn options_over(paths: Paths, picture: Surface) -> Self {
        let options = MenuOptions {
            backdrop: false,
            ..MenuOptions::default()
        };
        let mut menu = Self::new(paths, options);
        menu.overlay = Some(Overlay::Options(picture));
        menu.page = Some(Box::new(options::OptionsPage::new(true)));
        menu
    }

    /// The name of what is on screen: `menu`, `kart`, `track`, `race`, `options` or `train`.
    pub fn page_name(&self) -> &'static str {
        self.page.as_ref().map_or("menu", |page| page.name())
    }

    /// What is chosen on a picker: the name of the colour or the key of the circuit.
    pub fn chosen(&self) -> Option<&str> {
        self.page.as_ref().and_then(|page| page.chosen())
    }

    /// The key of the line chosen in the list: that of its entry, `seguir`, `jugar` or `ia`.
    pub fn selected_entry(&self) -> &'static str {
        self.list.key_name()
    }

    /// The title and the text of the message on screen.
    pub fn message(&self) -> Option<(&str, &str)> {
        self.hub.dialog.as_ref().map(|dialog| dialog.said())
    }

    pub fn settings(&self) -> &Settings {
        &self.hub.settings
    }

    /// The training this menu launched or found running.
    pub fn job(&mut self) -> Option<&mut TrainingJob> {
        self.hub.job.as_mut()
    }

    /// The loading notice is up: a game is about to start.
    pub fn is_loading(&self) -> bool {
        self.hub.pending.is_some()
    }

    fn page_mut(&mut self) -> &mut dyn Page {
        match &mut self.page {
            Some(page) => page.as_mut(),
            None => &mut self.list,
        }
    }

    // -- moving between pages -------------------------------------------------------------

    /// Back to the list, or out if there is none.
    fn go_menu(&mut self, ctx: &mut Context) {
        if self.overlay.is_some() {
            return ctx.close();
        }
        self.hub.flow = None;
        self.page = None;
        self.hub.invalidate();
        self.list.refresh(&mut self.hub);
        self.list.enter(&self.hub);
    }

    /// The page of the current step of the flow, or the start of the game after the last one.
    fn show_step(&mut self, ctx: &mut Context) {
        let Some(flow) = &self.hub.flow else {
            return;
        };
        let Some(&step) = flow.entry.steps.get(flow.index) else {
            return self.finish(ctx);
        };
        let hub = &mut self.hub;
        let mut page: Box<dyn Page> = match step {
            Step::Kart => Box::new(kart::KartPage::new(hub)),
            Step::Track => Box::new(tracks::TrackPage::new(hub, Purpose::Play)),
            Step::EditTrack => Box::new(tracks::TrackPage::new(hub, Purpose::Edit)),
            Step::LearnTrack => Box::new(tracks::TrackPage::new(hub, Purpose::Learn)),
            Step::Race => Box::new(raceoptions::RacePage::new()),
            Step::Options => Box::new(options::OptionsPage::new(false)),
            Step::Train => Box::new(train::TrainPage::new(hub)),
        };
        page.enter(hub);
        self.page = Some(page);
    }

    /// The game that has just closed again, as the player wants it now.
    fn play_again(&mut self, mut flow: Flow, wish: Wish, ctx: &mut Context) {
        let steps = flow.entry.steps;
        let step = |wanted: &[Step]| steps.iter().position(|step| wanted.contains(step));
        let page = match wish {
            Wish::OtherTrack => step(&[Step::Track, Step::LearnTrack]),
            Wish::Rules => step(&[Step::Race]),
            Wish::NextTrack => {
                flow.track = tracks::following(&mut self.hub, &flow);
                None
            }
        };
        // Without a page to stop at, straight to the game.
        flow.index = page.unwrap_or(steps.len());
        self.hub.flow = Some(flow);
        self.show_step(ctx);
    }

    /// The first page of the flow again.
    fn restart_flow(&mut self, ctx: &mut Context) {
        if let Some(flow) = &mut self.hub.flow {
            flow.index = 0;
        }
        self.hub.invalidate();
        self.show_step(ctx);
    }

    fn finish(&mut self, ctx: &mut Context) {
        let Some(flow) = self.hub.flow.clone() else {
            return;
        };
        match flow.entry.launch {
            None => self.go_menu(ctx),
            Some(launch) if flow.entry.steps.is_empty() => launch::run(self, launch, &flow, ctx),
            Some(_) => self.hub.defer(launch::Pending::Entry(flow)),
        }
    }

    /// Go where the page wants. What is heard of it.
    fn follow(&mut self, ctx: &mut Context) -> Option<Cue> {
        let mut heard = None;
        while let Some(nav) = self.hub.nav.take() {
            heard = match nav {
                Nav::Back => Some(Cue::Back),
                Nav::Advance | Nav::Open(_) | Nav::Into(_) | Nav::Resume => Some(Cue::Accept),
                Nav::Leave | Nav::Quit => None,
            };
            match nav {
                Nav::Back => match &mut self.hub.flow {
                    Some(flow) if flow.index > 0 => {
                        flow.index -= 1;
                        self.show_step(ctx);
                    }
                    // From a submenu to the main list.
                    None if self.page.is_none() => self.list.show(None, &mut self.hub),
                    _ => self.go_menu(ctx),
                },
                Nav::Advance => {
                    if let Some(flow) = &mut self.hub.flow {
                        flow.index += 1;
                        self.show_step(ctx);
                    }
                }
                Nav::Open(index) => self.open_entry(index, ctx),
                Nav::Into(group) => self.list.show(Some(group), &mut self.hub),
                Nav::Resume => {
                    if let Some((flow, _)) = &self.hub.last_game {
                        self.hub.flow = Some(flow.clone());
                        self.show_step(ctx);
                    }
                }
                Nav::Leave => self.request_exit(ctx),
                Nav::Quit => ctx.quit(),
            }
        }
        heard
    }

    fn open_entry(&mut self, index: usize, ctx: &mut Context) {
        let entry = &ENTRIES[index];
        if let Some(reason) = self.hub.disabled_reason(entry) {
            return self.hub.say(entry.label, format!("{reason}."));
        }
        self.hub.flow = Some(Flow::new(entry));
        self.show_step(ctx);
    }

    /// `--open`: take what was chosen last time in the pickers, and stop at the first page that
    /// is a place to be in (options, training).
    fn open_direct(&mut self, key: &str, track: Option<String>, ctx: &mut Context) {
        let Some(index) = ENTRIES.iter().position(|entry| entry.key == key) else {
            return self
                .hub
                .say(TITLE, format!("No existe la entrada «{key}»."));
        };
        let entry = &ENTRIES[index];
        self.list.point_at(index, &mut self.hub);
        if let Some(reason) = self.hub.disabled_reason(entry) {
            return self.hub.say(entry.label, format!("{reason}."));
        }
        let mut flow = Flow::new(entry);
        while let Some(&step) = entry.steps.get(flow.index) {
            let settings = &self.hub.settings;
            match step {
                Step::Track => {
                    flow.track = track.clone().unwrap_or_else(|| settings.last_track.clone());
                    if flow.track == "random" {
                        flow.track = format!("random:{}", self.hub.random_seed);
                    }
                }
                Step::EditTrack => {
                    flow.track = track.clone().unwrap_or_else(|| tracks::NEW.to_owned());
                }
                Step::Race => {}
                Step::Kart | Step::Options | Step::Train | Step::LearnTrack => break,
            }
            flow.index += 1;
        }
        self.hub.flow = Some(flow);
        self.show_step(ctx);
    }

    /// Leave the program. With a training of ours running, ask what to do with it first.
    fn request_exit(&mut self, ctx: &mut Context) {
        if self.hub.may_leave() {
            ctx.quit();
        }
    }

    // -- the window -----------------------------------------------------------------------

    /// What was on top may have saved other settings: the options of its pause, or those of a
    /// race against the specialist. Those of the window that changed are for this session too.
    fn reload_settings(&mut self) {
        let hub = &mut self.hub;
        let saved = Settings::load(&hub.paths.settings());
        let before = std::mem::replace(&mut hub.settings, saved);
        if hub.settings.scale != before.scale {
            hub.scale = hub.settings.scale;
        }
        if hub.settings.fullscreen != before.fullscreen {
            hub.fullscreen = hub.settings.fullscreen;
        }
    }

    /// F11 is handled outside: notice it, and remember it for the next session.
    fn notice_fullscreen(&mut self, ctx: &Context) {
        if ctx.window.fullscreen != self.hub.fullscreen {
            self.hub.fullscreen = ctx.window.fullscreen;
            self.hub.settings.fullscreen = ctx.window.fullscreen;
            self.hub.save_settings();
        }
    }

    /// F9 too.
    fn notice_sound(&mut self, ctx: &Context) {
        if ctx.sound.is_on() != self.hub.sound {
            self.hub.sound = ctx.sound.is_on();
            self.hub.settings.sound = ctx.sound.is_on();
            self.hub.save_settings();
        }
    }

    fn apply_window(&self, ctx: &mut Context) {
        ctx.window.scale = self.hub.scale;
        ctx.window.fullscreen = self.hub.fullscreen;
    }

    fn apply_sound(&self, ctx: &mut Context) {
        let settings = &self.hub.settings;
        let wanted = (self.hub.sound, settings.sound_volume, settings.music_volume);
        let sound = &mut ctx.sound;
        if (sound.is_on(), sound.volume(), sound.music_volume()) != wanted {
            sound.set(wanted.0, wanted.1, wanted.2);
        }
    }

    /// What is marked, on the page and in the message over it.
    fn marks(&self) -> (usize, Option<usize>) {
        let page = self
            .page
            .as_ref()
            .map_or(&self.list as &dyn Page, |page| &**page);
        let dialog = self.hub.dialog.as_ref();
        (page.mark(), dialog.map(Dialog::mark))
    }

    // -- drawing --------------------------------------------------------------------------

    /// What goes over the backdrop: veil, page, training line, loading notice and dialog.
    fn draw_menu(&mut self, canvas: &mut Surface) {
        let (dim, status) = {
            let page = self.page_mut();
            (page.dim(), page.shows_status())
        };
        crate::panels::title::veil(canvas, dim);
        match &mut self.page {
            Some(page) => page.draw(canvas, &mut self.hub),
            None => self.list.draw(canvas, &mut self.hub),
        }
        if status {
            self.draw_status(canvas);
        }
        if self.hub.pending.is_some() {
            draw_loading(canvas, self.hub.t);
        }
        if let Some(dialog) = &self.hub.dialog {
            dialog.draw(canvas);
        }
    }

    /// The training line along the top edge, whatever page the player is on.
    fn draw_status(&mut self, canvas: &mut Surface) {
        let status = if self.hub.exit_when_stopped {
            "Guardando antes de salir…".to_owned()
        } else {
            self.hub.status_line()
        };
        if status.is_empty() {
            return;
        }
        canvas.fill_rect(
            kart_render::rect::Rect::new(0, 0, W, STATUS_H - 1),
            rgb(ui::NAVY),
        );
        ui::hline(canvas, 0, STATUS_H - 1, W, ui::NIGHT);
        ui::icon(canvas, ui::Icon::Play, 3, 2, ui::YELLOW);
        ui::text(canvas, &ui::ellipsize(&status, W - 18), 12, 2, ui::YELLOW);
    }
}

fn draw_loading(canvas: &mut Surface, t: f64) {
    let dots = ".".repeat(1 + (t * 3.0) as usize % 3);
    let label = format!("CARGANDO{dots}");
    let width = ui::measure(&label) + 16;
    let rect = kart_render::rect::Rect::new((W - width) / 2, 148, width, 13);
    ui::plate(canvas, rect, ui::NAVY);
    ui::text(canvas, &label, rect.x + 8, rect.y + 3, ui::YELLOW);
}

impl Activity for MenuScreen {
    fn opened(&mut self, ctx: &mut Context) {
        self.hub.sound = ctx.sound.is_on();
        self.hub.waits = !ctx.interactive;
        if let Some(overlay) = &self.overlay {
            (self.hub.scale, self.hub.fullscreen) = (ctx.window.scale, ctx.window.fullscreen);
            if let Overlay::Race = overlay {
                ctx.window.title = TITLE.to_owned();
                self.show_step(ctx);
            }
            return;
        }
        ctx.window.title = TITLE.to_owned();
        self.apply_window(ctx);
        // A trainer launched by an earlier session and still running is ours again.
        self.hub.job = TrainingJob::adopt(&self.hub.folders(), SystemTime::now());
        self.hub.invalidate();
        self.hub.find_last_game();
        self.list.show(None, &mut self.hub);
        self.list.enter(&self.hub);
        if self.want_backdrop && !ctx.interactive {
            self.backdrop = Some(Backdrop::new(&self.hub.settings, 1.0));
        }
        if let Some((key, track)) = self.open.take() {
            self.open_direct(&key, track, ctx);
        }
    }

    fn resumed(&mut self, ctx: &mut Context) {
        if self.overlay.is_some() {
            return ctx.close(); // the race is over
        }
        ctx.window.title = TITLE.to_owned();
        self.reload_settings();
        self.apply_window(ctx);
        self.hub.invalidate();
        self.list.refresh(&mut self.hub);
        if let (Some(wish), Some(flow)) = (ctx.take_wish(), self.played.take()) {
            return self.play_again(flow, wish, ctx);
        }
        // The page comes in again, as when it was opened.
        match &mut self.page {
            Some(page) => page.enter(&self.hub),
            None => self.list.enter(&self.hub),
        }
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        self.notice_fullscreen(ctx);
        self.notice_sound(ctx);
        if self.hub.pending.is_some() {
            return; // something is loading: input waits
        }
        let (marks, settings) = (self.marks(), self.hub.settings.clone());
        let mut answered = None;
        if let Event::MouseMove(pos) = *event {
            self.hub.mouse = pos;
        }
        if let Some(dialog) = &mut self.hub.dialog {
            if let Some(answer) = dialog.event(event) {
                self.hub.dialog = None;
                answered = Some(if answer.is_some() {
                    Cue::Accept
                } else {
                    Cue::Back
                });
                if let Some(action) = answer {
                    self.hub.act(action);
                }
            }
        } else {
            let page = match &mut self.page {
                Some(page) => page.as_mut(),
                None => &mut self.list,
            };
            let hub = &mut self.hub;
            match *event {
                Event::KeyDown(Key::F(11)) => {}
                Event::KeyDown(key) => page.key(key, hub),
                Event::MouseMove(pos) => page.motion(pos, hub),
                Event::MouseDown(pos, MouseButton::Left) => page.click(pos, hub),
                Event::Wheel(_, notches) => {
                    let whole = self.wheel.add(notches);
                    for _ in 0..whole.abs() {
                        page.wheel(whole > 0, hub);
                    }
                }
                _ => {}
            }
        }
        let heard = self.follow(ctx).or(answered).or_else(|| {
            let now = self.marks();
            if self.hub.pending.is_some() || now.1.is_some() && marks.1.is_none() {
                Some(Cue::Accept) // a button of the page
            } else {
                (now != marks || self.hub.settings != settings).then_some(Cue::Move)
            }
        });
        self.apply_window(ctx);
        self.apply_sound(ctx);
        if let Some(cue) = heard {
            ctx.sound.play(cue);
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        self.notice_fullscreen(ctx);
        self.notice_sound(ctx);
        ctx.sound.music(Music::Calm);
        self.hub.t += ctx.dt;
        self.frames += 1;
        if self.hub.update() {
            ctx.quit(); // it stopped and saved: now the menu can go
        }
        // With a player, the first frame is on screen before the 3D view is built.
        if self.want_backdrop && self.backdrop.is_none() && (self.frames > 1 || !ctx.interactive) {
            self.backdrop = Some(Backdrop::new(&self.hub.settings, 0.0));
        }
        let hidden = self.page_mut().hides_backdrop_kart();
        if let Some(backdrop) = &mut self.backdrop {
            backdrop.draw(canvas, &self.hub.settings, hidden, ctx.dt, self.hub.t);
        } else if let Some(Overlay::Options(picture)) = &self.overlay {
            canvas.blit(picture, 0, 0);
        } else {
            canvas.fill(rgb(ui::NIGHT));
        }
        self.draw_menu(canvas);
        // The game starts a frame after the one that showed the notice.
        if let Some(pending) = self.hub.pending.take_if(|pending| pending.shown) {
            launch::start(self, pending.what, ctx);
            self.follow(ctx);
        } else if let Some(pending) = &mut self.hub.pending {
            pending.shown = true;
        }
    }

    fn can_quit(&mut self, _ctx: &mut Context) -> bool {
        self.hub.pending = None;
        self.hub.may_leave()
    }
}

impl Drop for MenuScreen {
    fn drop(&mut self) {
        if self.overlay.is_none() && self.hub.training_alive() {
            eprintln!("{STILL_TRAINING}");
        }
    }
}
