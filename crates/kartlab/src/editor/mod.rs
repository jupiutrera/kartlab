//! Track editor with the mouse: draw a circuit, see it validated as it changes, save it as JSON.
//!
//! The design is the corner polygon of the track file (`TrackSpec`). The road on screen is the
//! loader's own centerline and the verdict is the validator's, with the offending corners and
//! sections highlighted.
//!
//! Crossings are made here too. When the road cuts itself and nothing declares the cut, the
//! panel offers `C` (or a click on the notice) to declare it at the real point. A crossing is
//! chosen with a click on its X; then `B` swaps level crossing and bridge, `O` picks the branch
//! that goes over and Del removes it. Dragging a corner moves the declared points with the real
//! cut; if the cut goes away the crossing stays and is shown in red with its reason. The start
//! line of these circuits is in the file, so it can be dragged too.
//!
//! A design with problems is saved as a draft (`files::DRAFTS`): the circuit that the game races
//! on stays as it was until the design is valid.

mod actions;
pub mod analysis;
mod canvas;
pub mod files;
mod input;
pub mod model;
mod overlays;
mod panel;
pub mod prompt;
mod slug;
mod trial;
pub mod viewport;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use kart_core::track::Track;
use kart_core::trackcheck::Analysis;
use kart_core::trackfile::{TrackFileError, TrackSpec};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::{CANVAS_H, CANVAS_W};

use crate::app::{Activity, Context, Event, MouseButton, Notches, Pointer};
use crate::play::aitimes::Answer;
use analysis::Checked;
pub use model::{EditorModel, new_track};
pub use prompt::{Purpose, TextPrompt};
pub use trial::TestDriver;
use trial::Trial;
pub use viewport::Viewport;

const TITLE: &str = "KART LAB: editor de circuitos";

const PANEL_W: i32 = 100;
/// The part of the canvas where the track is drawn, and the panel at its right.
const MAP: Rect = Rect::new(0, 0, CANVAS_W - PANEL_W, CANVAS_H);
const PANEL: Rect = Rect::new(CANVAS_W - PANEL_W, 0, PANEL_W, CANVAS_H);
/// Pitch of the figures in the panel.
const ROW: i32 = 8;
const PAD: i32 = 3;
const STATS_TOP: i32 = 47;
/// The AI tries a design that has not changed for this long (s).
const SETTLED: f64 = 0.3;

/// A screen that does something with a design, to be opened on top of the editor.
pub type TryOut = Box<dyn Fn(TrackSpec, Arc<Track>) -> Box<dyn Activity>>;

pub struct EditorOptions {
    /// A design that is not in its file yet: it is unsaved from the start.
    pub new: bool,
    /// The project folder: circuits go to its `tracks/`, and "save as" never leaves it.
    pub root: PathBuf,
    /// What F5 opens.
    pub try_out: Option<TryOut>,
    /// What F6 opens.
    pub learn: Option<TryOut>,
    /// The AI that tries every design. `None`: nobody does.
    pub driver: Option<TestDriver>,
}

impl Default for EditorOptions {
    fn default() -> Self {
        Self {
            new: false,
            root: PathBuf::from("."),
            try_out: None,
            learn: None,
            driver: None,
        }
    }
}

/// The tone of a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Ok,
    Error,
    Warn,
    Info,
}

struct Toast {
    text: String,
    tone: Tone,
    until: f64,
}

/// A button of the panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelButton {
    Narrower,
    Wider,
    PreviousScenery,
    NextScenery,
}

impl PanelButton {
    pub const ALL: [Self; 4] = [
        Self::Narrower,
        Self::Wider,
        Self::PreviousScenery,
        Self::NextScenery,
    ];

    pub fn rect(self) -> Rect {
        let (row, from_right) = match self {
            Self::Narrower => (3, 19),
            Self::Wider => (3, 9),
            Self::PreviousScenery => (4, 19),
            Self::NextScenery => (4, 9),
        };
        let x = PANEL.right() - PAD - from_right;
        Rect::new(x, STATS_TOP + row * ROW - 1, 9, ROW + 1)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Narrower | Self::PreviousScenery => "-",
            Self::Wider | Self::NextScenery => "+",
        }
    }
}

/// What the pointer is over on the map.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hover {
    Corner(usize),
    Crossing(usize),
    /// The start line, where it can be moved.
    Start,
    /// A side of the polygon and the world point on it nearest to the pointer.
    Edge(usize, [f64; 2]),
}

#[derive(Clone, Copy, Debug)]
enum Drag {
    Pan {
        last: (i32, i32),
    },
    /// `offset` is from the pointer to the corner, in metres, so that it does not jump.
    Corner {
        index: usize,
        offset: [f64; 2],
    },
    Start,
}

pub struct EditorApp {
    model: EditorModel,
    checked: Checked,
    /// The design changed since `checked`.
    stale: bool,
    path: Option<PathBuf>,
    /// What was saved last, or opened, is the draft of `path`.
    draft: bool,
    root: PathBuf,
    try_out: Option<TryOut>,
    learn: Option<TryOut>,
    trial: Option<Trial>,
    /// What the AI does on the design as drawn; `None` if nobody tries it.
    ai: Option<Answer>,
    /// When the design last changed.
    changed_at: f64,
    view: Viewport,
    /// Chosen corner and chosen crossing: at most one of the two.
    selected: Option<usize>,
    selected_crossing: Option<usize>,
    hover: Option<Hover>,
    mouse: Option<(i32, i32)>,
    drag: Option<(Drag, MouseButton)>,
    wheel: Notches,
    help: bool,
    prompt: Option<TextPrompt>,
    toast: Option<Toast>,
    /// Until when a second request to leave discards the changes.
    quit_armed_until: f64,
    /// That warning came from the window's close button.
    armed_from_window: bool,
    /// The rows of the list of problems as last drawn, and which problem each one is.
    issue_rows: Vec<(Rect, usize)>,
    title_before: String,
    /// The context's clock at the last event or frame.
    now: f64,
}

impl EditorApp {
    /// Edit `spec`, which is saved in `path` unless `options.new` says otherwise.
    pub fn new(spec: TrackSpec, path: Option<PathBuf>, options: EditorOptions) -> Self {
        let mut app = Self {
            checked: Checked::new(&spec),
            model: EditorModel::new(spec, !options.new),
            stale: false,
            path,
            draft: false,
            root: options.root,
            try_out: options.try_out,
            learn: options.learn,
            trial: options.driver.map(Trial::new),
            ai: None,
            changed_at: f64::NEG_INFINITY,
            view: Viewport::new(MAP.size()),
            selected: None,
            selected_crossing: None,
            hover: None,
            mouse: None,
            drag: None,
            wheel: Notches::default(),
            help: false,
            prompt: None,
            toast: None,
            quit_armed_until: f64::NEG_INFINITY,
            armed_from_window: false,
            issue_rows: Vec::new(),
            title_before: String::new(),
            now: 0.0,
        };
        app.fit_view();
        app
    }

    /// Edit the circuit in `file`. If it was left as a draft it goes on from there, and an undo
    /// goes back to the circuit as it was saved.
    pub fn open(file: &Path, options: EditorOptions) -> Result<Self, TrackFileError> {
        let circuit = files::circuit_of(file).unwrap_or_else(|| file.to_owned());
        let draft = files::draft_of(&circuit);
        if !draft.exists() {
            let spec = TrackSpec::load(&circuit)?;
            return Ok(Self::new(spec, Some(circuit), options));
        }
        let spec = TrackSpec::load(&draft)?;
        let saved = TrackSpec::load(&circuit).ok();
        let mut app = Self::new(spec, Some(circuit), options);
        app.draft = true;
        if let Some(saved) = saved {
            app.model = app.model.since(saved);
        }
        Ok(app)
    }

    pub fn model(&self) -> &EditorModel {
        &self.model
    }

    pub fn spec(&self) -> &TrackSpec {
        self.model.spec()
    }

    /// The verdict on the design as of the last frame.
    pub fn analysis(&self) -> &Analysis {
        &self.checked.analysis
    }

    /// What the AI does on the design as of the last frame.
    pub fn ai(&self) -> Option<Answer> {
        self.ai
    }

    /// The file of the circuit, whether or not the design is only its draft for now.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn is_draft(&self) -> bool {
        self.draft
    }

    pub fn view(&self) -> &Viewport {
        &self.view
    }

    pub fn selected(&self) -> Option<usize> {
        self.selected
    }

    pub fn selected_crossing(&self) -> Option<usize> {
        self.selected_crossing
    }

    pub fn prompt(&self) -> Option<&TextPrompt> {
        self.prompt.as_ref()
    }

    pub fn help_shown(&self) -> bool {
        self.help
    }

    /// The message on screen.
    pub fn message(&self) -> Option<&str> {
        self.toast.as_ref().map(|toast| toast.text.as_str())
    }

    /// The clickable rows of the list of problems, with the problem each one shows.
    pub fn issue_rows(&self) -> &[(Rect, usize)] {
        &self.issue_rows
    }

    pub fn corner_screen(&self, index: usize) -> (f64, f64) {
        let [x, y, _] = self.spec().corners[index];
        self.view.to_screen([x, y])
    }

    fn say(&mut self, text: impl Into<String>, tone: Tone, seconds: f64) {
        self.toast = Some(Toast {
            text: text.into(),
            tone,
            until: self.now + seconds,
        });
    }

    /// Call after any change to the design.
    fn changed(&mut self) {
        self.stale = true;
        self.changed_at = self.now;
        let (corners, crossings) = (self.spec().corners.len(), self.spec().crossings.len());
        self.selected = self.selected.filter(|&i| i < corners);
        self.selected_crossing = self.selected_crossing.filter(|&k| k < crossings);
        self.update_hover();
    }

    /// Bring the analysis up to date, before anything reads it.
    fn refresh(&mut self) {
        if std::mem::take(&mut self.stale) {
            self.checked = Checked::new(self.model.spec());
        }
    }

    /// Have the AI try a valid design once nobody is changing it.
    fn follow_trial(&mut self, interactive: bool) {
        let held = matches!(self.drag, Some((Drag::Corner { .. } | Drag::Start, _)));
        let settled = !held && (!interactive || self.now - self.changed_at >= SETTLED);
        let valid = self.checked.analysis.problems.is_empty();
        self.ai = self
            .trial
            .as_mut()
            .filter(|_| valid)
            .and_then(|trial| trial.follow(self.model.spec(), settled, interactive));
    }

    fn follow_window(&self, ctx: &mut Context) {
        let mark = if self.model.dirty() { "*" } else { "" };
        ctx.window.title = format!("{}{mark}, {TITLE}", self.spec().name);
        ctx.window.pointer = match (&self.drag, self.hover) {
            (Some(_), _) => Pointer::Move,
            (None, Some(Hover::Corner(_) | Hover::Crossing(_) | Hover::Start)) => Pointer::Hand,
            (None, Some(Hover::Edge(..))) => Pointer::Cross,
            (None, None) => Pointer::Arrow,
        };
    }
}

impl Activity for EditorApp {
    fn opened(&mut self, ctx: &mut Context) {
        self.now = ctx.now;
        self.title_before.clone_from(&ctx.window.title);
        self.follow_window(ctx);
        let opened = self.path.as_ref().filter(|_| !self.model.dirty());
        if self.draft && self.model.undo_depth() > 0 {
            let text = "Abierto el borrador. Ctrl + Z vuelve al circuito guardado";
            self.say(text, Tone::Info, 6.0);
        } else if let Some(path) = opened {
            let draft = self.draft.then(|| files::draft_of(path));
            let shown = files::short_path(draft.as_ref().unwrap_or(path), &self.root);
            self.say(format!("Abierto {shown}"), Tone::Info, 4.5);
        } else if self.model.dirty() {
            self.say("Clic en un borde para añadir esquinas", Tone::Info, 4.5);
        }
    }

    fn resumed(&mut self, ctx: &mut Context) {
        // Whatever was held or pointed at when the other screen opened is gone.
        self.mouse = ctx.input.mouse;
        if let Some(trial) = &mut self.trial {
            trial.forget();
        }
        // If the window was closed from the other screen, the warning is there to be read.
        if self.now > self.quit_armed_until {
            self.toast = None;
        }
        self.update_hover();
    }

    fn event(&mut self, event: &Event, ctx: &mut Context) {
        self.now = ctx.now;
        self.handle(event, ctx);
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        self.now = ctx.now;
        self.refresh();
        self.follow_trial(ctx.interactive);
        if self
            .toast
            .as_ref()
            .is_some_and(|toast| self.now >= toast.until)
        {
            self.toast = None;
        }
        canvas.set_clip(MAP);
        self.draw_map(canvas);
        canvas.reset_clip();
        self.draw_panel(canvas);
        self.draw_overlays(canvas);
        self.follow_window(ctx);
    }

    fn can_quit(&mut self, ctx: &mut Context) -> bool {
        self.now = ctx.now;
        self.allow_leaving(true)
    }
}
