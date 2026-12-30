//! An editor on a copy of a circuit in a folder of its own, driven through a [`Stage`].

use std::cell::{Ref, RefCell, RefMut};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use kart_core::trackfile::TrackSpec;
use kart_render::surface::Surface;
use kartlab::app::{Activity, Context, Event, Key, MouseButton, Stage};
use kartlab::editor::{EditorApp, EditorOptions, new_track};

pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn shipped(name: &str) -> String {
    std::fs::read_to_string(repo().join(format!("tracks/{name}.json"))).expect("a shipped track")
}

pub fn shipped_spec(name: &str) -> TrackSpec {
    TrackSpec::from_json(&shipped(name)).expect("a shipped track reads")
}

/// A folder that is removed when the test ends.
pub struct Folder(PathBuf);

impl Folder {
    pub fn new() -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kartlab-editor-test-{}-{number}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(path.join("project/tracks")).expect("a test folder");
        Self(path)
    }

    /// The project the editor believes it is in.
    pub fn project(&self) -> PathBuf {
        self.0.join("project")
    }

    pub fn outside(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The editor stays reachable while the stage owns it.
struct Shared(Rc<RefCell<EditorApp>>);

impl Activity for Shared {
    fn opened(&mut self, ctx: &mut Context) {
        self.0.borrow_mut().opened(ctx);
    }
    fn resumed(&mut self, ctx: &mut Context) {
        self.0.borrow_mut().resumed(ctx);
    }
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        self.0.borrow_mut().event(event, ctx);
    }
    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        self.0.borrow_mut().frame(canvas, ctx);
    }
    fn can_quit(&mut self, ctx: &mut Context) -> bool {
        self.0.borrow_mut().can_quit(ctx)
    }
}

pub struct Session {
    pub stage: Stage,
    app: Rc<RefCell<EditorApp>>,
    pub folder: Folder,
}

impl Session {
    /// Edit `spec`, kept in `file` (a path inside the project, or anywhere).
    pub fn start(
        folder: Folder,
        spec: TrackSpec,
        file: Option<PathBuf>,
        options: EditorOptions,
    ) -> Self {
        let options = EditorOptions {
            root: folder.project(),
            ..options
        };
        Self::show(folder, EditorApp::new(spec, file, options))
    }

    fn show(folder: Folder, app: EditorApp) -> Self {
        let app = Rc::new(RefCell::new(app));
        let stage = Stage::new(Box::new(Shared(app.clone())), false);
        Self { stage, app, folder }
    }

    /// Open a file of the project as the menu does.
    pub fn open(folder: Folder, file: &str) -> Self {
        let options = EditorOptions {
            root: folder.project(),
            ..EditorOptions::default()
        };
        let app = EditorApp::open(&folder.project().join(file), options);
        Self::show(folder, app.expect("the file opens"))
    }

    /// A copy of a design saved in the project as `tracks/<name>.json`.
    pub fn file(name: &str, text: &str, options: EditorOptions) -> Self {
        let folder = Folder::new();
        let path = folder.project().join(format!("tracks/{name}.json"));
        std::fs::write(&path, text).expect("the copy is written");
        let spec = TrackSpec::load(&path).expect("the design reads");
        Self::start(folder, spec, Some(path), options)
    }

    pub fn shipped(name: &str) -> Self {
        Self::file(name, &shipped(name), EditorOptions::default())
    }

    pub fn design(spec: &TrackSpec) -> Self {
        Self::file("design", &spec.to_json(), EditorOptions::default())
    }

    /// The template for a new circuit, in no file yet.
    pub fn blank() -> Self {
        let options = EditorOptions {
            new: true,
            ..EditorOptions::default()
        };
        Self::start(Folder::new(), new_track(), None, options)
    }

    pub fn app(&self) -> Ref<'_, EditorApp> {
        self.app.borrow()
    }

    pub fn app_mut(&self) -> RefMut<'_, EditorApp> {
        self.app.borrow_mut()
    }

    pub fn spec(&self) -> TrackSpec {
        self.app().spec().clone()
    }

    pub fn path(&self) -> PathBuf {
        self.app()
            .path()
            .expect("the design has a file")
            .to_path_buf()
    }

    /// The file `tracks/<name>` of the project.
    pub fn track_file(&self, name: &str) -> PathBuf {
        self.folder.project().join("tracks").join(name)
    }

    pub fn message(&self) -> String {
        self.app().message().unwrap_or_default().to_owned()
    }

    pub fn codes(&mut self) -> Vec<&'static str> {
        self.frame();
        self.app()
            .analysis()
            .problems
            .iter()
            .map(|p| p.code)
            .collect()
    }

    pub fn valid(&mut self) -> bool {
        self.codes().is_empty()
    }

    pub fn frame(&mut self) {
        self.stage.frames(1);
    }

    pub fn event(&mut self, event: Event) {
        self.stage.event(&event);
    }

    pub fn key(&mut self, key: Key) {
        self.event(Event::KeyDown(key));
        self.event(Event::KeyUp(key));
    }

    pub fn key_with(&mut self, held: &[Key], key: Key) {
        for &modifier in held {
            self.event(Event::KeyDown(modifier));
        }
        self.key(key);
        for &modifier in held {
            self.event(Event::KeyUp(modifier));
        }
    }

    pub fn ctrl(&mut self, letter: char) {
        self.key_with(&[Key::Ctrl], Key::Char(letter));
    }

    pub fn typed(&mut self, text: &str) {
        self.event(Event::Text(text.to_owned()));
    }

    pub fn px(&self, x: f64, y: f64) -> (i32, i32) {
        let (sx, sy) = self.app().view().to_screen([x, y]);
        (sx.round_ties_even() as i32, sy.round_ties_even() as i32)
    }

    pub fn corner(&self, index: usize) -> (i32, i32) {
        let [x, y, _] = self.spec().corners[index];
        self.px(x, y)
    }

    pub fn midpoint(&self, edge: usize) -> (i32, i32) {
        let n = self.spec().corners.len();
        let (a, b) = (self.corner(edge), self.corner((edge + 1) % n));
        ((a.0 + b.0) / 2, (a.1 + b.1) / 2)
    }

    pub fn down(&mut self, pos: (i32, i32), button: MouseButton) {
        self.event(Event::MouseDown(pos, button));
    }

    pub fn up(&mut self, pos: (i32, i32), button: MouseButton) {
        self.event(Event::MouseUp(pos, button));
    }

    pub fn move_to(&mut self, pos: (i32, i32)) {
        self.event(Event::MouseMove(pos));
    }

    pub fn click_with(&mut self, pos: (i32, i32), button: MouseButton) {
        self.move_to(pos);
        self.down(pos, button);
        self.up(pos, button);
    }

    pub fn click(&mut self, pos: (i32, i32)) {
        self.click_with(pos, MouseButton::Left);
    }

    pub fn drag_with(&mut self, from: (i32, i32), to: (i32, i32), button: MouseButton) {
        self.move_to(from);
        self.down(from, button);
        for k in 1..=4 {
            let step = |a: i32, b: i32| {
                (f64::from(a) + f64::from((b - a) * k) / 4.0).round_ties_even() as i32
            };
            self.move_to((step(from.0, to.0), step(from.1, to.1)));
        }
        self.up(to, button);
    }

    pub fn drag(&mut self, from: (i32, i32), to: (i32, i32)) {
        self.drag_with(from, to, MouseButton::Left);
    }

    pub fn wheel(&mut self, pos: (i32, i32), notches: f64) {
        self.move_to(pos);
        self.event(Event::Wheel(pos, notches));
    }
}
