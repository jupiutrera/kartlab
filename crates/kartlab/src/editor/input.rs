//! Mouse and keyboard.

use kart_core::trackcheck::MAX_CORNERS;

use super::{Drag, EditorApp, Hover, MAP, PANEL, PanelButton, Tone};
use crate::app::{Context, Event, Key, MouseButton};

/// How near the pointer has to be, in canvas pixels.
const CORNER_PICK: f64 = 4.0;
const CROSSING_PICK: f64 = 4.0;
const START_PICK: f64 = 4.0;
const EDGE_PICK: f64 = 3.0;
/// One notch of the wheel over a corner (five times with Shift), and one key press (m).
const RADIUS_STEP: f64 = 2.0;
const WIDTH_STEP: f64 = 1.0;
const NUDGE_STEP: f64 = 1.0;
/// Grid of a drag with Ctrl held (m).
const SNAP_STEP: f64 = 5.0;
const ZOOM_KEY_FACTOR: f64 = 1.25;
const ZOOM_WHEEL_FACTOR: f64 = 1.15;

fn distance2(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)
}

fn floats((x, y): (i32, i32)) -> (f64, f64) {
    (f64::from(x), f64::from(y))
}

/// The point of the segment from `a` to `b` nearest to the pointer.
fn foot(pos: (f64, f64), a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length2 = dx * dx + dy * dy;
    let t = if length2 == 0.0 {
        0.0
    } else {
        (((pos.0 - a.0) * dx + (pos.1 - a.1) * dy) / length2).clamp(0.0, 1.0)
    };
    (a.0 + t * dx, a.1 + t * dy)
}

/// The nearest of `points` within `reach` of the pointer; the last one on a tie, which is the
/// one drawn on top.
fn nearest(pos: (f64, f64), points: impl Iterator<Item = (f64, f64)>, reach: f64) -> Option<usize> {
    let mut best = (None, reach * reach);
    for (i, point) in points.enumerate() {
        let away = distance2(point, pos);
        if away <= best.1 {
            best = (Some(i), away);
        }
    }
    best.0
}

impl EditorApp {
    pub(super) fn pick_corner(&self, pos: (i32, i32)) -> Option<usize> {
        let corners = (0..self.spec().corners.len()).map(|i| self.corner_screen(i));
        nearest(floats(pos), corners, CORNER_PICK)
    }

    /// The crossing whose X is under the pointer.
    fn pick_crossing(&self, pos: (i32, i32)) -> Option<usize> {
        let crosses = self.spec().crossings.iter();
        nearest(
            floats(pos),
            crosses.map(|&p| self.view.to_screen(p)),
            CROSSING_PICK,
        )
    }

    /// The side of the polygon under the pointer and the world point on it nearest to it.
    fn pick_edge(&self, pos: (i32, i32)) -> Option<(usize, [f64; 2])> {
        let pos = floats(pos);
        let n = self.spec().corners.len();
        let feet: Vec<(f64, f64)> = (0..n)
            .map(|i| foot(pos, self.corner_screen(i), self.corner_screen((i + 1) % n)))
            .collect();
        nearest(pos, feet.iter().copied(), EDGE_PICK).map(|i| (i, self.view.to_world(feet[i])))
    }

    /// Whether the start line is under the pointer. Only a circuit with crossings says where it
    /// goes; in the others it is always on the straightest stretch.
    fn on_start(&self, pos: (i32, i32)) -> bool {
        let Some(road) = &self.checked.road else {
            return false;
        };
        let start = road.start(self.spec());
        let ends = [&road.left, &road.right].map(|side| self.view.to_screen(side[start]));
        let line = foot(floats(pos), ends[0], ends[1]);
        !self.spec().crossings.is_empty()
            && nearest(floats(pos), [line].into_iter(), START_PICK).is_some()
    }

    pub(super) fn update_hover(&mut self) {
        let over = self
            .mouse
            .filter(|&pos| MAP.contains(pos) && self.drag.is_none() && !self.help);
        self.hover = over.and_then(|pos| {
            if let Some(k) = self.pick_crossing(pos) {
                Some(Hover::Crossing(k))
            } else if let Some(i) = self.pick_corner(pos) {
                Some(Hover::Corner(i))
            } else if self.on_start(pos) {
                Some(Hover::Start)
            } else {
                self.pick_edge(pos).map(|(i, at)| Hover::Edge(i, at))
            }
        });
    }

    pub(super) fn handle(&mut self, event: &Event, ctx: &mut Context) {
        if self.help {
            return self.help_event(event);
        }
        match *event {
            Event::KeyDown(key) => self.key(key, ctx),
            Event::KeyRepeat(key) => {
                if self.repeats(key, ctx.input.ctrl()) {
                    self.key(key, ctx);
                }
            }
            Event::Text(ref typed) => {
                if let Some(prompt) = &mut self.prompt {
                    prompt.insert(typed);
                }
            }
            Event::MouseDown(pos, button) => self.mouse_down(pos, button, ctx),
            Event::MouseMove(pos) => self.mouse_moved(pos, ctx.input.ctrl()),
            Event::MouseUp(pos, button) => {
                self.mouse = Some(pos);
                if self.drag.is_some_and(|(_, held)| held == button) {
                    self.end_drag();
                }
                self.update_hover();
            }
            Event::Wheel(pos, notches) => self.wheel(pos, notches, ctx.input.shift()),
            // The release will never arrive.
            Event::FocusLost => self.end_drag(),
            Event::KeyUp(_) => {}
        }
    }

    pub(super) fn show_help(&mut self, shown: bool) {
        self.help = shown;
        self.update_hover();
    }

    /// The help covers the map, so nothing reaches the design until it is closed.
    fn help_event(&mut self, event: &Event) {
        if let Event::MouseMove(pos) | Event::MouseDown(pos, _) = *event {
            self.mouse = Some(pos);
        }
        let closes = matches!(
            event,
            Event::KeyDown(Key::Escape | Key::Char('h')) | Event::MouseDown(_, MouseButton::Left)
        );
        if closes {
            self.show_help(false);
        }
    }

    /// Whether holding the key down does it again and again. Nothing that deletes, toggles or
    /// leaves does.
    fn repeats(&self, key: Key, ctrl: bool) -> bool {
        if self.prompt.is_some() {
            return key == Key::Backspace;
        }
        match key {
            Key::Left | Key::Right | Key::Up | Key::Down | Key::PageUp | Key::PageDown => true,
            Key::Char('z' | 'y') => ctrl,
            Key::Char('+' | '=' | '-' | 'd') => true,
            _ => false,
        }
    }

    fn end_drag(&mut self) {
        if let Some((Drag::Corner { .. } | Drag::Start, _)) = self.drag.take() {
            self.model.end_drag();
            self.changed();
        }
    }

    fn mouse_down(&mut self, pos: (i32, i32), button: MouseButton, ctx: &Context) {
        self.mouse = Some(pos);
        if self.prompt.is_some() || self.drag.is_some() {
            return; // one gesture at a time
        }
        if PANEL.contains(pos) {
            if button == MouseButton::Left {
                self.panel_click(pos);
            }
            return;
        }
        let pan = (Drag::Pan { last: pos }, button);
        match button {
            MouseButton::Middle => self.drag = Some(pan),
            MouseButton::Left if ctx.input.is_down(Key::Space) => self.drag = Some(pan),
            // What a left click would choose is removed.
            MouseButton::Right => {
                if let Some(k) = self.pick_crossing(pos) {
                    self.remove_crossing(k);
                } else if let Some(i) = self.pick_corner(pos) {
                    self.delete_corner(i);
                }
            }
            MouseButton::Left => self.press_on_map(pos),
        }
    }

    fn press_on_map(&mut self, pos: (i32, i32)) {
        if let Some(k) = self.pick_crossing(pos) {
            (self.selected_crossing, self.selected) = (Some(k), None);
        } else if let Some(index) = self.pick_corner(pos) {
            (self.selected, self.selected_crossing) = (Some(index), None);
            let [wx, wy] = self.view.to_world(floats(pos));
            let [cx, cy, _] = self.spec().corners[index];
            self.model.begin_drag();
            let offset = [cx - wx, cy - wy];
            self.drag = Some((Drag::Corner { index, offset }, MouseButton::Left));
        } else if self.on_start(pos) {
            (self.selected, self.selected_crossing) = (None, None);
            self.model.begin_drag();
            self.drag = Some((Drag::Start, MouseButton::Left));
        } else if let Some((edge, [x, y])) = self.pick_edge(pos) {
            if self.spec().corners.len() >= MAX_CORNERS {
                let text = format!("Como máximo {MAX_CORNERS} esquinas");
                return self.say(text, Tone::Warn, 4.5);
            }
            let index = self.model.insert_corner(edge, x, y);
            (self.selected, self.selected_crossing) = (Some(index), None);
            let offset = [0.0; 2];
            self.drag = Some((Drag::Corner { index, offset }, MouseButton::Left));
            self.changed();
        } else {
            (self.selected, self.selected_crossing) = (None, None);
            self.drag = Some((Drag::Pan { last: pos }, MouseButton::Left));
        }
    }

    fn mouse_moved(&mut self, pos: (i32, i32), snap: bool) {
        self.mouse = Some(pos);
        match self.drag {
            None => self.update_hover(),
            Some((Drag::Pan { last }, button)) => {
                self.view
                    .pan(f64::from(pos.0 - last.0), f64::from(pos.1 - last.1));
                self.drag = Some((Drag::Pan { last: pos }, button));
            }
            Some((Drag::Corner { index, offset }, _)) => {
                let [wx, wy] = self.view.to_world(floats(pos));
                let (mut x, mut y) = (wx + offset[0], wy + offset[1]);
                if snap {
                    let grid = |v: f64| (v / SNAP_STEP).round_ties_even() * SNAP_STEP;
                    (x, y) = (grid(x), grid(y));
                }
                if self.model.move_corner(index, x, y) {
                    self.changed();
                }
            }
            Some((Drag::Start, _)) => {
                let [x, y] = self.view.to_world(floats(pos));
                if self.model.move_start(x, y) {
                    self.changed();
                }
            }
        }
    }

    fn wheel(&mut self, pos: (i32, i32), notches: f64, shift: bool) {
        self.mouse = Some(pos);
        if self.prompt.is_some() || !MAP.contains(pos) || notches == 0.0 {
            return;
        }
        if let Some(corner) = self.pick_corner(pos) {
            (self.selected, self.selected_crossing) = (Some(corner), None);
            let whole = self.wheel.add(notches);
            if whole != 0 {
                let step = RADIUS_STEP * if shift { 5.0 } else { 1.0 };
                let radius = self.spec().corners[corner][2] + step * f64::from(whole);
                self.model.set_radius(corner, radius, self.now);
                self.changed();
            }
        } else {
            self.view
                .zoom_at(floats(pos), ZOOM_WHEEL_FACTOR.powf(notches));
            self.update_hover();
        }
    }

    fn panel_click(&mut self, pos: (i32, i32)) {
        if let Some(button) = PanelButton::ALL.iter().find(|b| b.rect().contains(pos)) {
            let (width, seed) = (self.spec().width, self.spec().decoration_seed as i64);
            match button {
                PanelButton::Narrower => self.model.set_width(width - WIDTH_STEP, self.now),
                PanelButton::Wider => self.model.set_width(width + WIDTH_STEP, self.now),
                PanelButton::PreviousScenery => self.model.set_seed(seed - 1, self.now),
                PanelButton::NextScenery => self.model.set_seed(seed + 1, self.now),
            };
            return self.changed();
        }
        let row = self.issue_rows.iter().find(|(rect, _)| rect.contains(pos));
        let Some(&(_, index)) = row else { return };
        self.refresh();
        let Some(problem) = self.checked.analysis.problems.get(index).cloned() else {
            return;
        };
        if problem.is_cut() {
            // The notice offers the crossing: a click on it makes it.
            self.make_crossing(problem.points.first().copied());
        } else {
            self.focus(&problem);
            // The list cuts long messages: show it all.
            self.say(problem.message, Tone::Error, 8.0);
        }
    }

    fn key(&mut self, key: Key, ctx: &mut Context) {
        if self.prompt.is_some() {
            return self.prompt_key(key);
        }
        if self.drag.is_some() && key != Key::Escape {
            return; // the corner under the mouse must not change under it
        }
        let (ctrl, shift) = (ctx.input.ctrl(), ctx.input.shift());
        let (width, seed) = (self.spec().width, self.spec().decoration_seed as i64);
        match key {
            Key::Escape => self.leave(ctx),
            Key::Char('h') => self.show_help(true),
            Key::Char('s') if ctrl && shift => self.open_save_as(),
            Key::Char('s') if ctrl => {
                self.save(None);
            }
            Key::Char('z') if ctrl && !shift => self.undo(),
            Key::Char('z' | 'y') if ctrl => self.redo(),
            Key::Delete | Key::Backspace => self.delete_key(),
            Key::Char('c') if !ctrl => self.make_crossing(None),
            Key::Char('b') if !ctrl => self.toggle_bridge(),
            Key::Char('o') if !ctrl => self.flip_bridge(),
            Key::Char('+' | '=') => self.zoom_keys(ZOOM_KEY_FACTOR),
            Key::Char('-') => self.zoom_keys(1.0 / ZOOM_KEY_FACTOR),
            Key::Char('f') => self.fit_view(),
            Key::PageUp => {
                self.model.set_width(width + WIDTH_STEP, self.now);
                self.changed();
            }
            Key::PageDown => {
                self.model.set_width(width - WIDTH_STEP, self.now);
                self.changed();
            }
            Key::Char('d') => {
                self.model
                    .set_seed(seed + if shift { -1 } else { 1 }, self.now);
                self.changed();
            }
            Key::F(2) => self.open_rename(),
            Key::F(5) | Key::Char('t') => self.try_out(ctx),
            Key::F(6) => self.learn(ctx),
            Key::Left | Key::Right | Key::Up | Key::Down => {
                let Some(corner) = self.selected else { return };
                let step = NUDGE_STEP * if shift { 10.0 } else { 1.0 };
                let (dx, dy) = match key {
                    Key::Left => (-step, 0.0),
                    Key::Right => (step, 0.0),
                    Key::Up => (0.0, step),
                    _ => (0.0, -step),
                };
                self.model.nudge_corner(corner, dx, dy, self.now);
                self.changed();
            }
            _ => {}
        }
    }

    /// Del removes what is under the pointer first, then whatever is chosen.
    fn delete_key(&mut self) {
        let crossing = match self.hover {
            Some(Hover::Crossing(k)) => Some(k),
            Some(Hover::Corner(i)) => return self.delete_corner(i),
            _ => self.selected_crossing,
        };
        if let Some(k) = crossing {
            self.remove_crossing(k);
        } else if let Some(i) = self.selected {
            self.delete_corner(i);
        }
    }

    fn prompt_key(&mut self, key: Key) {
        match key {
            Key::Escape => self.prompt = None,
            Key::Enter => self.accept_prompt(),
            Key::Backspace => {
                if let Some(prompt) = &mut self.prompt {
                    prompt.backspace();
                }
            }
            _ => {}
        }
    }
}
