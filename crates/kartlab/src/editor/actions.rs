//! What the player can do to the design and its file.

use std::path::PathBuf;

use kart_core::trackcheck::{MIN_CORNERS, Problem, probe_centerline};
use kart_core::trackedit::free_crossings;
use kart_core::trackfile::{MAX_CROSSINGS, MAX_NAME, build_track};
use kart_render::ui::fmt_count;

use super::model::Toggled;
use super::prompt::{Purpose, TextPrompt, is_printable};
use super::{EditorApp, MAP, Tone, files};
use crate::app::Context;
use crate::play::pilots;

/// Longest answer to "save as".
const MAX_PATH_CHARS: usize = 120;
/// Seconds in which the second request to leave counts.
const QUIT_WINDOW: f64 = 4.0;

impl EditorApp {
    pub(super) fn fit_view(&mut self) {
        let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for &[x, y, _] in &self.model.spec().corners {
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
        }
        self.view.fit(bounds);
        self.update_hover();
    }

    pub(super) fn zoom_keys(&mut self, factor: f64) {
        let centre = (f64::from(MAP.w) / 2.0, f64::from(MAP.h) / 2.0);
        self.view.zoom_at(centre, factor);
        self.update_hover();
    }

    pub(super) fn delete_corner(&mut self, index: usize) {
        if self.spec().corners.len() <= MIN_CORNERS {
            let text = format!("Hacen falta al menos {MIN_CORNERS} esquinas");
            return self.say(text, Tone::Warn, 4.5);
        }
        self.model.delete_corner(index);
        if self.selected == Some(index) {
            self.selected = None;
        }
        self.changed();
    }

    /// Declare the cut the road makes with itself as a crossing: the one `near` a point, or
    /// the first one the problems show.
    pub(super) fn make_crossing(&mut self, near: Option<[f64; 2]>) {
        if self.spec().crossings.len() >= MAX_CROSSINGS {
            let text = format!("Como máximo {MAX_CROSSINGS} cruces");
            return self.say(text, Tone::Warn, 4.5);
        }
        let had_start = self.spec().start.is_some();
        self.refresh();
        let near = near.or_else(|| {
            let problems = &self.checked.analysis.problems;
            problems
                .iter()
                .find(|p| p.is_cut() && !p.points.is_empty())
                .map(|p| p.points[0])
        });
        if !self.model.declare_crossing(near) {
            let why = if probe_centerline(self.spec()).is_none() {
                // No road yet: nobody knows where it cuts.
                "Corrige antes los otros problemas"
            } else if !self.spec().crossings.is_empty() && free_crossings(self.spec()).is_empty() {
                "Todos los cortes ya son cruces"
            } else {
                "El circuito no se corta consigo mismo"
            };
            return self.say(why, Tone::Warn, 4.5);
        }
        self.selected_crossing = Some(self.spec().crossings.len() - 1);
        self.selected = None;
        self.changed();
        let done = if had_start {
            "Cruce hecho"
        } else {
            "Cruce hecho, con salida"
        };
        self.say(done, Tone::Ok, 4.5);
    }

    fn chosen_crossing(&mut self) -> Option<usize> {
        if self.selected_crossing.is_none() {
            self.say("Elige un cruce con un clic en su X", Tone::Warn, 4.5);
        }
        self.selected_crossing
    }

    pub(super) fn toggle_bridge(&mut self) {
        let Some(k) = self.chosen_crossing() else {
            return;
        };
        let kind = match self.model.toggle_bridge(k) {
            Toggled::Bridge => "puente",
            Toggled::Level => "a nivel",
            Toggled::Busy => {
                let other = self.spec().bridge.map_or(0, |b| b.crossing) + 1;
                let text = format!("Ya hay un puente en el cruce {other}");
                return self.say(text, Tone::Warn, 4.5);
            }
        };
        self.changed();
        self.say(format!("Cruce {}: {kind}", k + 1), Tone::Info, 2.5);
    }

    pub(super) fn flip_bridge(&mut self) {
        let Some(k) = self.chosen_crossing() else {
            return;
        };
        if !self.model.flip_over(k) {
            let text = format!("El cruce {} es a nivel: B lo hace puente", k + 1);
            return self.say(text, Tone::Warn, 4.5);
        }
        self.changed();
        let over = match self.spec().bridge.map(|b| b.over.key()) {
            Some("first") => "primera",
            _ => "segunda",
        };
        self.say(format!("Arriba va la {over} rama"), Tone::Info, 2.5);
    }

    pub(super) fn remove_crossing(&mut self, k: usize) {
        self.model.remove_crossing(k);
        self.selected_crossing = None;
        self.changed();
        self.say(format!("Cruce {} quitado", k + 1), Tone::Info, 2.5);
    }

    pub(super) fn undo(&mut self) {
        if self.model.undo() {
            self.changed();
            self.say("Deshecho", Tone::Info, 1.5);
        }
    }

    pub(super) fn redo(&mut self) {
        if self.model.redo() {
            self.changed();
            self.say("Rehecho", Tone::Info, 1.5);
        }
    }

    /// Select what a problem names and bring it into view.
    pub(super) fn focus(&mut self, problem: &Problem) {
        let crossings = self.spec().crossings.len();
        if let Some(k) = problem.crossing.filter(|&k| k < crossings) {
            (self.selected_crossing, self.selected) = (Some(k), None);
        } else if let Some(&corner) = problem.corners.first() {
            (self.selected, self.selected_crossing) = (Some(corner), None);
        }
        if let Some(&point) = problem.points.first() {
            let (sx, sy) = self.view.to_screen(point);
            if !MAP.inflated(-30, -30).contains((sx as i32, sy as i32)) {
                [self.view.cx, self.view.cy] = point;
            }
        }
    }

    pub(super) fn open_rename(&mut self) {
        let name = self.spec().name.clone();
        self.prompt = Some(TextPrompt::new(Purpose::Rename, name, MAX_NAME));
    }

    pub(super) fn open_save_as(&mut self) {
        let suggestion = self.path.as_ref().map_or_else(
            || files::slugify(&self.spec().name),
            |path| files::display_path(path, &self.root),
        );
        self.prompt = Some(TextPrompt::new(Purpose::SaveAs, suggestion, MAX_PATH_CHARS));
    }

    pub(super) fn accept_prompt(&mut self) {
        let Some(prompt) = self.prompt.take() else {
            return;
        };
        let text = prompt.text.trim();
        match prompt.purpose {
            Purpose::Rename if text.is_empty() => {
                self.say("El nombre no puede estar vacío", Tone::Error, 4.5);
            }
            Purpose::Rename if !text.chars().all(is_printable) => {
                self.say("Nombre no válido", Tone::Error, 4.5);
            }
            Purpose::Rename => {
                self.model.set_name(text);
                self.changed();
            }
            Purpose::SaveAs if text.is_empty() => {
                self.say("Escribe un nombre de fichero", Tone::Error, 4.5);
            }
            Purpose::SaveAs => {
                // The file being edited is always allowed, wherever it is.
                let own = self
                    .path
                    .as_ref()
                    .filter(|own| files::same_file(text.as_ref(), own));
                let target = match own {
                    Some(own) => Ok(own.clone()),
                    None => files::resolve_save_path(text, &self.root),
                };
                match target {
                    Ok(target) => {
                        self.save(Some(target));
                    }
                    Err(why) => self.say(why, Tone::Error, 6.0),
                }
            }
        }
    }

    /// Write the design to `target` (its own file if `None`). One with problems goes to the
    /// draft of that file, and the circuit stays as it was: the game never gets it half done.
    /// It never overwrites a file other than the one being edited.
    pub fn save(&mut self, target: Option<PathBuf>) -> bool {
        self.refresh();
        let target = target.or_else(|| self.path.clone()).unwrap_or_else(|| {
            let name = format!("{}.json", files::slugify(&self.spec().name));
            self.root.join("tracks").join(name)
        });
        let target = files::circuit_of(&target).unwrap_or(target);
        let own = self
            .path
            .as_ref()
            .is_some_and(|own| files::same_file(&target, own));
        if let Some(taken) = files::taken(&target).filter(|_| !own) {
            let shown = files::short_path(&taken, &self.root);
            let text = format!("Ya existe {shown}. Usa otro nombre");
            self.say(text, Tone::Error, 6.0);
            return false;
        }
        let problems = self.checked.analysis.problems.len();
        let draft = files::draft_of(&target);
        let file = if problems > 0 { &draft } else { &target };
        if let Err(error) = self.spec().save(file) {
            let text = format!("No se pudo escribir {}: {error}", file.display());
            self.say(text, Tone::Error, 6.0);
            return false;
        }
        self.model.mark_saved();
        self.draft = problems > 0;
        if self.draft {
            let s = if problems == 1 { "" } else { "s" };
            let text = format!("Guardado como borrador: tiene {problems} problema{s}");
            self.say(text, Tone::Warn, 6.0);
        } else if draft.exists() && std::fs::remove_file(&draft).is_err() {
            // The editor would go on with it the next time.
            let shown = files::short_path(&draft, &self.root);
            let text = format!("Guardado, pero no se pudo borrar {shown}");
            self.say(text, Tone::Warn, 8.0);
        } else {
            let shown = files::short_path(&target, &self.root);
            let length = self.checked.analysis.length.unwrap_or_default();
            let metres = fmt_count(length.round_ties_even() as u64);
            self.say(format!("Guardado {shown} ({metres} m)"), Tone::Ok, 4.5);
        }
        self.path = Some(target);
        true
    }

    /// Drive the design (a valid one), saved or not. Nothing is written.
    pub(super) fn try_out(&mut self, ctx: &mut Context) {
        self.refresh();
        let Ok(track) = build_track(self.spec()) else {
            return self.say("Corrige los problemas para probarlo", Tone::Error, 4.5);
        };
        match &self.try_out {
            Some(open) => ctx.open(open(self.spec().clone(), track)),
            None => self.say("Aquí no se puede probar", Tone::Warn, 4.5),
        }
    }

    /// Have the AI learn the design (a valid one), saved or not.
    pub(super) fn learn(&mut self, ctx: &mut Context) {
        self.refresh();
        let Ok(track) = build_track(self.spec()) else {
            let text = "Corrige los problemas para que la IA lo aprenda";
            return self.say(text, Tone::Error, 4.5);
        };
        if let Some(why) = pilots::refusal(&track) {
            return self.say(why, Tone::Error, 4.5);
        }
        match &self.learn {
            Some(open) => ctx.open(open(self.spec().clone(), track)),
            None => self.say("Aquí no se puede aprender", Tone::Warn, 4.5),
        }
    }

    /// Whether the editor may be left now. With unsaved changes the first request only warns;
    /// a second one within a few seconds leaves.
    pub(super) fn allow_leaving(&mut self, from_window: bool) -> bool {
        if self.model.dirty() && self.now > self.quit_armed_until {
            self.quit_armed_until = self.now + QUIT_WINDOW;
            self.armed_from_window = from_window;
            self.show_help(false); // it would be on top of the warning
            self.say(
                "Sin guardar. Esc otra vez para salir",
                Tone::Warn,
                QUIT_WINDOW,
            );
            return false;
        }
        true
    }

    /// Esc. If the warning it confirms came from the window's button, the player wanted to
    /// leave the program, not just the editor.
    pub(super) fn leave(&mut self, ctx: &mut Context) {
        let confirms_window =
            self.armed_from_window && self.model.dirty() && self.now <= self.quit_armed_until;
        if !self.allow_leaving(false) {
            return;
        }
        if confirms_window {
            ctx.quit();
        } else {
            ctx.window.title.clone_from(&self.title_before);
            ctx.close();
        }
    }
}
