//! The panel at the right: name, verdict, figures and the list of problems.

use kart_core::trackcheck::MIN_RADIUS;
use kart_render::palette::Ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, LINE, Text, fmt_clock, rgb};

use super::{EditorApp, PAD, PANEL, PanelButton, ROW, STATS_TOP, files};
use crate::play::aitimes::Answer;
use crate::play::rival::Stop;

const HINTS: [&str; 3] = ["H  AYUDA", "F5  PROBAR", "CTRL+S  GUARDAR"];
const CUT_HINTS: [&str; 3] = ["C  HACER CRUCE", "H  AYUDA", "F5  PROBAR"];
const START_HINTS: [&str; 3] = ["ARRASTRA LA META", "H  AYUDA", "F5  PROBAR"];
const CROSSING_HINTS: [&str; 3] = ["B  PUENTE", "O  RAMA DE ARRIBA", "SUPR  QUITAR"];

impl EditorApp {
    /// The keys worth knowing right now, listed at the bottom.
    pub fn hints(&self) -> [&'static str; 3] {
        let problems = &self.checked.analysis.problems;
        if self.selected_crossing.is_some() {
            CROSSING_HINTS
        } else if problems.iter().any(|p| p.is_cut()) {
            CUT_HINTS
        } else if problems.iter().any(|p| p.is_of_start()) {
            START_HINTS
        } else {
            HINTS
        }
    }

    /// The lines about crossings: the chosen one (kind and branch over) or how many there are.
    /// One line only while there are problems: their reasons need the room.
    pub fn crossing_note(&self) -> Vec<String> {
        let spec = self.spec();
        if spec.crossings.is_empty() {
            return Vec::new();
        }
        let short = !self.checked.analysis.problems.is_empty();
        if let Some(k) = self.selected_crossing {
            return match spec.bridge.filter(|b| b.crossing == k) {
                None => vec![format!("CRUCE {}: A NIVEL", k + 1)],
                Some(bridge) => {
                    let above = if bridge.over.key() == "first" { 1 } else { 2 };
                    if short {
                        vec![format!("PUENTE {}: RAMA {above}", k + 1)]
                    } else {
                        vec![
                            format!("CRUCE {}: PUENTE", k + 1),
                            format!("ARRIBA: RAMA {above}"),
                        ]
                    }
                }
            };
        }
        let n = spec.crossings.len();
        let count = format!("{n} CRUCE{}", if n == 1 { "" } else { "S" });
        match spec.bridge {
            None => vec![count],
            Some(_) if short => vec![format!("{count}, PUENTE")],
            Some(_) => vec![count, "1 PUENTE".to_owned()],
        }
    }

    pub(super) fn draw_panel(&mut self, canvas: &mut Surface) {
        ui::plate(canvas, PANEL, ui::SLATE);
        let x = PANEL.x + PAD + 1;
        let right = PANEL.right() - PAD - 1;
        let inner = right - x;
        ui::text(canvas, "EDITOR", x, 4, ui::YELLOW);
        if self.draft {
            let mark = Text::new("BORRADOR").ink(ui::ORANGE).right();
            mark.draw(canvas, right, 4);
        }

        let dirty = self.model.dirty();
        let name = ui::ellipsize(&self.spec().name, inner - if dirty { 7 } else { 0 });
        let width = ui::text(canvas, &name, x, 14, ui::TEXT);
        if dirty {
            ui::text(canvas, "*", x + width + 3, 14, ui::YELLOW);
        }
        let place = self.path.as_ref().map_or_else(
            || "sin guardar".to_owned(),
            |path| files::display_path(path, &self.root),
        );
        let place = ui::ellipsize_start(&place, inner);
        ui::text(canvas, &place, x, 23, ui::STONE_LIGHT);
        self.draw_verdict(canvas, x, 33, inner);
        self.draw_figures(canvas, x, right);

        let mut y = STATS_TOP + 6 * ROW + 1;
        for line in self.crossing_note() {
            for shown in ui::wrap_clip(&line, inner, 1, 1) {
                ui::text(canvas, &shown, x, y, ui::YELLOW);
                y += LINE;
            }
        }
        ui::hline(canvas, x - 1, y, inner + 2, ui::NIGHT);
        let hints = self.hints();
        let hints_top = PANEL.bottom() - hints.len() as i32 * ROW - 3;
        self.draw_problem_list(canvas, x, y + 4, inner, hints_top - 2);
        for (k, hint) in (0..).zip(hints) {
            ui::text(canvas, hint, x, hints_top + k * ROW, ui::STONE_LIGHT);
        }
    }

    /// Colour, symbol and word.
    fn draw_verdict(&self, canvas: &mut Surface, x: i32, y: i32, inner: i32) {
        let problems = self.checked.analysis.problems.len();
        let (label, colour, symbol): (String, Ink, Icon) = match problems {
            0 => ("VÁLIDO".to_owned(), ui::GREEN, Icon::Check),
            1 => ("1 PROBLEMA".to_owned(), ui::RED, Icon::Cross),
            n => (format!("{n} PROBLEMAS"), ui::RED, Icon::Cross),
        };
        let banner = Rect::new(x - 1, y, inner + 2, 13);
        ui::plate(canvas, banner, colour);
        ui::icon(canvas, symbol, banner.x + 4, banner.y + 4, ui::NIGHT);
        ui::text(canvas, &label, banner.x + 13, banner.y + 3, ui::NIGHT);
    }

    fn draw_figures(&self, canvas: &mut Surface, x: i32, right: i32) {
        let analysis = &self.checked.analysis;
        let spec = self.spec();
        let metres = |value: f64| ui::comma(&format!("{value:.1} M"));
        let tight = analysis.min_radius.filter(|&r| r != 0.0);
        let radius_colour = match tight {
            Some(radius) if radius < MIN_RADIUS - 1e-6 => ui::RED,
            _ => ui::TEXT,
        };
        let dash = || "-".to_owned();
        let length = analysis
            .length
            .filter(|&l| l != 0.0)
            .map_or_else(dash, |l| {
                format!("{} M", ui::fmt_count(l.round_ties_even() as u64))
            });
        let rows = [
            ("LONGITUD", length, ui::TEXT),
            ("RADIO MÍN", tight.map_or_else(dash, metres), radius_colour),
            ("ESQUINAS", spec.corners.len().to_string(), ui::TEXT),
            ("ANCHURA", ui::comma(&format!("{} M", spec.width)), ui::TEXT),
            ("DECORADO", spec.decoration_seed.to_string(), ui::TEXT),
            (
                "HIERBA MÍN",
                analysis
                    .gap
                    .filter(|gap| gap.is_finite())
                    .map_or_else(dash, metres),
                ui::TEXT,
            ),
        ];
        for (i, (label, value, colour)) in (0..).zip(&rows) {
            let y = STATS_TOP + i * ROW;
            ui::text(canvas, label, x, y, ui::STONE_LIGHT);
            // Rows 3 and 4 have their buttons at the right.
            let end = if (3..=4).contains(&i) {
                PanelButton::Narrower.rect().x - 3
            } else {
                right
            };
            Text::new(value).ink(*colour).right().draw(canvas, end, y);
        }
        for button in PanelButton::ALL {
            let rect = button.rect();
            let hot = self.mouse.is_some_and(|pos| rect.contains(pos));
            ui::plate(canvas, rect, if hot { ui::SLATE_LIGHT } else { ui::NAVY });
            Text::new(button.label())
                .center()
                .draw(canvas, rect.center_x(), rect.y + 2);
        }
    }

    /// What the AI does on the design. The X is the one on the map.
    fn draw_trial(&self, canvas: &mut Surface, answer: Answer, x: i32, y: i32, inner: i32) {
        let stop = match answer {
            Answer::Lost(stop) => stop,
            Answer::Pending | Answer::Lap { .. } => {
                let time = match answer {
                    Answer::Lap { time, .. } => fmt_clock(Some(time)),
                    _ => "…".to_owned(),
                };
                ui::text(canvas, "LA IA", x, y, ui::STONE_LIGHT);
                let time = Text::new(&time).ink(ui::CYAN).right();
                time.draw(canvas, x + inner, y);
                return;
            }
        };
        let what = match stop {
            Some(Stop { off: true, .. }) => "LA IA SE SALE",
            Some(_) => "LA IA SE ATASCA",
            None => "LA IA NO LO SABE",
        };
        let lead = if stop.is_some() { 8 } else { 0 };
        if stop.is_some() {
            ui::icon(canvas, Icon::Cross, x, y + 1, ui::CYAN);
        }
        ui::text(canvas, what, x + lead, y, ui::TEXT);
        if self.learn.is_some() && self.spec().crossings.is_empty() {
            // Its accents need the room.
            ui::text(canvas, "F6  ENSÉÑALE", x, y + LINE + 2, ui::STONE_LIGHT);
        }
    }

    fn draw_problem_list(&mut self, canvas: &mut Surface, x: i32, y: i32, inner: i32, limit: i32) {
        self.issue_rows.clear();
        let problems = &self.checked.analysis.problems;
        if problems.is_empty() {
            match self.ai {
                Some(answer) => self.draw_trial(canvas, answer, x, y, inner),
                None => {
                    ui::paragraph(canvas, "SIN PROBLEMAS", x, y, inner, ui::TEXT);
                }
            }
            return;
        }
        // No heading: the banner already counts them, and with a bridge there is no line to
        // spare. The first reason is always listed, cut to the room there is.
        let mut y = y;
        for (index, problem) in problems.iter().enumerate() {
            let mut lines = ui::wrap(&problem.message, inner - 8, 1);
            let offer = problem.is_cut(); // the notice carries the way out
            let more = if index + 1 < problems.len() { LINE } else { 0 };
            let room = (limit - y - more - 1).div_euclid(LINE) - i32::from(offer);
            // One reason alone may fill the panel; several are cut at three lines each.
            let most = if problems.len() == 1 {
                room
            } else {
                room.min(3)
            }
            .max(1) as usize;
            if index > 0 && i64::from(room) < lines.len().min(most) as i64 {
                let rest = format!("… Y {} MÁS", problems.len() - index);
                ui::text(canvas, &rest, x, y + 1, ui::STONE_LIGHT);
                break;
            }
            if lines.len() > most {
                // A long message is cut: a click on the row shows all of it.
                let last = ui::ellipsize(&format!("{} …", lines[most - 1]), inner - 8);
                lines.truncate(most - 1);
                lines.push(last);
            }
            let height = (lines.len() as i32 + i32::from(offer)) * LINE + 1;
            let row = Rect::new(x - 2, y - 1, inner + 4, height);
            let located = !problem.corners.is_empty() || !problem.points.is_empty();
            if located && self.mouse.is_some_and(|pos| row.contains(pos)) {
                canvas.fill_rect(row, rgb(ui::NAVY));
            }
            ui::icon(canvas, Icon::Cross, x, y + 1, ui::RED);
            let mut line_y = y;
            for line in &lines {
                ui::text(canvas, line, x + 8, line_y + 1, ui::TEXT);
                line_y += LINE;
            }
            if offer {
                ui::text(canvas, "C: HACER CRUCE", x + 8, line_y + 1, ui::YELLOW);
            }
            self.issue_rows.push((row, index));
            y += height + 1;
        }
    }
}
