//! The map: grid, road, polygon, problems and handles.

use std::collections::HashSet;

use kart_render::draw;
use kart_render::palette::{Ink, ink};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, Text, rgb};

use super::analysis::{Road, runs};
use super::{Drag, EditorApp, Hover, MAP};
use crate::play::aitimes::Answer;

const GRID_STEPS: [f64; 10] = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0];
/// The smallest spacing of the grid on screen, and the shortest scale bar (px).
const GRID_MIN_PX: f64 = 16.0;
const SCALE_BAR_PX: f64 = 24.0;

fn round(value: f64) -> i32 {
    value.round_ties_even() as i32
}

/// A circle one pixel thick, as wide as the filled one of the same radius (`2 * radius`).
fn thin_circle(canvas: &mut Surface, colour: u32, (cx, cy): (i32, i32), radius: i32) {
    let (mut x, mut y) = (0, radius);
    let mut error = 1 - radius;
    while x < y {
        if error >= 0 {
            y -= 1;
            error -= 2 * y;
        }
        x += 1;
        error += 2 * x + 1;
        for (dx, dy) in [(x, y), (y, x)] {
            for (px, py) in [
                (cx + dx - 1, cy + dy - 1),
                (cx - dx, cy + dy - 1),
                (cx + dx - 1, cy - dy),
                (cx - dx, cy - dy),
            ] {
                canvas.set(px, py, colour);
            }
        }
    }
}

impl EditorApp {
    pub(super) fn draw_map(&self, canvas: &mut Surface) {
        self.draw_grid(canvas);
        self.draw_road(canvas);
        self.draw_polygon(canvas);
        self.draw_problems(canvas);
        self.draw_handles(canvas);
        self.draw_stop(canvas);
        self.draw_scale(canvas);
    }

    fn project(&self, points: &[[f64; 2]]) -> Vec<(f64, f64)> {
        points.iter().map(|&p| self.view.to_screen(p)).collect()
    }

    fn corner_points(&self) -> Vec<(f64, f64)> {
        (0..self.spec().corners.len())
            .map(|i| self.corner_screen(i))
            .collect()
    }

    fn draw_grid(&self, canvas: &mut Surface) {
        canvas.fill_rect(MAP, rgb(ink::GRASS_DARK));
        let zoom = self.view.zoom;
        let step = GRID_STEPS
            .into_iter()
            .find(|step| step * zoom >= GRID_MIN_PX)
            .unwrap_or(1000.0);
        let [x0, y1] = self.view.to_world((0.0, 0.0));
        let [x1, y0] = self.view.to_world((f64::from(MAP.w), f64::from(MAP.h)));
        let lines = |from: f64, to: f64| (from / step).floor() as i64..=(to / step).ceil() as i64;
        for i in lines(x0, x1) {
            let (sx, _) = self.view.to_screen([i as f64 * step, 0.0]);
            ui::vline(canvas, round(sx), 0, MAP.h, ink::MOSS_DARK);
        }
        for j in lines(y0, y1) {
            let (_, sy) = self.view.to_screen([0.0, j as f64 * step]);
            ui::hline(canvas, 0, round(sy), MAP.w, ink::MOSS_DARK);
        }
        // The axes through the origin.
        let (ox, oy) = self.view.to_screen([0.0, 0.0]);
        if (0.0..=f64::from(MAP.w)).contains(&ox) {
            ui::vline(canvas, round(ox), 0, MAP.h, ink::MOSS);
        }
        if (0.0..=f64::from(MAP.h)).contains(&oy) {
            ui::hline(canvas, 0, round(oy), MAP.w, ink::MOSS);
        }
    }

    fn draw_road(&self, canvas: &mut Surface) {
        let Some(road) = &self.checked.road else {
            // The corners make no road (one does not fit, the polygon cuts itself...): the
            // polygon as wide as the road keeps the design in sight.
            let width = round(self.spec().width * self.view.zoom).max(2);
            let asphalt = rgb(ink::ASPHALT);
            draw::lines(canvas, asphalt, true, &self.corner_points(), width);
            return;
        };
        let (left, right) = (self.project(&road.left), self.project(&road.right));
        let centre = self.project(&road.centre);
        // A closed road is a ring: the outer border, a bridge, the inner one backwards. The
        // fill is even-odd, so the bridge cancels and the ring is what gets filled.
        let mut ring = left.clone();
        ring.extend([left[0], right[0]]);
        ring.extend(right.iter().rev());
        draw::polygon(canvas, rgb(ink::ASPHALT_LIGHT), &ring);
        let bad = !self.checked.analysis.problems.is_empty();
        let edge = rgb(if bad { ui::RED } else { ui::TEXT });
        draw::lines(canvas, edge, true, &left, 1);
        draw::lines(canvas, edge, true, &right, 1);
        let dashes: Vec<_> = centre.iter().copied().step_by(6).collect();
        draw::lines(canvas, rgb(ui::STONE), true, &dashes, 1);
        self.draw_bridge(canvas, road);
        self.draw_arrows(canvas, road);
        self.draw_start_line(canvas, road);
    }

    /// The bridge as the top-down view draws it: the road that goes under dimmed, and the
    /// road that goes over with double edges (the parapets) and a lighter deck.
    fn draw_bridge(&self, canvas: &mut Surface, road: &Road) {
        let Some(bridge) = &road.bridge else { return };
        // The parapet, at least two pixels away from the road.
        let beyond = self.spec().width / 2.0 + (2.4 / self.view.zoom).max(1.3);
        let [left, right] = [&road.left, &road.right].map(|side| self.project(side));
        let [outer_left, outer_right] = [beyond, -beyond].map(|by| self.project(&road.offset(by)));

        let strip = |canvas: &mut Surface, run: &[usize], a: &[_], b: &[_], fill: Ink| {
            let mut ring: Vec<(f64, f64)> = run.iter().map(|&i| a[i]).collect();
            ring.extend(run.iter().rev().map(|&i| b[i]));
            if ring.len() >= 3 {
                draw::polygon(canvas, rgb(fill), &ring);
            }
        };
        let edge = |canvas: &mut Surface, run: &[usize], side: &[(f64, f64)], colour: Ink| {
            let points: Vec<_> = run.iter().map(|&i| side[i]).collect();
            draw::lines(canvas, rgb(colour), false, &points, 1);
        };
        for run in runs(&bridge.under) {
            strip(canvas, &run, &left, &right, ink::ASPHALT);
            for side in [&left, &right] {
                edge(canvas, &run, side, ui::STONE);
            }
        }
        for run in runs(&bridge.over) {
            strip(canvas, &run, &outer_left, &outer_right, ui::STONE_LIGHT);
            strip(canvas, &run, &left, &right, ink::ASPHALT_LIGHT);
            for (side, colour) in [
                (&outer_left, ui::STONE),
                (&outer_right, ui::STONE),
                (&left, ui::WHITE),
                (&right, ui::WHITE),
            ] {
                edge(canvas, &run, side, colour);
            }
        }
        for run in runs(&bridge.deck) {
            strip(canvas, &run, &left, &right, ui::STONE);
        }
    }

    /// The driving direction, about one arrow every 90 samples.
    fn draw_arrows(&self, canvas: &mut Surface, road: &Road) {
        let points = &road.centre;
        let n = points.len();
        let count = (n as f64 / 90.0).round_ties_even().max(4.0);
        let step = (n as f64 / count).round_ties_even().max(1.0) as usize;
        let size = (1.2 * self.view.zoom).max(2.5);
        for i in (step / 2..n).step_by(step) {
            let (p, q) = (points[i], points[(i + 2) % n]);
            let heading = (q[1] - p[1]).atan2(q[0] - p[0]);
            let (c, s) = (heading.cos(), -heading.sin()); // screen y points down
            let (x, y) = self.view.to_screen(p);
            let tip = (x + c * size, y + s * size);
            let back_left = (x - c * size - s * size, y - s * size + c * size);
            let back_right = (x - c * size + s * size, y - s * size - c * size);
            let arrow = [back_left, tip, back_right];
            draw::lines(canvas, rgb(ui::STONE_LIGHT), false, &arrow, 1);
        }
    }

    /// Two rows of squares across the road at the start line.
    fn draw_start_line(&self, canvas: &mut Surface, road: &Road) {
        let held = matches!(self.drag, Some((Drag::Start, _)));
        let light = if held || self.hover == Some(Hover::Start) {
            ui::ORANGE
        } else {
            ui::WHITE
        };
        let start = road.start(self.spec());
        let p = road.centre[start];
        let q = road.centre[(start + 1) % road.centre.len()];
        let heading = (q[1] - p[1]).atan2(q[0] - p[0]);
        let (tx, ty) = (heading.cos(), heading.sin());
        let (nx, ny) = (-ty, tx);
        let width = self.spec().width;
        let columns = width.round_ties_even().max(2.0);
        let square = width / columns;
        for row in 0..2 {
            for column in 0..columns as i32 {
                let colour = if (row + column) % 2 == 1 {
                    ui::NIGHT
                } else {
                    light
                };
                let (s0, s1) = (f64::from(row - 1) * square, f64::from(row) * square);
                let l0 = -width / 2.0 + f64::from(column) * square;
                let l1 = l0 + square;
                let quad = [(s0, l0), (s1, l0), (s1, l1), (s0, l1)].map(|(s, lateral)| {
                    let at = [p[0] + tx * s + nx * lateral, p[1] + ty * s + ny * lateral];
                    let (x, y) = self.view.to_screen(at);
                    (draw::steady(x), draw::steady(y))
                });
                draw::polygon(canvas, rgb(colour), &quad);
            }
        }
    }

    /// The corner polygon, and an X on each declared crossing: yellow, red if the validator
    /// has something against it, white for the bridge. The chosen one gets a frame, and a
    /// number when there are several.
    fn draw_polygon(&self, canvas: &mut Surface) {
        draw::lines(canvas, rgb(ui::CYAN), true, &self.corner_points(), 1);
        let problems = &self.checked.analysis.problems;
        let bad: HashSet<usize> = problems.iter().filter_map(|p| p.crossing).collect();
        let spec = self.spec();
        let bridge = spec.bridge.map(|b| b.crossing);
        for (k, &point) in spec.crossings.iter().enumerate() {
            let (sx, sy) = self.view.to_screen(point);
            let (sx, sy) = (round(sx), round(sy));
            let colour = if bad.contains(&k) {
                ui::RED
            } else if bridge == Some(k) {
                ui::WHITE
            } else {
                ui::YELLOW
            };
            ui::icon_outlined(canvas, Icon::Cross, sx - 2, sy - 2, colour, ui::NIGHT);
            let chosen = self.selected_crossing == Some(k);
            if chosen || self.hover == Some(Hover::Crossing(k)) {
                // A frame, so that the road under the X stays in sight.
                let frame = Rect::new(sx - 5, sy - 5, 11, 11);
                ui::frame(canvas, frame.inflated(2, 2), ui::NIGHT);
                ui::frame(canvas, frame, if chosen { ui::WHITE } else { ui::ORANGE });
            }
            if spec.crossings.len() > 1 {
                Text::new(&(k + 1).to_string())
                    .ink(ui::YELLOW)
                    .outline(ui::NIGHT)
                    .draw(canvas, sx + 7, sy - 4);
            }
        }
    }

    fn draw_problems(&self, canvas: &mut Surface) {
        let red = rgb(ui::RED);
        // The rings pulse by a whole pixel.
        let pulse = round(0.5 + 0.5 * (self.now * 5.0).sin());
        let n = self.spec().corners.len();
        for problem in &self.checked.analysis.problems {
            for &(a, b) in &problem.edges {
                if a < n && b < n {
                    let (from, to) = (self.corner_screen(a), self.corner_screen(b));
                    draw::line(canvas, red, from, to, 2);
                }
            }
            if let ([a, b], []) = (&problem.points[..], &problem.edges[..]) {
                let (from, to) = (self.view.to_screen(*a), self.view.to_screen(*b));
                draw::line(canvas, red, from, to, 1);
            }
            for &point in &problem.points {
                let (sx, sy) = self.view.to_screen(point);
                thin_circle(canvas, red, (round(sx), round(sy)), 6 + pulse);
            }
        }
    }

    /// An X where the AI leaves the road or gets stuck, larger than those of the crossings.
    /// The panel says what it is.
    fn draw_stop(&self, canvas: &mut Surface) {
        let Some(Answer::Lost(Some(stop))) = self.ai else {
            return;
        };
        let (sx, sy) = self.view.to_screen(stop.at);
        let (sx, sy) = (round(draw::steady(sx)), round(draw::steady(sy)));
        for (colour, grow) in [(ui::NIGHT, 1), (ui::CYAN, 0)] {
            for k in -4..=4 {
                for across in [k, -k] {
                    let dot = Rect::new(sx + k, sy + across, 2, 1);
                    canvas.fill_rect(dot.inflated(2 * grow, 2 * grow), rgb(colour));
                }
            }
        }
    }

    fn draw_handles(&self, canvas: &mut Surface) {
        let problems = &self.checked.analysis.problems;
        let flagged: HashSet<usize> = problems.iter().flat_map(|p| p.corners.clone()).collect();
        let hovered = match self.hover {
            Some(Hover::Corner(i)) => Some(i),
            _ => None,
        };
        let night = rgb(ui::NIGHT);
        if let Some(Hover::Edge(_, at)) = self.hover {
            // A plus where a click inserts a corner.
            let (sx, sy) = self.view.to_screen(at);
            let (sx, sy) = (round(sx), round(sy));
            let centre = (f64::from(sx), f64::from(sy));
            draw::circle(canvas, night, centre, 4);
            draw::circle(canvas, rgb(ui::YELLOW), centre, 3);
            ui::hline(canvas, sx - 2, sy, 5, ui::NIGHT);
            ui::vline(canvas, sx, sy - 2, 5, ui::NIGHT);
        }
        for (i, &[x, y, radius]) in self.spec().corners.iter().enumerate() {
            let (sx, sy) = self.view.to_screen([x, y]);
            let (sx, sy) = (round(sx), round(sy));
            let fill = if flagged.contains(&i) {
                ui::RED
            } else if self.selected == Some(i) {
                ui::YELLOW
            } else if hovered == Some(i) {
                ui::ORANGE
            } else {
                ui::WHITE
            };
            let size = if self.selected == Some(i) { 4 } else { 3 };
            if flagged.contains(&i) {
                // A diamond: the shape says "problem", not only the colour.
                for (grow, colour) in [(2, ui::NIGHT), (0, fill)] {
                    let k = size + grow;
                    let points = [(sx, sy - k), (sx + k, sy), (sx, sy + k), (sx - k, sy)]
                        .map(|(x, y)| (f64::from(x), f64::from(y)));
                    draw::polygon(canvas, rgb(colour), &points);
                }
            } else {
                let centre = (f64::from(sx), f64::from(sy));
                draw::circle(canvas, night, centre, size + 1);
                draw::circle(canvas, rgb(fill), centre, size);
            }
            Text::new(&(i + 1).to_string())
                .ink(ui::WHITE)
                .outline(ui::NIGHT)
                .draw(canvas, sx + size + 2, sy - size - 9);
            if self.selected == Some(i) || hovered == Some(i) {
                let label = format!("RADIO {} M", ui::comma(&radius.to_string()));
                let width = ui::measure(&label) + 6;
                let mut plate = Rect::new(sx + size + 3, sy + size + 1, width, 11);
                if plate.right() > MAP.right() - 1 {
                    plate.x = sx - size - 3 - width; // no room to the right
                }
                ui::plate(canvas, plate, ui::NAVY);
                ui::text(canvas, &label, plate.x + 3, plate.y + 2, ui::TEXT);
            }
        }
    }

    /// The scale bar and the world position of the pointer.
    fn draw_scale(&self, canvas: &mut Surface) {
        let zoom = self.view.zoom;
        let step = GRID_STEPS
            .into_iter()
            .find(|step| step * zoom >= SCALE_BAR_PX)
            .unwrap_or(1000.0);
        let length = round(step * zoom);
        let (x, y) = (6, MAP.h - 7);
        ui::hline(canvas, x, y + 1, length + 1, ui::NIGHT);
        ui::hline(canvas, x, y, length + 1, ui::WHITE);
        for tick in [x, x + length] {
            ui::vline(canvas, tick, y - 2, 5, ui::NIGHT);
            ui::vline(canvas, tick, y - 1, 3, ui::WHITE);
        }
        Text::new(&format!("{step} M"))
            .ink(ui::WHITE)
            .outline(ui::NIGHT)
            .draw(canvas, x, y - 12);
        if let Some(pos) = self.mouse.filter(|&pos| MAP.contains(pos)) {
            let [wx, wy] = self.view.to_world((f64::from(pos.0), f64::from(pos.1)));
            let coords = format!(
                "X {}  Y {} M",
                ui::fmt_decimal(wx, 1),
                ui::fmt_decimal(wy, 1)
            );
            Text::new(&coords).outline(ui::NIGHT).right().draw(
                canvas,
                MAP.right() - 5,
                MAP.bottom() - 12,
            );
        }
    }
}
