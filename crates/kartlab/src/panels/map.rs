//! A whole circuit from above, for the screens that draw on it: attempts, a swarm, the
//! stretches where time is lost.
//!
//! The road is drawn wider than it is when the circuit is big, and what goes on it is spread by
//! the same factor: what is on the grass on screen was on the grass.

use kart_core::track::Track;
use kart_render::draw::{self, Point};
use kart_render::palette::ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

/// Half the narrowest road drawn (px).
const NARROWEST: f64 = 3.0;
/// A circuit is not magnified further than a road with half this width (px).
const WIDEST: f64 = 6.0;
/// Grain of the grass.
const GRAIN: u8 = ink::MOSS_DARK;

pub struct CircuitMap {
    /// The whole canvas with the grass, the road and the line.
    pub background: Surface,
    /// Pixels per metre and the pixel of the world origin.
    ppm: f64,
    origin: Point,
    /// How much wider than life the road is drawn.
    spread: f64,
    /// Half the width of the road (px).
    pub radius: i32,
}

impl CircuitMap {
    /// The circuit as big as it fits in `field`.
    pub fn new(track: &Track, field: Rect) -> Self {
        let [xmin, ymin, xmax, ymax] = track.bounds;
        let ppm = (f64::from(field.w - 4) / (xmax - xmin))
            .min(f64::from(field.h - 4) / (ymax - ymin))
            .min(WIDEST / track.half_width);
        let centre = (
            f64::from(field.x) + f64::from(field.w) / 2.0,
            f64::from(field.y) + f64::from(field.h) / 2.0,
        );
        let radius = (track.half_width * ppm).max(NARROWEST).round_ties_even();
        let mut map = Self {
            background: Surface::new(CANVAS_W, CANVAS_H),
            ppm,
            origin: (
                centre.0 - (xmin + xmax) / 2.0 * ppm,
                centre.1 + (ymin + ymax) / 2.0 * ppm,
            ),
            spread: radius / (track.half_width * ppm),
            radius: radius as i32,
        };
        map.paint(track);
        map
    }

    pub fn at(&self, x: f64, y: f64) -> Point {
        (self.origin.0 + x * self.ppm, self.origin.1 - y * self.ppm)
    }

    /// The pixel of a place given along the road.
    pub fn on_road(&self, track: &Track, s: f64, lateral: f64) -> Point {
        let (x, y, _) = track.pose_at(s, lateral * self.spread);
        self.at(x, y)
    }

    fn paint(&mut self, track: &Track) {
        self.background.fill(rgb(ink::GRASS_DARK));
        // A grain on the grass, so that it does not look like an empty panel.
        for y in (3..CANVAS_H).step_by(7) {
            for x in (((y / 7) % 2) * 5 + 2..CANVAS_W).step_by(10) {
                self.background.set(x, y, rgb(GRAIN));
            }
        }
        let centre: Vec<Point> = track.points.iter().map(|p| self.at(p[0], p[1])).collect();
        for (colour, grow) in [(ui::STONE, 1), (ui::SLATE, 0)] {
            for &point in &centre {
                draw::circle(&mut self.background, rgb(colour), point, self.radius + grow);
            }
        }
        // Which way it goes: chevrons now and then.
        for k in 1..6 {
            let (x, y, heading) = track.pose_at(track.length * f64::from(k) / 6.0, 0.0);
            let (sin, cos) = heading.sin_cos();
            let (px, py) = self.at(x, y);
            let corner = |ahead: f64, side: f64| {
                (px + cos * ahead - sin * side, py - sin * ahead - cos * side)
            };
            let chevron = [corner(-1.5, 2.5), corner(1.5, 0.0), corner(-1.5, -2.5)];
            draw::lines(
                &mut self.background,
                rgb(ui::STONE_LIGHT),
                false,
                &chevron,
                1,
            );
        }
        // The line, as a chequered bar across the road.
        let (x, y, heading) = track.pose_at(0.0, 0.0);
        let (sin, cos) = heading.sin_cos();
        let (px, py) = self.at(x, y);
        for across in -self.radius - 3..=self.radius + 3 {
            for along in -1..=1 {
                let (a, l) = (f64::from(across), f64::from(along));
                let light = (across + along).rem_euclid(2) == 0;
                self.background.set(
                    (px - sin * a + cos * l).round_ties_even() as i32,
                    (py - cos * a - sin * l).round_ties_even() as i32,
                    rgb(if light { ui::WHITE } else { ui::NIGHT }),
                );
            }
        }
    }
}

/// Height of the bar on top of these screens.
pub const HEADER: i32 = 29;

/// The bar on top: a big title and the name of the circuit under it.
pub fn header(canvas: &mut Surface, title: &str, ink: u8, name: &str) {
    canvas.fill_rect(Rect::new(0, 0, CANVAS_W, HEADER), rgb(ui::NAVY));
    ui::hline(canvas, 0, HEADER, CANVAS_W, ui::NIGHT);
    ui::Text::new(title)
        .ink(ink)
        .scale(2)
        .shadow(ui::NIGHT)
        .draw(canvas, 5, 4);
    let name = ui::ellipsize(name, 150);
    ui::text(canvas, &name, 5, 19, ui::STONE_LIGHT);
}

/// Keys and what they do, centred on a row.
pub fn hints(canvas: &mut Surface, y: i32, hints: &[(&str, &str)]) {
    const GAP: i32 = 12;
    let width = |(key, what): &(&str, &str)| ui::measure(key) + 9 + ui::measure(what);
    let total = hints.iter().map(width).sum::<i32>() + GAP * (hints.len() as i32 - 1);
    let mut x = (CANVAS_W - total) / 2;
    for hint in hints {
        let cap = ui::keycap(canvas, hint.0, x, y, ui::YELLOW);
        ui::text(canvas, hint.1, cap.right() + 4, y + 2, ui::TEXT);
        x += width(hint) + GAP;
    }
}
