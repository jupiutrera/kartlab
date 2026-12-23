//! "Elige kart": the colour, on a kart that turns on a plate.

use std::f64::consts::TAU;

use kart_render::draw;
use kart_render::palette::{KART_RAMPS, Variant, rgb};
use kart_render::rect::Rect;
use kart_render::sprites::SpriteBank;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text};

use super::hub::{Hub, Nav};
use super::widgets::{Page, W, button, heading, hint, horizontal, round, vertical, wrapped};
use crate::app::Key;
use crate::play::choices::KART_COLOR_NAMES;

/// Seconds for one turn of the kart.
const SPIN_SECONDS: f64 = 7.0;
/// The kart is seen from above and behind (rad).
const ELEVATION: f64 = 35.0 * std::f64::consts::PI / 180.0;
/// Pixels per voxel: the kart takes about 40 % of the height.
const PIXELS_PER_VOXEL: f64 = 180.0 * 0.40 / 30.6;
const SWATCH: i32 = 14;
const SWATCH_GAP: i32 = 6;
const SWATCH_Y: i32 = 133;
/// Half widths of the inside of the plate, from its third row down to the middle: the rim is not
/// quite two pixels of one ellipse inside another.
const PLATE_HOLE: [i32; 12] = [12, 21, 27, 32, 35, 38, 40, 42, 44, 45, 45, 46];
/// The point of the plate the kart stands on.
const GROUND: (i32, i32) = (W / 2, 92);
const ACCEPT: Rect = Rect::new(W / 2 - 28, SWATCH_Y + SWATCH + 6, 56, 13);
const ARROW_LEFT: Rect = Rect::new(W / 4 - 11, GROUND.1 - 25, 14, 22);
const ARROW_RIGHT: Rect = Rect::new(W - (W / 4 - 4) - 7, GROUND.1 - 25, 14, 22);

fn swatch(ramp: usize) -> Rect {
    let count = KART_COLOR_NAMES.len() as i32;
    let left = (W - count * SWATCH - (count - 1) * SWATCH_GAP) / 2;
    let x = left + ramp as i32 * (SWATCH + SWATCH_GAP);
    Rect::new(x, SWATCH_Y, SWATCH, SWATCH)
}

pub struct KartPage {
    selected: usize,
    opened_at: f64,
    sprites: SpriteBank,
}

impl KartPage {
    pub fn new(hub: &Hub) -> Self {
        Self {
            selected: hub.settings.kart_ramp,
            opened_at: 0.0,
            sprites: SpriteBank::new(Variant::Day),
        }
    }

    fn step(&mut self, delta: i32) {
        self.selected = wrapped(self.selected, delta, KART_COLOR_NAMES.len());
    }

    fn confirm(&self, hub: &mut Hub) {
        hub.settings.kart_ramp = self.selected;
        hub.save_settings();
        if let Some(flow) = &mut hub.flow {
            flow.kart = self.selected;
        }
        hub.nav = Some(Nav::Advance);
    }
}

impl Page for KartPage {
    fn name(&self) -> &'static str {
        "kart"
    }

    fn mark(&self) -> usize {
        self.selected
    }

    fn chosen(&self) -> Option<&str> {
        Some(KART_COLOR_NAMES[self.selected])
    }

    fn dim(&self) -> i32 {
        110
    }

    fn hides_backdrop_kart(&self) -> bool {
        true
    }

    fn enter(&mut self, hub: &Hub) {
        self.opened_at = hub.t;
    }

    fn key(&mut self, key: Key, hub: &mut Hub) {
        if key == Key::Escape {
            hub.nav = Some(Nav::Back);
        } else if let Some(delta) = horizontal(key).or_else(|| vertical(key)) {
            self.step(delta);
        } else if key.is_accept() {
            self.confirm(hub);
        }
    }

    /// A click on a colour only chooses it (the big kart turns that colour); a second click on
    /// it, Enter or the button accept.
    fn click(&mut self, pos: (i32, i32), hub: &mut Hub) {
        let over = (0..KART_COLOR_NAMES.len())
            .find(|&i| swatch(i).inflated(SWATCH_GAP, SWATCH_GAP).contains(pos));
        if ARROW_LEFT.contains(pos) {
            self.step(-1);
        } else if ARROW_RIGHT.contains(pos) {
            self.step(1);
        } else if ACCEPT.contains(pos) || over == Some(self.selected) {
            self.confirm(hub);
        } else if let Some(ramp) = over {
            self.selected = ramp;
        }
    }

    fn wheel(&mut self, away: bool, _hub: &mut Hub) {
        self.step(if away { -1 } else { 1 });
    }

    fn draw(&mut self, canvas: &mut Surface, hub: &mut Hub) {
        heading(canvas, "ELIGE KART", hub.t - self.opened_at);

        // The plate: a dark ellipse rimmed in the colour of the kart.
        let (cx, ground) = GROUND;
        let [_, ink, _] = KART_RAMPS[self.selected];
        let plate = Rect::new(cx - 48, ground - 14, 96, 28);
        let below = Rect::new(plate.x, plate.y + 3, plate.w, plate.h);
        draw::ellipse(canvas, rgb(ui::NIGHT), below);
        draw::ellipse(canvas, rgb(ink), plate);
        for (&half, row) in PLATE_HOLE.iter().zip(2..) {
            for y in [plate.y + row, plate.bottom() - 1 - row] {
                canvas.fill_rect(Rect::new(cx - half, y, 2 * half, 1), rgb(ui::SLATE));
            }
        }

        let angle = hub.t * TAU / SPIN_SECONDS;
        let sprite = self
            .sprites
            .kart(self.selected, angle, ELEVATION, PIXELS_PER_VOXEL);
        let (ax, ay) = sprite.anchor;
        let bob = round((hub.t * 2.4).sin() * 0.6);
        let x = round(f64::from(cx) - ax);
        canvas.blit(&sprite.image, x, round(f64::from(ground) - ay) + bob);

        Text::new(&KART_COLOR_NAMES[self.selected].to_uppercase())
            .ink(ink)
            .scale(2)
            .outline(ui::NIGHT)
            .shadow(ui::NIGHT)
            .center()
            .draw(canvas, cx, ground + 20);

        for (rect, direction) in [(ARROW_LEFT, -1), (ARROW_RIGHT, 1)] {
            let tip = f64::from(rect.center_x() + direction * rect.w / 2);
            let back = f64::from(rect.center_x() - direction * rect.w / 2);
            let shape = [
                (tip, f64::from(rect.center_y())),
                (back, f64::from(rect.y)),
                (back, f64::from(rect.bottom() - 1)),
            ];
            draw::polygon(canvas, rgb(ui::YELLOW), &shape);
            draw::outline(canvas, rgb(ui::NIGHT), &shape);
        }

        for (ramp, [_, main, _]) in KART_RAMPS.iter().enumerate() {
            let rect = swatch(ramp);
            // The chosen one is framed in yellow and marked with a dot.
            if ramp == self.selected {
                ui::plate(canvas, rect.inflated(6, 6), ui::YELLOW);
            }
            ui::plate(canvas, rect, *main);
        }
        let dot = swatch(self.selected);
        ui::icon(
            canvas,
            ui::Icon::Dot,
            dot.center_x() - 2,
            dot.center_y() - 2,
            ui::NIGHT,
        );
        button(canvas, ACCEPT, "ACEPTAR", false, true);
        hint(canvas, "←→ elegir, Intro aceptar, Esc volver");
    }
}
