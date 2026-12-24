//! The brain panel: what the policy sees and what it decides, for one kart.
//!
//! What does not change is painted once; each frame copies it and draws the moving parts.
//! Nothing is computed here: the data comes from whoever drives the kart ([`BrainData`]).
//!
//! - Sensors: the rays as the network receives them (the observation, not a fresh cast), in a
//!   fan with the kart at the bottom. The distance is on a square-root scale, so the near rays
//!   stay readable. Each ray takes the colour of its distance, warm when near and cool when far.
//! - Action (VOL, ACE, FRE): steering, throttle and brake, as held by the driver.
//! - Value: V(s) at every decision over the last seconds.
//! - Observation: the other numbers the network receives (speed, heading error, slip, wheel).
//!   If it has the drift button, the turbo it has earned (DER) instead of the wheel, which VOL
//!   already tells.
//! - The ray that moves the wheel the most is white (MIRA), and those that sabotage blinds are
//!   grey.

use std::f64::consts::{FRAC_PI_2, PI};

use kart_core::drift::DriftState;
use kart_render::draw::{self, Point};
use kart_render::font::LINE;
use kart_render::hud::Hud;
use kart_render::palette::RAY_RAMP;
use kart_render::rect::Rect;
use kart_render::sparks::{level_ink, level_of};
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, ease_out, rgb};

use crate::play::drivers::VALUE_SECONDS;
use crate::play::sabotage::Sabotage;

const SLIDE_SECONDS: f64 = 0.35;
/// Guide arcs of the fan, besides the range itself (m).
const RING_METERS: [f64; 2] = [10.0, 30.0];
/// Ink of each distance, near to far: the ramp of the rays in the world without its red, which
/// means error.
const RAY_INKS: &[u8] = RAY_RAMP.split_at(1).1;

const WIDTH: i32 = 100;
const PAD: i32 = 3;
/// The fan is a half ellipse, wider than tall to fit the panel.
const FAN_RX: i32 = 40;
const FAN_RY: i32 = 26;
/// Pitch of the bar rows.
const ROW: i32 = 8;
/// Label and value columns of a bar row.
const LABEL_W: i32 = 19;
const VALUE_W: i32 = 29;
const BAR_X: i32 = PAD + LABEL_W;
const BAR_W: i32 = WIDTH - 2 * PAD - LABEL_W - VALUE_W;
const CHART_H: i32 = 11;

// Rows of the panel, from the top.
const Y_HEAD: i32 = 3;
const CENTER: (i32, i32) = (WIDTH / 2, 14 + FAN_RY);
const Y_FAN_LABELS: i32 = CENTER.1 + 3;
const Y_STEER: i32 = Y_FAN_LABELS + 10;
const Y_THROTTLE: i32 = Y_STEER + ROW;
const Y_BRAKE: i32 = Y_THROTTLE + ROW;
const Y_VALUE: i32 = Y_BRAKE + ROW + 2;
const CHART: Rect = Rect::new(PAD, Y_VALUE + 9, WIDTH - 2 * PAD, CHART_H);
const Y_CELLS: i32 = CHART.y + CHART_H + 3;
const CELL_W: i32 = (WIDTH - 2 * PAD - 4) / 2;
const HEIGHT: i32 = Y_CELLS + 2 * ROW + 2;
/// The keys of the sabotage, under everything else.
const KEYS: &str = "4 5 6 7 sabotear";
const KEYS_H: i32 = LINE + 1;

/// What the panel shows of the kart in one frame.
#[derive(Clone, Copy, Debug)]
pub struct BrainData<'a> {
    /// The last observation of the policy, if it has decided yet.
    pub observation: Option<&'a [f32]>,
    /// Steering and throttle held (negative throttle is the brake).
    pub action: (f64, f64),
    /// Its drift, if it has the button.
    pub drift: Option<&'a DriftState>,
    /// V(s) at the last decisions, the oldest first; `None` if the policy cannot tell.
    pub values: Option<&'a [f64]>,
    /// How many values a full history holds (the width of the chart).
    pub samples: usize,
    /// The ray it looks at.
    pub looks_at: Option<usize>,
    pub sabotage: &'a Sabotage,
}

/// Which edge the panel comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

pub struct BrainPanel {
    angles: Vec<f64>,
    base: Surface,
    opened_at: f64,
    /// Range of the value chart, eased so that the curve does not jump.
    low: f64,
    high: f64,
}

/// `count` values from `from` to `to`, both included.
fn spread(from: f64, to: f64, count: usize) -> impl Iterator<Item = f64> {
    let step = (to - from) / (count - 1) as f64;
    (0..count).map(move |k| {
        if k + 1 == count {
            to
        } else {
            from + k as f64 * step
        }
    })
}

/// A point of the fan: `reach` from 0 (the kart) to 1 (the range).
fn fan_point(angle: f64, reach: f64) -> (i32, i32) {
    (
        (f64::from(CENTER.0) - angle.sin() * f64::from(FAN_RX) * reach).round_ties_even() as i32,
        (f64::from(CENTER.1) - angle.cos() * f64::from(FAN_RY) * reach).round_ties_even() as i32,
    )
}

fn point((x, y): (i32, i32)) -> Point {
    (f64::from(x), f64::from(y))
}

fn decimal(value: f64) -> String {
    ui::fmt_decimal(value, 2)
}

fn signed(value: f64) -> String {
    let arrow = if value > 0.005 {
        '←'
    } else if value < -0.005 {
        '→'
    } else {
        ' '
    };
    format!("{arrow}{}", decimal(value.abs()))
}

fn angle(degrees: f64) -> String {
    let arrow = if degrees > 0.5 {
        '←'
    } else if degrees < -0.5 {
        '→'
    } else {
        ' '
    };
    format!("{arrow}{:.0}°", degrees.abs())
}

fn right_text(target: &mut Surface, value: &str, x: i32, y: i32, ink: u8) {
    Text::new(value).ink(ink).right().draw(target, x, y);
}

impl Default for BrainPanel {
    /// The sensors of the standard environment.
    fn default() -> Self {
        Self::new(11, 180.0, 60.0)
    }
}

impl BrainPanel {
    pub fn new(ray_count: usize, fov_deg: f64, ray_range: f64) -> Self {
        let half = fov_deg.to_radians() / 2.0;
        let angles = if ray_count > 1 {
            spread(-half, half, ray_count).collect()
        } else {
            vec![0.0]
        };
        let base = paint_base(&angles, ray_range);
        Self {
            angles,
            base,
            opened_at: f64::NEG_INFINITY,
            low: 0.0,
            high: 1.0,
        }
    }

    pub fn size(&self) -> (i32, i32) {
        self.base.size()
    }

    /// With the keys of the sabotage at the bottom, where they can be used.
    pub fn with_sabotage_keys(mut self) -> Self {
        let mut taller = Surface::new(WIDTH, HEIGHT + KEYS_H);
        let all = taller.rect();
        ui::plate(&mut taller, all, ui::SLATE);
        taller.blit_part(&self.base, Rect::new(0, 0, WIDTH, HEIGHT - 1), 0, 0);
        ui::hline(&mut taller, 1, HEIGHT - 1, WIDTH - 2, ui::NIGHT);
        ui::text(&mut taller, KEYS, PAD + 1, HEIGHT + 1, ui::STONE_LIGHT);
        self.base = taller;
        self
    }

    /// The panel has just been switched on: it slides in.
    pub fn open(&mut self, now: f64) {
        self.opened_at = now;
    }

    /// Top left corner: against the `side` edge of `area`, centred between `top` and `bottom`
    /// (or pinned to `top` if it does not fit), sliding in from the edge.
    pub fn position(&self, area: Rect, side: Side, top: i32, bottom: i32, now: f64) -> (i32, i32) {
        let (width, height) = self.size();
        let margin = 3;
        let slide = ease_out((now - self.opened_at) / SLIDE_SECONDS);
        let away = ((1.0 - slide) * f64::from(width + margin)).round_ties_even() as i32;
        let x = match side {
            Side::Left => area.x + margin - away,
            Side::Right => area.right() - margin - width + away,
        };
        (x, top.max(top + (bottom - top - height).div_euclid(2)))
    }

    /// Draw it at `at`, reserving its place in the `hud` so that the notices go elsewhere.
    pub fn draw(
        &mut self,
        target: &mut Surface,
        hud: Option<&mut Hud>,
        at: (i32, i32),
        data: &BrainData,
    ) {
        if let Some(hud) = hud {
            let (w, h) = self.size();
            hud.reserve(Rect::new(at.0, at.1, w, h));
        }
        target.blit(&self.base, at.0, at.1);
        let rays = self.angles.len();
        let Some(observation) = data.observation.filter(|o| o.len() >= rays + 5) else {
            return;
        };
        self.draw_fan(target, at, &observation[..rays], data);
        draw_actions(target, at, data.action);
        self.draw_value(target, at, data);
        draw_observation(target, at, &observation[rays..], data.drift);
    }

    fn draw_fan(&self, target: &mut Surface, (ox, oy): (i32, i32), rays: &[f32], data: &BrainData) {
        let (cx, cy) = (CENTER.0 + ox, CENTER.1 + oy);
        let centre = point((cx, cy));
        let tips: Vec<((i32, i32), f64)> = self
            .angles
            .iter()
            .zip(rays)
            .map(|(&angle, &distance)| {
                let distance = f64::from(distance).clamp(0.0, 1.0);
                let (x, y) = fan_point(angle, distance.sqrt());
                ((x + ox, y + oy), distance)
            })
            .collect();
        for pair in tips.windows(2) {
            let free = [centre, point(pair[0].0), point(pair[1].0)];
            draw::polygon(target, rgb(ui::NAVY_LIGHT), &free);
        }
        let outline: Vec<Point> = tips.iter().map(|&(tip, _)| point(tip)).collect();
        draw::lines(target, rgb(ui::STONE_LIGHT), false, &outline, 1);
        let mut ray = |tip: (i32, i32), ink: u8| {
            draw::line(target, rgb(ink), centre, point(tip), 1);
            target.fill_rect(Rect::centered(tip, 3, 3), rgb(ink));
        };
        for (index, &(tip, distance)) in tips.iter().enumerate() {
            let band = (distance * (RAY_INKS.len() - 1) as f64).round_ties_even() as usize;
            let blind = data.sabotage.is_blind(index, tips.len());
            ray(
                tip,
                if blind {
                    ui::STONE_LIGHT
                } else {
                    RAY_INKS[band]
                },
            );
        }
        if let Some(index) = data.looks_at.filter(|&index| index < tips.len()) {
            ray(tips[index].0, ui::WHITE);
            // In the corner of its side, which the fan never reaches.
            let y = oy + CENTER.1 - FAN_RY;
            if self.angles[index] > 0.0 {
                ui::text(target, "MIRA", ox + PAD + 1, y, ui::WHITE);
            } else {
                right_text(target, "MIRA", ox + WIDTH - PAD - 1, y, ui::WHITE);
            }
        }
        // The kart, pointing up.
        let kart = [(cx, cy - 5), (cx - 3, cy + 1), (cx + 3, cy + 1)].map(point);
        draw::polygon(target, rgb(ui::WHITE), &kart);
        draw::lines(target, rgb(ui::NIGHT), true, &kart, 1);
    }

    fn draw_value(&mut self, target: &mut Surface, (ox, oy): (i32, i32), data: &BrainData) {
        let frame = CHART.moved(ox, oy);
        let values = match data.values {
            Some(values) if values.len() >= 2 => values,
            other => {
                let message = if other.is_none() {
                    "SIN ESTIMACIÓN"
                } else {
                    "CALCULANDO…"
                };
                Text::new(message).ink(ui::STONE_LIGHT).center().draw(
                    target,
                    frame.center_x(),
                    frame.y + 3,
                );
                return;
            }
        };
        let least = values.iter().copied().fold(f64::INFINITY, f64::min);
        let most = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (most - least).max(0.25 * least.abs().max(most.abs()).max(1.0));
        let middle = (most + least) / 2.0;
        self.low += (middle - span * 0.6 - self.low) * 0.2;
        self.high += (middle + span * 0.6 - self.high) * 0.2;
        let inner = frame.inflated(-4, -4);
        let step = f64::from(inner.w - 1) / (data.samples.max(2) - 1) as f64;
        let height = |value: f64| {
            f64::from(inner.bottom() - 1)
                - (value - self.low) / (self.high - self.low) * f64::from(inner.h - 1)
        };
        let points: Vec<Point> = values
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let x = f64::from(inner.right() - 1) - (values.len() - 1 - i) as f64 * step;
                let y = height(value)
                    .max(f64::from(inner.y))
                    .min(f64::from(inner.bottom() - 1));
                (x.round_ties_even(), y.round_ties_even())
            })
            .collect();
        if self.low < 0.0 && 0.0 < self.high {
            let zero = height(0.0).round_ties_even() as i32;
            for x in (inner.x..inner.right()).step_by(2) {
                target.set(x, zero, rgb(ui::STONE));
            }
        }
        let (first, last) = (points[0], points[points.len() - 1]);
        let floor = f64::from(inner.bottom() - 1);
        let mut area = points.clone();
        area.extend([(last.0, floor), (first.0, floor)]);
        draw::polygon(target, rgb(ui::NAVY), &area);
        draw::lines(target, rgb(ui::YELLOW), false, &points, 1);
        let dot = (last.0 as i32, last.1 as i32);
        target.fill_rect(Rect::centered(dot, 3, 3), rgb(ui::WHITE));
        let newest = ui::fmt_decimal(values[values.len() - 1], 1);
        right_text(
            target,
            &newest,
            ox + WIDTH - PAD - 1,
            oy + Y_VALUE + 1,
            ui::WHITE,
        );
    }
}

/// The part of the panel that never changes.
fn paint_base(angles: &[f64], ray_range: f64) -> Surface {
    let mut base = Surface::new(WIDTH, HEIGHT);
    ui::plate(&mut base, Rect::new(0, 0, WIDTH, HEIGHT), ui::SLATE);
    ui::text(&mut base, "CEREBRO", PAD + 1, Y_HEAD, ui::YELLOW);
    let rays = format!("{} RAYOS", angles.len());
    right_text(&mut base, &rays, WIDTH - PAD - 1, Y_HEAD, ui::STONE_LIGHT);
    ui::hline(&mut base, 1, 12, WIDTH - 2, ui::NIGHT);

    let half = if angles.len() > 1 {
        angles[angles.len() - 1]
    } else {
        FRAC_PI_2.min(PI)
    };
    let (cx, cy) = CENTER;
    for meters in RING_METERS.into_iter().chain([ray_range]) {
        let ring = (meters / ray_range).min(1.0).sqrt();
        for angle in spread(-half, half, 40) {
            let (x, y) = fan_point(angle, ring);
            base.set(x, y, rgb(ui::STONE));
        }
    }
    ui::hline(&mut base, cx - FAN_RX, cy, 2 * FAN_RX + 1, ui::STONE);
    ui::text(&mut base, "←", cx - FAN_RX, cy + 3, ui::STONE_LIGHT);
    right_text(&mut base, "→", cx + FAN_RX, cy + 3, ui::STONE_LIGHT);
    Text::new(&format!("{ray_range:.0} M"))
        .ink(ui::STONE_LIGHT)
        .center()
        .draw(&mut base, cx, cy + 3);

    for (name, y) in [("VOL", Y_STEER), ("ACE", Y_THROTTLE), ("FRE", Y_BRAKE)] {
        ui::text(&mut base, name, PAD + 1, y + 1, ui::STONE_LIGHT);
        let bar = Rect::new(BAR_X, y, BAR_W, ROW - 1);
        if y == Y_STEER {
            ui::bar_centered(&mut base, bar, 0.0, ui::GREEN);
        } else {
            ui::bar(&mut base, bar, 0.0, ui::GREEN);
        }
    }
    ui::text(&mut base, "V(S)", PAD + 1, Y_VALUE + 1, ui::STONE_LIGHT);
    let history = format!("{VALUE_SECONDS:.0} S");
    ui::text(&mut base, &history, PAD + 28, Y_VALUE + 1, ui::STONE);
    ui::plate_edged(&mut base, CHART, ui::NIGHT, ui::STONE);
    base
}

fn draw_actions(target: &mut Surface, (ox, oy): (i32, i32), (steer, throttle): (f64, f64)) {
    let right = ox + WIDTH - PAD - 1;
    let bar = |y: i32| Rect::new(ox + BAR_X, oy + y, BAR_W, ROW - 1);
    ui::bar_centered(target, bar(Y_STEER), steer, ui::BLUE);
    right_text(target, &signed(steer), right, oy + Y_STEER + 1, ui::TEXT);
    let pedals = [
        (Y_THROTTLE, throttle.max(0.0), ui::GREEN),
        (Y_BRAKE, (-throttle).max(0.0), ui::ORANGE),
    ];
    for (y, value, ink) in pedals {
        ui::bar(target, bar(y), value, ink);
        right_text(target, &decimal(value), right, oy + y + 1, ui::TEXT);
    }
}

/// `numbers` is the observation after the rays: speed, sine and cosine of the heading error, and
/// in the larger one also the wheel and the slip.
fn draw_observation(
    target: &mut Surface,
    (ox, oy): (i32, i32),
    numbers: &[f32],
    drift: Option<&DriftState>,
) {
    let error = f64::from(numbers[1])
        .atan2(f64::from(numbers[2]))
        .to_degrees();
    let mut entries = vec![
        ("VEL", decimal(f64::from(numbers[0])), ui::TEXT),
        ("RUM", angle(error), ui::TEXT),
    ];
    if numbers.len() >= 7 {
        entries.push(("LAT", signed(f64::from(numbers[6])), ui::TEXT));
        entries.push(match drift {
            Some(drift) if drift.active => {
                let charge = drift.charge();
                ("DER", decimal(charge), level_ink(level_of(charge)))
            }
            Some(_) => ("DER", decimal(0.0), ui::STONE_LIGHT),
            None => ("RUE", signed(f64::from(numbers[5])), ui::TEXT),
        });
    }
    for (k, (name, shown, ink)) in entries.iter().enumerate() {
        let (column, row) = (k as i32 % 2, k as i32 / 2);
        let x = ox + PAD + column * (CELL_W + 4);
        let y = oy + Y_CELLS + row * ROW;
        // Further left in the second column: with an arrow the figure is as wide as it gets.
        ui::text(target, name, x + 1 - 2 * column, y + 1, ui::STONE_LIGHT);
        right_text(target, shown, x + CELL_W - 2, y + 1, *ink);
    }
}
