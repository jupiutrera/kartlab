//! Training curves: reading metrics.csv and drawing the reward chart.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::SystemTime;

use kart_render::draw;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, rgb};

use crate::play::drivers::format_steps;

/// One line of metrics.csv, by column name.
pub type MetricsRow = HashMap<String, f64>;

/// Reads metrics.csv when it changes; a half-written last line waits for the next time.
#[derive(Debug)]
pub struct MetricsReader {
    path: PathBuf,
    modified: Option<SystemTime>,
    rows: Vec<MetricsRow>,
}

impl MetricsReader {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            modified: None,
            rows: Vec::new(),
        }
    }

    pub fn rows(&self) -> &[MetricsRow] {
        &self.rows
    }

    /// Read the file again if it has changed. A missing or busy file keeps what there was.
    /// Returns whether there are new rows.
    pub fn refresh(&mut self) -> bool {
        let Ok(modified) = std::fs::metadata(&self.path).and_then(|file| file.modified()) else {
            return false;
        };
        if self.modified == Some(modified) {
            return false;
        }
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return false;
        };
        self.modified = Some(modified);
        let rows = parse(&text);
        let changed = rows.len() != self.rows.len();
        if changed {
            self.rows = rows;
        }
        changed
    }
}

/// The complete lines under the header whose every value is a number.
fn parse(text: &str) -> Vec<MetricsRow> {
    let mut lines = text
        .split_inclusive('\n')
        .filter(|line| line.ends_with('\n'))
        .map(str::trim_end);
    let Some(header) = lines.next() else {
        return Vec::new();
    };
    let names: Vec<&str> = header.split(',').collect();
    lines
        .filter_map(|line| {
            let values = line
                .split(',')
                .map(|value| value.trim().parse::<f64>().ok())
                .collect::<Option<Vec<_>>>()?;
            (values.len() == names.len()).then(|| {
                names
                    .iter()
                    .map(|&name| name.to_owned())
                    .zip(values)
                    .collect()
            })
        })
        .collect()
}

const TITLE: &str = "RECOMPENSA MEDIA";
const TITLE_SHORT: &str = "RECOMPENSA";

/// Mean episode reward against training steps, in a plate of `size` canvas pixels.
#[derive(Clone, Copy, Debug)]
pub struct RewardChart {
    pub size: (i32, i32),
    /// A logarithmic step axis (ticks at 10k, 100k, 1M), which keeps the early versions of a
    /// progression readable.
    pub log_x: bool,
}

impl RewardChart {
    /// Draw it with its top left corner at `at`. `marker` is the steps of the version on screen,
    /// shown as a vertical line with a dot on the curve.
    pub fn draw(
        &self,
        canvas: &mut Surface,
        at: (i32, i32),
        rows: &[MetricsRow],
        marker: Option<u64>,
    ) {
        // On a picture of its own: the positions are rounded from its corner, not the canvas's,
        // and nothing sticks out.
        let mut picture = Surface::new(self.size.0, self.size.1);
        self.paint(&mut picture, rows, marker);
        canvas.blit(&picture, at.0, at.1);
    }

    fn paint(&self, canvas: &mut Surface, rows: &[MetricsRow], marker: Option<u64>) {
        let whole = canvas.rect();
        ui::plate(canvas, whole, ui::SLATE);
        let title = if ui::measure(TITLE) <= whole.w - 6 {
            TITLE
        } else {
            TITLE_SHORT
        };
        ui::text(canvas, title, whole.x + 3, whole.y + 3, ui::STONE_LIGHT);
        let axis = if self.log_x { 8 } else { 0 }; // room for the step ticks
        let frame = Rect::new(whole.x + 3, whole.y + 13, whole.w - 6, whole.h - 16 - axis);
        ui::plate_edged(canvas, frame, ui::NIGHT, ui::STONE);
        let inner = frame.inflated(-2, -2);
        let points: Vec<(f64, f64)> = rows
            .iter()
            .filter_map(|row| Some((*row.get("steps")?, *row.get("reward_mean")?)))
            .filter(|(_, reward)| !reward.is_nan())
            .collect();
        if points.len() < 2 {
            let lines = ui::wrap("ESPERANDO DATOS…", inner.w - 6, 1);
            for (line, row) in lines.iter().zip(0..) {
                let (x, y) = (inner.x + 3, inner.y + 3 + row * ui::LINE);
                ui::text(canvas, line, x, y, ui::STONE_LIGHT);
            }
            return;
        }
        let along = |steps: f64| {
            if self.log_x {
                steps.max(1.0).log10()
            } else {
                steps
            }
        };
        let first = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let last = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let (x0, x1) = if self.log_x {
            ((first / 2.0).max(1.0).log10(), last.max(2.0).log10())
        } else {
            (0.0, last.max(1.0))
        };
        let y0 = points.iter().map(|p| p.1).fold(0.0, f64::min);
        let y1 = points.iter().map(|p| p.1).fold(1.0, f64::max);
        let plot = inner.inflated(-4, -4);
        // A position on the axis (already along it) and a reward, to a pixel.
        let pixel = |x: f64, y: f64| {
            let x = x.max(x0).min(x1);
            let px = f64::from(plot.x) + (x - x0) / (x1 - x0) * f64::from(plot.w - 1);
            let py = f64::from(plot.bottom() - 1) - (y - y0) / (y1 - y0) * f64::from(plot.h - 1);
            (px.round_ties_even() as i32, py.round_ties_even() as i32)
        };
        if y0 < 0.0 {
            let zero = pixel(x0, 0.0).1;
            for x in (plot.x..plot.right()).step_by(2) {
                canvas.set(x, zero, rgb(ui::STONE));
            }
        }
        if self.log_x {
            for tick in [10_000, 100_000, 1_000_000, 10_000_000] {
                let position = along(tick as f64);
                if !(x0..=x1).contains(&position) {
                    continue;
                }
                let px = pixel(position, y0).0;
                ui::vline(canvas, px, frame.bottom() - 3, 2, ui::STONE_LIGHT);
                let label = format_steps(tick).replace("10,0", "10");
                let label = Text::new(&label).ink(ui::STONE_LIGHT).center();
                // The last tick may be on the very edge, and its label must not leave the panel.
                let middle = px.min(whole.right() - 2 - label.width() / 2);
                label.draw(canvas, middle, frame.bottom() + 2);
            }
        }
        let curve: Vec<draw::Point> = points
            .iter()
            .map(|&(x, y)| {
                let (px, py) = pixel(along(x), y);
                (f64::from(px), f64::from(py))
            })
            .collect();
        draw::lines(canvas, rgb(ui::YELLOW), false, &curve, 1);
        if let Some(marker) = marker {
            let position = along(marker as f64);
            let mx = pixel(position, y0).0;
            ui::vline(canvas, mx, plot.y, plot.h, ui::ORANGE);
            let value = interpolate(position, points.iter().map(|&(x, y)| (along(x), y)));
            let my = pixel(position, value).1;
            canvas.fill_rect(Rect::new(mx - 2, my - 2, 5, 5), rgb(ui::NIGHT));
            canvas.fill_rect(Rect::new(mx - 1, my - 1, 3, 3), rgb(ui::ORANGE));
        }
        // The scale: the curve rises to the right, so the top goes on the left.
        let top = format!("{y1:.0}");
        ui::text(canvas, &top, inner.x + 2, inner.y + 2, ui::STONE_LIGHT);
        Text::new(&format!("{y0:.0}"))
            .ink(ui::STONE_LIGHT)
            .right()
            .draw(canvas, inner.right() - 2, inner.bottom() - 8);
    }
}

/// The value of a curve at `x`, flat beyond its ends. The points go from left to right.
fn interpolate(x: f64, mut points: impl Iterator<Item = (f64, f64)>) -> f64 {
    let Some(mut left) = points.next() else {
        return 0.0;
    };
    if x < left.0 {
        return left.1;
    }
    for right in points {
        // Points that share a place (steps 0 and 1 on a log axis): the last one counts.
        if x < right.0 {
            return left.1 + (x - left.0) * (right.1 - left.1) / (right.0 - left.0);
        }
        left = right;
    }
    left.1
}
