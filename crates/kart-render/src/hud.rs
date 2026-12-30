//! The driving HUD: laps, times, speed, minimap, model and time-trial panels, and notices.
//!
//! Layout on the canvas: lap or time-trial panel top left, model panel top right, speed bottom
//! right, minimap bottom left. Every panel of a frame (these and the ones of the screens) registers its
//! rectangle with [`Hud::reserve`]; the notices and the cards are placed afterwards where no
//! panel is ([`Hud::free_rect`]), so a passing message never covers a fixed one.

use std::f64::consts::FRAC_PI_4;

use kart_core::track::Track;

use crate::camera::CameraKind;
use crate::draw;
use crate::font::{self, measure_at};
use crate::palette::{Ink, Variant, kart_ink};
use crate::rect::Rect;
use crate::surface::Surface;
use crate::ui::{self, Icon, Text, ease_out, rgb};
use crate::visual::KartVisual;
use crate::{CANVAS_H, CANVAS_W};

const MARGIN: i32 = 3;
/// Longest side of the minimap, in canvas pixels.
const MINIMAP: f64 = 56.0;
/// The kart one follows on the minimap, going up and going up and right.
const ARROWS: [[&str; 7]; 2] = [
    [
        "...#...", "...#...", "..###..", "..###..", ".#####.", ".##.##.", "#.....#",
    ],
    [
        "....###", "..#####", "#######", "....##.", "....##.", "....#..", "....#..",
    ],
];
pub const NOTICE_SECONDS: f64 = 3.0;
/// Widest the model panel gets.
const SIDE_PANEL_W: i32 = 150;

/// Time-trial figures for the HUD.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrialHud {
    /// How many laps it lasts, if it ends.
    pub laps: Option<i64>,
    pub record: Option<f64>,
    /// Gap to the record (s); negative is ahead of it.
    pub delta: Option<f64>,
    /// What to go for next.
    pub goal: Option<Goal>,
}

/// The last line of the time trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    pub name: &'static str,
    /// `None`: the name says it all.
    pub time: Option<f64>,
    pub ink: Ink,
}

/// What the HUD says in one frame.
#[derive(Clone, Debug)]
pub struct HudInfo {
    pub laps: i64,
    pub lap_time: f64,
    pub best_lap: Option<f64>,
    /// m/s
    pub speed: f64,
    /// The colour of the push that the kart has, if it has one: the speed takes it.
    pub push: Option<Ink>,
    /// Who drives, in the model panel.
    pub label: String,
    /// Colour of that kart.
    pub ramp: usize,
    /// More lines for the model panel.
    pub extra: Vec<String>,
    pub trial: Option<TrialHud>,
    /// `false`: a race HUD shows the laps and times instead. With `trial` it is the panel of
    /// the time trial.
    pub lap_panel: bool,
    /// `false` hides the model panel.
    pub label_panel: bool,
    /// How much of the model panel is in: it leaves and comes back sideways (0 to 1).
    pub label_in: f64,
    /// `false`: something else is in the corner of the minimap.
    pub minimap: bool,
    /// Which of the karts is the arrow of the minimap; the others are dots.
    pub followed: usize,
    pub camera: CameraKind,
    pub variant: Variant,
}

impl Default for HudInfo {
    fn default() -> Self {
        Self {
            laps: 0,
            lap_time: 0.0,
            best_lap: None,
            speed: 0.0,
            push: None,
            label: "Conducción manual".to_owned(),
            ramp: 0,
            extra: Vec::new(),
            trial: None,
            lap_panel: true,
            label_panel: true,
            label_in: 1.0,
            minimap: true,
            followed: 0,
            camera: CameraKind::Chase,
            variant: Variant::Day,
        }
    }
}

/// A displayed number that eases towards its target, so that it never jumps on screen.
#[derive(Clone, Copy, Debug)]
pub struct Smoothed {
    value: Option<f64>,
    rate: f64,
}

impl Smoothed {
    /// `rate` is how fast it follows (1/s).
    pub fn new(rate: f64) -> Self {
        Self { value: None, rate }
    }

    pub fn update(&mut self, target: f64, dt: f64) -> f64 {
        let value = self.value.unwrap_or(target);
        let next = value + (target - value) * (1.0 - (-self.rate * dt).exp());
        self.value = Some(next);
        next
    }
}

/// The first of the top left corners where a `w` x `h` plate fits on the canvas without touching
/// a `reserved` rectangle, or the one that covers the least.
pub fn free_rect(
    w: i32,
    h: i32,
    candidates: impl IntoIterator<Item = (i32, i32)>,
    reserved: &[Rect],
) -> Rect {
    let screen = Rect::new(0, 0, CANVAS_W, CANVAS_H);
    let mut best: Option<(i32, Rect)> = None;
    for (x, y) in candidates {
        let rect = Rect::new(x, y, w, h).clamped(&screen);
        let area: i32 = reserved.iter().map(|other| rect.clip(other).area()).sum();
        if area == 0 {
            return rect;
        }
        if best.is_none_or(|(least, _)| area < least) {
            best = Some((area, rect));
        }
    }
    best.map_or(Rect::new(0, 0, w, h), |(_, rect)| rect)
}

/// Gap to the record as `−0,42` (ahead) or `+1,03` (behind).
pub fn format_delta(delta: f64) -> String {
    let size = format!("{:.2}", delta.abs());
    let sign = if delta < 0.0 && size != "0.00" {
        '−'
    } else {
        '+'
    };
    ui::comma(&format!("{sign}{size}"))
}

/// Paint one of the [`ARROWS`] around a point, turned the way of `heading`, with a dark edge.
fn draw_arrow(canvas: &mut Surface, (x, y): (i32, i32), heading: f64, ink: Ink) {
    let eighth = draw::nearest(heading / FRAC_PI_4).rem_euclid(8);
    let grid = &ARROWS[(eighth % 2) as usize];
    // The pictures point north and northeast; the rest are quarter turns to the left.
    let quarters = (eighth - 2 + eighth % 2).div_euclid(2).rem_euclid(4);
    for (side, ink) in [(3, ui::NIGHT), (1, ink)] {
        for (row, line) in (-3..).zip(grid) {
            for (column, _) in (-3..).zip(line.bytes()).filter(|&(_, cell)| cell == b'#') {
                let (dx, dy) = (0..quarters).fold((column, row), |(dx, dy), _| (dy, -dx));
                canvas.fill_rect(Rect::centered((x + dx, y + dy), side, side), rgb(ink));
            }
        }
    }
}

/// The track as a 1 px line in a plate, painted once.
#[derive(Clone)]
struct Minimap {
    picture: Surface,
    low: [f64; 2],
    /// Canvas pixels per metre.
    scale: f64,
}

impl Minimap {
    const PAD: i32 = 6;

    fn new(track: &Track) -> Self {
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for point in &track.points {
            for axis in 0..2 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        let span = (high[0] - low[0]).max(high[1] - low[1]);
        let scale = (MINIMAP - f64::from(2 * Self::PAD)) / span;
        let size = |axis: usize| ((high[axis] - low[axis]) * scale) as i32 + 2 * Self::PAD;
        let mut map = Self {
            picture: Surface::new(size(0), size(1)),
            low,
            scale,
        };
        let line: Vec<draw::Point> = track
            .points
            .iter()
            .step_by(3)
            .map(|p| {
                let (x, y) = map.to_pixel(p[0], p[1]);
                (f64::from(x), f64::from(y))
            })
            .collect();
        let start = map.to_pixel(track.points[0][0], track.points[0][1]);
        let whole = map.picture.rect();
        ui::plate(&mut map.picture, whole, ui::SLATE);
        draw::lines(&mut map.picture, rgb(ui::STONE_LIGHT), true, &line, 1);
        map.picture
            .fill_rect(Rect::centered(start, 3, 3), rgb(ui::WHITE));
        map
    }

    fn to_pixel(&self, x: f64, y: f64) -> (i32, i32) {
        let pad = f64::from(Self::PAD);
        let px = pad + (x - self.low[0]) * self.scale;
        let py = f64::from(self.picture.height()) - pad - (y - self.low[1]) * self.scale;
        (px.round_ties_even() as i32, py.round_ties_even() as i32)
    }
}

#[derive(Clone)]
pub struct Hud {
    speed: Smoothed,
    notice: Option<(String, f64)>,
    reserved: Vec<Rect>,
    notice_rect: Option<Rect>,
    minimap: Minimap,
}

impl Hud {
    pub fn new(track: &Track) -> Self {
        Self {
            speed: Smoothed::new(10.0),
            notice: None,
            reserved: Vec::new(),
            notice_rect: None,
            minimap: Minimap::new(track),
        }
    }

    /// Forget the panels of the last frame. [`Hud::draw`] does it itself.
    pub fn begin_frame(&mut self) {
        self.reserved.clear();
    }

    /// Mark an area as taken by a panel in this frame.
    pub fn reserve(&mut self, rect: Rect) -> Rect {
        self.reserved.push(rect);
        rect
    }

    /// The panels of this frame.
    pub fn reserved(&self) -> &[Rect] {
        &self.reserved
    }

    /// [`free_rect`] among the panels of this frame.
    pub fn free_rect(
        &self,
        w: i32,
        h: i32,
        candidates: impl IntoIterator<Item = (i32, i32)>,
    ) -> Rect {
        free_rect(w, h, candidates, &self.reserved)
    }

    /// Show `text` for [`NOTICE_SECONDS`] from `now`.
    pub fn notify(&mut self, text: impl Into<String>, now: f64) {
        self.notice = Some((text.into(), now));
    }

    /// The text of the notice being shown.
    pub fn notice(&self) -> Option<&str> {
        self.notice.as_ref().map(|(text, _)| text.as_str())
    }

    /// Where the notice was last drawn.
    pub fn notice_rect(&self) -> Option<Rect> {
        self.notice_rect
    }

    pub fn minimap_size(&self) -> (i32, i32) {
        self.minimap.picture.size()
    }

    /// Draw the fixed panels; `dt` is the time since the last frame and `now` the time since the
    /// view opened.
    pub fn draw(
        &mut self,
        canvas: &mut Surface,
        karts: &[KartVisual],
        info: &HudInfo,
        dt: f64,
        now: f64,
    ) {
        self.begin_frame();
        // The panels slide in when the view opens.
        let away = ((1.0 - ease_out(now / 0.7)) * 90.0).round_ties_even() as i32;
        let (left, right, top) = (MARGIN - away, CANVAS_W - MARGIN + away, MARGIN);
        match &info.trial {
            _ if !info.lap_panel => {}
            Some(trial) => self.trial_panel(canvas, info, trial, left, top),
            None => self.lap_panel(canvas, info, left, top),
        }
        if info.label_panel {
            let top = if info.lap_panel { top } else { 27 };
            self.label_panel(canvas, info, right, top);
        }
        self.speed_panel(canvas, info, dt, right);
        if info.minimap {
            let height = self.minimap.picture.height();
            let at = (left, CANVAS_H - MARGIN - height);
            self.draw_minimap(canvas, karts, info.followed, at);
        }
    }

    fn panel(&mut self, canvas: &mut Surface, rect: Rect) {
        ui::plate(canvas, self.reserve(rect), ui::SLATE);
    }

    fn speed_panel(&mut self, canvas: &mut Surface, info: &HudInfo, dt: f64, right: i32) {
        let kmh = self.speed.update(info.speed * 3.6, dt).abs();
        let digits = measure_at("888", 2, true);
        let w = digits + 6 + ui::measure("KM/H") + 8;
        let h = 18;
        let (x, y) = (right - w, CANVAS_H - MARGIN - h);
        self.panel(canvas, Rect::new(x, y, w, h));
        Text::new(&format!("{kmh:.0}"))
            .ink(info.push.unwrap_or(ui::WHITE))
            .scale(2)
            .right()
            .tabular()
            .draw(canvas, x + 4 + digits, y + 4);
        Text::new("KM/H")
            .ink(ui::STONE_LIGHT)
            .right()
            .draw(canvas, right - 4, y + 10);
    }

    fn lap_panel(&mut self, canvas: &mut Surface, info: &HudInfo, x: i32, y: i32) {
        let w = measure_at("0:00,00", 2, true).max(ui::measure("MEJOR 0:00,00")) + 8;
        let h = 42;
        self.panel(canvas, Rect::new(x, y, w, h));
        ui::text(
            canvas,
            &format!("VUELTA {}", info.laps + 1),
            x + 4,
            y + 4,
            ui::YELLOW,
        );
        Text::new(&ui::fmt_clock(Some(info.lap_time)))
            .ink(ui::WHITE)
            .scale(2)
            .tabular()
            .draw(canvas, x + 4, y + 14);
        let best = format!("MEJOR {}", ui::fmt_clock(info.best_lap));
        ui::text(canvas, &best, x + 4, y + 31, ui::STONE_LIGHT);
    }

    /// Everything of a time trial in one place. What one looks at while driving is big: the time
    /// of this lap and its gap to the record (green ahead, orange behind, with its sign). What
    /// one goes for is small: the record and the next medal.
    fn trial_panel(
        &mut self,
        canvas: &mut Surface,
        info: &HudInfo,
        trial: &TrialHud,
        x: i32,
        y: i32,
    ) {
        let mut lines: Vec<(String, Ink)> = vec![match trial.record {
            Some(record) => (
                format!("RÉCORD {}", ui::fmt_clock(Some(record))),
                ui::STONE_LIGHT,
            ),
            None => ("SIN RÉCORD".to_owned(), ui::STONE_LIGHT),
        }];
        if let Some(goal) = trial.goal {
            let line = goal.time.map_or_else(
                || goal.name.to_owned(),
                |time| format!("{} {}", goal.name, ui::fmt_clock(Some(time))),
            );
            lines.push((line, goal.ink));
        }
        // A fixed width: the digits are tabular and the widest time is the template, so the panel
        // never grows with the times.
        let w = lines
            .iter()
            .map(|(line, _)| measure_at(line, 1, true))
            .fold(measure_at("0:00,00", 2, true), i32::max)
            .max(measure_at("RÉCORD 0:00,00", 1, true))
            + 8;
        // Without a record there is no gap, and no gap for it either.
        let gap_h = if trial.record.is_some() { 17 } else { 0 };
        let h = 31 + gap_h + 9 * lines.len() as i32;
        self.panel(canvas, Rect::new(x, y, w, h));
        let lap = info.laps + 1;
        let lap = trial.laps.map_or_else(
            || format!("VUELTA {lap}"),
            |laps| format!("VUELTA {}/{laps}", lap.min(laps)),
        );
        ui::text(canvas, &lap, x + 4, y + 4, ui::YELLOW);
        Text::new(&ui::fmt_clock(Some(info.lap_time)))
            .ink(ui::WHITE)
            .scale(2)
            .tabular()
            .draw(canvas, x + 4, y + 14);
        if trial.record.is_some() {
            let (gap, ink) = trial.delta.map_or_else(
                || ("-,--".to_owned(), ui::STONE_LIGHT),
                |delta| {
                    let ink = if delta.abs() < 0.005 {
                        ui::WHITE
                    } else if delta < 0.0 {
                        ui::GREEN
                    } else {
                        ui::ORANGE
                    };
                    (format_delta(delta), ink)
                },
            );
            Text::new(&gap)
                .ink(ink)
                .scale(2)
                .tabular()
                .draw(canvas, x + 4, y + 31);
        }
        for ((line, ink), row) in lines.iter().zip(0..) {
            Text::new(line)
                .ink(*ink)
                .tabular()
                .draw(canvas, x + 4, y + 31 + gap_h + 9 * row);
        }
    }

    fn label_panel(&mut self, canvas: &mut Surface, info: &HudInfo, right: i32, top: i32) {
        let inner = SIDE_PANEL_W - 8;
        let head = font::ellipsize(&info.label, inner - 11);
        let sub = format!("{}, {}", info.camera.short_name(), info.variant.name());
        let lines: Vec<String> = std::iter::once(sub)
            .chain(info.extra.iter().map(|text| font::ellipsize(text, inner)))
            .collect();
        let w = lines
            .iter()
            .map(|line| ui::measure(line))
            .fold(ui::measure(&head) + 11, i32::max)
            + 8;
        let h = 4 + 9 * (1 + lines.len() as i32) + 1;
        let out = (1.0 - info.label_in) * f64::from(w + MARGIN);
        let x = right - w + out.round_ties_even() as i32;
        self.panel(canvas, Rect::new(x, top, w, h));
        ui::icon_outlined(
            canvas,
            Icon::Dot,
            x + 4,
            top + 3,
            kart_ink(info.ramp),
            ui::NIGHT,
        );
        ui::text(canvas, &head, x + 14, top + 4, ui::TEXT);
        for (line, row) in lines.iter().zip(0..) {
            ui::text(canvas, line, x + 4, top + 13 + 9 * row, ui::STONE_LIGHT);
        }
    }

    fn draw_minimap(
        &mut self,
        canvas: &mut Surface,
        karts: &[KartVisual],
        followed: usize,
        at: (i32, i32),
    ) {
        canvas.blit(&self.minimap.picture, at.0, at.1);
        let (w, h) = self.minimap.picture.size();
        self.reserve(Rect::new(at.0, at.1, w, h));
        let place = |visual: &KartVisual| {
            let (x, y) = self.minimap.to_pixel(visual.kart.x, visual.kart.y);
            (at.0 + x, at.1 + y)
        };
        for (i, visual) in karts.iter().enumerate() {
            if i == followed {
                continue;
            }
            let centre = place(visual);
            canvas.fill_rect(Rect::centered(centre, 5, 5), rgb(ui::NIGHT));
            canvas.fill_rect(Rect::centered(centre, 3, 3), rgb(kart_ink(visual.ramp)));
        }
        // On top of the others, and the only one that points somewhere.
        if let Some(visual) = karts.get(followed) {
            let ink = kart_ink(visual.ramp);
            draw_arrow(canvas, place(visual), visual.kart.heading, ink);
        }
    }

    /// The notice: a plate that steps in from the nearest edge, stays and steps out. It goes where
    /// no panel of the frame is (top centre if it fits, else lower), so draw it last.
    pub fn draw_notice(&mut self, canvas: &mut Surface, now: f64) {
        let before = self.notice_rect.take();
        let Some((text, start)) = &self.notice else {
            return;
        };
        let age = now - start;
        if age > NOTICE_SECONDS {
            self.notice = None;
            return;
        }
        let text = font::ellipsize(text, CANVAS_W - 40);
        let (w, h) = (ui::measure(&text) + 10, 13);
        let spots = [3, 27, 46, 75, 100, 120, 146, 164]
            .into_iter()
            .flat_map(|y| [0, -56, 56, -112, 112].map(|dx| ((CANVAS_W - w) / 2 + dx, y)));
        // Where it already was, as long as nothing comes to that place.
        let before = before.filter(|rect| (rect.w, rect.h) == (w, h));
        let spots = before.map(|rect| (rect.x, rect.y)).into_iter().chain(spots);
        let rect = self.free_rect(w, h, spots);
        self.notice_rect = Some(rect);
        let shown = ease_out(age / 0.35).min(ease_out((NOTICE_SECONDS - age) / 0.35));
        let away = ((1.0 - shown) * f64::from(h + 4)).round_ties_even() as i32;
        let offset = if rect.y < CANVAS_H / 2 { -away } else { away };
        ui::plate(canvas, rect.moved(0, offset), ui::NAVY);
        Text::new(&text).ink(ui::YELLOW).center().draw(
            canvas,
            rect.center_x(),
            rect.y + offset + 3,
        );
    }

    /// The times of every part of the frame (ms), between the minimap and the speed.
    pub fn draw_diagnostics(
        &self,
        canvas: &mut Surface,
        fps: Option<f64>,
        timings: &[(&str, f64)],
        light_mode: bool,
    ) {
        let parts: Vec<String> = timings
            .iter()
            .map(|(name, ms)| format!("{} {}", name.to_uppercase(), ui::fmt_decimal(*ms, 1)))
            .collect();
        let head = fps
            .filter(|&fps| fps != 0.0)
            .map_or(String::new(), |fps| format!("{fps:.0} FPS  "));
        let total = ui::fmt_decimal(timings.iter().map(|(_, ms)| ms).sum(), 1);
        let mode = if light_mode { "  LIGERO" } else { "" };
        let line = format!("{head}{}  TOTAL {total} MS{mode}", parts.join("  "));
        let width = CANVAS_W - 2 * 72;
        let lines = ui::wrap(&line, width - 8, 1);
        let h = 9 * lines.len() as i32 + 3;
        let y = CANVAS_H - h - MARGIN;
        ui::plate_edged(canvas, Rect::new(72, y, width, h), ui::NIGHT, ui::STONE);
        for (text, row) in lines.iter().zip(0..) {
            ui::text(canvas, text, 76, y + 3 + 9 * row, ui::TEXT);
        }
    }
}
