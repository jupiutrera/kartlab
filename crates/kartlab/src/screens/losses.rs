//! Where the player loses time to the AI: the best lap of a time trial on the map of the
//! circuit, stretch by stretch.

use std::sync::Arc;

use kart_core::timetrial::Record;
use kart_core::track::Track;
use kart_render::draw;
use kart_render::hud::format_delta;
use kart_render::palette::{Ink, ink};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

use crate::app::{Activity, Context, Event, Key};
use crate::panels::map::{CircuitMap, HEADER, header, hints};
use crate::paths::Paths;
use crate::play::practice::{BestLap, Practice};
use crate::play::rival::{LOSS, Stretch, WIN, compare, losses};
use crate::play::settings::Settings;
use crate::screens::drive::{DriveOptions, DriveScreen};
use crate::sound::{Cue, Music};

const STRIP: i32 = 153;
const KEYS: i32 = 167;
/// Losses with a number on the map.
const MARKS: usize = 3;
const FASTER: Ink = ink::LEAF_LIGHT;
const SLOWER: Ink = ui::RED;
const EVEN: Ink = ui::STONE_LIGHT;

pub struct LossesScreen {
    picture: Surface,
    track: Arc<Track>,
    /// Where time is lost, the worst first.
    worst: Vec<Stretch>,
    practice: Option<Setup>,
}

/// What it takes to go over one of the stretches.
struct Setup {
    paths: Paths,
    options: DriveOptions,
    /// The settings that `options` goes with: they can be changed from a stretch.
    settings: Settings,
    mine: BestLap,
    ai: Record,
}

impl LossesScreen {
    pub fn new(track: &Arc<Track>, mine: &Record, ai: &Record) -> Self {
        let stretches = compare(mine, ai, track.length);
        let mut worst = losses(&stretches);
        worst.truncate(MARKS);
        let mut picture = paint(track, &stretches, &worst, mine.lap_time - ai.lap_time);
        keys(&mut picture, 0);
        Self {
            picture,
            track: Arc::clone(track),
            worst,
            practice: None,
        }
    }

    /// With this the player can go over the stretches with a number.
    pub fn with_practice(
        mut self,
        paths: &Paths,
        options: DriveOptions,
        mine: BestLap,
        ai: Record,
    ) -> Self {
        keys(&mut self.picture, self.worst.len());
        self.practice = Some(Setup {
            paths: paths.clone(),
            options,
            settings: Settings::load(&paths.settings()),
            mine,
            ai,
        });
        self
    }

    /// Drive the stretch at `index` of the worst ones.
    fn drive(&mut self, index: usize, ctx: &mut Context) {
        let (Some(setup), Some(&zone)) = (&mut self.practice, self.worst.get(index)) else {
            return;
        };
        let now = Settings::load(&setup.paths.settings());
        setup.options.take_changes(&setup.settings, &now);
        setup.settings = now;
        ctx.sound.play(Cue::Accept);
        let (mine, ai) = (setup.mine.clone(), setup.ai.clone());
        let practice = Practice::new(&self.track, zone, index + 1, mine, ai);
        let options = setup.options.clone();
        let screen = DriveScreen::with_practice(&setup.paths, options, practice);
        ctx.open(Box::new(screen));
    }
}

/// The row of keys, with those for `stretches` of them.
fn keys(canvas: &mut Surface, stretches: usize) {
    canvas.fill_rect(
        Rect::new(0, KEYS, CANVAS_W, CANVAS_H - KEYS),
        rgb(ui::NIGHT),
    );
    let mut keys = vec![("Esc", "volver")];
    match stretches {
        0 => {}
        1 => keys.insert(0, ("Intro", "entrenar ese tramo")),
        2 => keys
            .splice(0..0, [("Intro", "entrenar el peor"), ("2", "el otro")])
            .for_each(drop),
        _ => keys
            .splice(0..0, [("Intro", "entrenar el peor"), ("2 3", "los otros")])
            .for_each(drop),
    }
    hints(canvas, KEYS + 1, &keys);
}

fn paint(track: &Track, stretches: &[Stretch], worst: &[Stretch], total: f64) -> Surface {
    let field = Rect::new(12, HEADER + 6, CANVAS_W - 24, STRIP - HEADER - 12);
    let map = CircuitMap::new(track, field);
    let mut canvas = map.background.clone();
    let width = (map.radius - 1).max(2);
    for stretch in stretches {
        let ink = match stretch.lost {
            lost if lost > LOSS => SLOWER,
            lost if lost < WIN => FASTER,
            _ => EVEN,
        };
        // Short of the next one, so that the stretches can be told apart.
        let points: Vec<_> = (0..=6)
            .map(|k| {
                let share = 0.92 * f64::from(k) / 6.0;
                let s = stretch.from + (stretch.to - stretch.from) * share;
                map.on_road(track, s, 0.0)
            })
            .collect();
        draw::lines(&mut canvas, rgb(ink), false, &points, width);
    }
    // The ends of those with a number.
    for s in worst.iter().flat_map(|zone| [zone.from, zone.to]) {
        let reach = f64::from(map.radius + 2) / f64::from(map.radius) * track.half_width;
        let ends = [reach, -reach].map(|side| map.on_road(track, s, side));
        draw::lines(&mut canvas, rgb(ui::YELLOW), false, &ends, 1);
    }
    // The worst on top.
    for (index, zone) in worst.iter().enumerate().rev() {
        mark(&mut canvas, &map, track, zone, index + 1);
    }

    header(&mut canvas, "DÓNDE PIERDES", ui::WHITE, &track.name);
    let right = CANVAS_W - 5;
    Text::new(&format!("Total: {} contra la IA", seconds(total)))
        .right()
        .draw(&mut canvas, right, 7);
    let text = match worst.first() {
        Some(zone) => format!("Peor tramo: pierdes {} s", ui::fmt_decimal(zone.lost, 2)),
        None => "No pierdes en ningún tramo".to_owned(),
    };
    let ink = if worst.is_empty() { FASTER } else { ui::YELLOW };
    Text::new(&text)
        .ink(ink)
        .right()
        .draw(&mut canvas, right, 19);

    canvas.fill_rect(Rect::new(0, STRIP, CANVAS_W, KEYS - STRIP), rgb(ui::SLATE));
    ui::hline(&mut canvas, 0, STRIP, CANVAS_W, ui::NIGHT);
    let legend = [(FASTER, "ganas"), (EVEN, "igual"), (SLOWER, "pierdes")];
    for (k, (ink, name)) in (0..).zip(legend) {
        let x = 60 + 75 * k;
        canvas.fill_rect(Rect::new(x, STRIP + 4, 10, 5), rgb(ink));
        ui::text(&mut canvas, name, x + 14, STRIP + 3, ui::TEXT);
    }
    canvas
}

/// `-1,87 s`.
fn seconds(gap: f64) -> String {
    format!("{} s", format_delta(gap))
}

/// The number of a loss, beside the road at its middle, on the side with room.
fn mark(canvas: &mut Surface, map: &CircuitMap, track: &Track, zone: &Stretch, number: usize) {
    let middle = (zone.from + zone.to) / 2.0;
    let half = track.half_width;
    let beside = |side: f64| {
        let (x, y) = map.on_road(track, middle, side * half);
        let (cx, cy) = map.on_road(track, middle, 0.0);
        let far = f64::from(map.radius + 7) / f64::from(map.radius);
        (cx + (x - cx) * far, cy + (y - cy) * far)
    };
    let field = Rect::new(0, HEADER, CANVAS_W, STRIP - HEADER).inflated(-14, -14);
    // Where the mark is whole and covers less road.
    let clear = |(x, y): draw::Point| {
        if !field.contains((x as i32, y as i32)) {
            return -1.0;
        }
        track
            .points
            .iter()
            .map(|p| {
                let (px, py) = map.at(p[0], p[1]);
                (px - x).hypot(py - y)
            })
            .fold(f64::INFINITY, f64::min)
    };
    let (left, right) = (beside(1.0), beside(-1.0));
    // Halfway between two pieces of road both sides are the same but for the last decimal.
    let (x, y) = if clear(left) > clear(right) + 0.5 {
        left
    } else {
        right
    };
    let plate = Rect::centered((x.round() as i32, y.round() as i32), 9, 11);
    ui::plate(canvas, plate, ui::YELLOW);
    Text::new(&number.to_string()).ink(ui::NIGHT).center().draw(
        canvas,
        plate.center_x(),
        plate.y + 2,
    );
}

impl Activity for LossesScreen {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        let can = self.practice.is_some() && !self.worst.is_empty();
        match event {
            Event::KeyDown(Key::Enter | Key::Char('1')) if can => self.drive(0, ctx),
            Event::KeyDown(Key::Char('2')) => self.drive(1, ctx),
            Event::KeyDown(Key::Char('3')) => self.drive(2, ctx),
            Event::KeyDown(Key::Escape | Key::Enter | Key::Char('m')) => {
                ctx.sound.play(Cue::Back);
                ctx.close();
            }
            _ => {}
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        ctx.sound.music(Music::Calm);
        canvas.blit(&self.picture, 0, 0);
    }
}
