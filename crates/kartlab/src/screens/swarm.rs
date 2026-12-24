//! The swarm: two hundred karts of four versions of the AI leave the line at once, and in a
//! minute and a half it is clear which ones can drive.

use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::track::Track;
use kart_render::draw;
use kart_render::palette::Ink;
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, Text, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

use crate::app::{Activity, Context, Event, Key, Stepper};
use crate::panels::map::{CircuitMap, HEADER, header, hints};
use crate::play::drivers::{Version, format_steps};
use crate::play::swarm::{Fate, Swarm, SwarmKart};
use crate::sound::{Cue, Music};

/// The strip with the versions, above the keys.
const STRIP: i32 = 153;
const KEYS: i32 = 167;
/// Ink of the karts of each version and of the crosses they leave, from the first version to
/// the last.
const INKS: [(Ink, Ink); 4] = [(15, 10), (18, 24), (ui::CYAN, 45), (ui::WHITE, ui::STONE)];

pub struct SwarmScreen {
    track: Arc<Track>,
    config: EnvConfig,
    versions: Vec<Version>,
    swarm: Swarm,
    map: CircuitMap,
    stepper: Stepper,
}

impl SwarmScreen {
    /// `versions` go from the first to the last (see [`pick_versions`]) and `config` is the
    /// environment they were trained in.
    ///
    /// [`pick_versions`]: crate::play::swarm::pick_versions
    pub fn new(
        versions: Vec<Version>,
        track: Arc<Track>,
        config: EnvConfig,
    ) -> Result<Self, String> {
        let field = Rect::new(6, HEADER + 4, CANVAS_W - 12, STRIP - HEADER - 8);
        Ok(Self {
            swarm: Swarm::new(versions.clone(), &track, &config)?,
            map: CircuitMap::new(&track, field),
            stepper: Stepper::default(),
            track,
            config,
            versions,
        })
    }

    pub fn swarm(&self) -> &Swarm {
        &self.swarm
    }

    /// Where a kart is on the canvas.
    pub fn pixel(&self, kart: &SwarmKart) -> (i32, i32) {
        let (s, lateral) = kart.place();
        let (x, y) = self.map.on_road(&self.track, s, lateral);
        (x.round_ties_even() as i32, y.round_ties_even() as i32)
    }

    /// Where a kart is painted: the two best versions take the same line at the same time, and
    /// one would hide the other, so each goes one pixel to its side.
    fn painted(&self, kart: &SwarmKart) -> (i32, i32) {
        let lane = match self.versions.len() - kart.group {
            1 => 1.0,
            2 => -1.0,
            _ => 0.0,
        };
        let (s, lateral) = kart.place();
        let [(x, y), (left_x, left_y)] =
            [lateral, lateral + 1.0].map(|lateral| self.map.on_road(&self.track, s, lateral));
        let (dx, dy) = (left_x - x, left_y - y);
        let lane = lane / dx.hypot(dy).max(1e-9);
        (
            (x + dx * lane).round_ties_even() as i32,
            (y + dy * lane).round_ties_even() as i32,
        )
    }

    fn restart(&mut self) {
        if let Ok(swarm) = Swarm::new(self.versions.clone(), &self.track, &self.config) {
            self.swarm = swarm;
            self.stepper.reset();
        }
    }

    fn paint(&self, canvas: &mut Surface) {
        canvas.blit(&self.map.background, 0, 0);
        let of = |group: usize| INKS[group.min(INKS.len() - 1)];
        for kart in self.swarm.karts.iter().filter(|k| k.fate == Fate::Out) {
            let (x, y) = self.pixel(kart);
            ui::icon(canvas, Icon::Cross, x - 2, y - 2, of(kart.group).1);
        }
        // All the outlines go first, so that a crowd is not a black stain, and the last version
        // on top: it is the one to look at.
        let mut driving: Vec<_> = self
            .swarm
            .karts
            .iter()
            .filter(|kart| kart.fate == Fate::Driving)
            .map(|kart| (kart.group, self.painted(kart)))
            .collect();
        driving.sort_by_key(|&(group, _)| group);
        for &(_, (x, y)) in &driving {
            canvas.fill_rect(Rect::new(x - 2, y - 2, 4, 4), rgb(ui::NIGHT));
        }
        for &(group, (x, y)) in &driving {
            canvas.fill_rect(Rect::new(x - 1, y - 1, 2, 2), rgb(of(group).0));
        }

        header(canvas, "ENJAMBRE", ui::WHITE, &self.track.name);
        Text::new(&format!("QUEDAN {}", self.swarm.left()))
            .ink(ui::YELLOW)
            .scale(2)
            .shadow(ui::NIGHT)
            .right()
            .tabular()
            .draw(canvas, CANVAS_W - 5, 4);
        Text::new(&ui::fmt_clock(Some(self.swarm.time())))
            .ink(ui::STONE_LIGHT)
            .right()
            .tabular()
            .draw(canvas, CANVAS_W - 5, 19);

        canvas.fill_rect(Rect::new(0, STRIP, CANVAS_W, KEYS - STRIP), rgb(ui::SLATE));
        ui::hline(canvas, 0, STRIP, CANVAS_W, ui::NIGHT);
        let column = CANVAS_W / self.versions.len().max(1) as i32;
        for (group, version) in self.versions.iter().enumerate() {
            let x = column * group as i32 + 5;
            draw::circle(
                canvas,
                rgb(of(group).0),
                (f64::from(x) + 2.0, f64::from(STRIP) + 6.0),
                2,
            );
            let steps = match version.policy.steps {
                0 => "0 pasos".to_owned(),
                steps => format_steps(steps),
            };
            let width = ui::text(canvas, &steps, x + 8, STRIP + 3, ui::TEXT);
            let left = self.swarm.left_of(group).to_string();
            Text::new(&left)
                .ink(ui::YELLOW)
                .tabular()
                .draw(canvas, x + 8 + width + 6, STRIP + 3);
        }

        canvas.fill_rect(
            Rect::new(0, KEYS, CANVAS_W, CANVAS_H - KEYS),
            rgb(ui::NIGHT),
        );
        let keys: &[(&str, &str)] = if self.swarm.is_over() {
            &[("Intro", "repetir"), ("J", "volver")]
        } else {
            &[("J", "volver")]
        };
        hints(canvas, KEYS + 1, keys);
    }
}

impl Activity for SwarmScreen {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        match event {
            Event::KeyDown(Key::Escape | Key::Char('j')) => {
                ctx.sound.play(Cue::Back);
                ctx.close();
            }
            Event::KeyDown(Key::Enter) if self.swarm.is_over() => {
                ctx.sound.play(Cue::Accept);
                self.restart();
            }
            _ => {}
        }
    }

    fn frame(&mut self, canvas: &mut Surface, ctx: &mut Context) {
        ctx.sound.music(Music::Calm);
        let steps = if ctx.interactive {
            self.stepper.steps(ctx.dt)
        } else {
            1
        };
        for _ in 0..steps {
            if !self.swarm.is_over() {
                self.swarm.step();
            }
        }
        self.paint(canvas);
    }
}
