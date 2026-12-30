//! A duel on the driving screen: the karts of the generations, what there is to say about them,
//! the panel with how the AI is learning and the table at the end. The rules are in
//! [`crate::play::duel`].

use kart_core::kart::DT;
use kart_core::race::Racer;
use kart_render::CANVAS_W;
use kart_render::hud::{Hud, format_delta};
use kart_render::palette::{Ink, kart_ink, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, fmt_clock};
use kart_render::view::GameView;

use super::ghosts::{Around, Ghost};
use super::mode::Round;
use crate::panels::racehud::clear_of_panels;
use crate::play::Banner;
use crate::play::duel::{Duel, Generation, LIVES, Verdict, practice};
use crate::play::session::COUNTDOWN_FRAMES;
use crate::sound::Cue;

/// The colours of the karts: the beginners, and then each generation the next one.
const RAMPS: [usize; 4] = [3, 4, 5, 2];
/// The arms of the X where a beginner ended (m).
const WRECK_REACH: f64 = 1.6;
/// Rows of the table: the last generations raced against.
const TABLE_ROWS: usize = 6;
const PANEL_W: i32 = 130;

/// It lasts as many laps as the player does.
pub(super) struct DuelRace {
    pub duel: Duel,
    pub round: Round,
    /// The beginners, on the first lap.
    pub beginners: Vec<Ghost>,
    /// Which of them have left their X on the ground, one bit each.
    wrecks: u32,
}

/// The colour of kart `k` of the duel: never that of the player, `mine`.
fn ramp(k: usize, mine: usize) -> usize {
    let free = RAMPS.into_iter().filter(|&ramp| ramp != mine);
    free.cycle().nth(k).unwrap_or_default()
}

impl DuelRace {
    pub fn new(duel: Duel) -> Self {
        Self {
            duel,
            round: Round::new(u32::MAX),
            beginners: Vec::new(),
            wrecks: 0,
        }
    }

    pub fn restart(&mut self) {
        self.duel.restart();
        self.round = Round::new(u32::MAX);
        self.beginners.clear();
    }

    /// The ground has been painted again, without any X.
    pub fn clean_ground(&mut self) {
        self.wrecks = 0;
    }

    /// The player ends a lap. What to say and what to play.
    pub fn on_lap(&mut self, lap: f64, by_hand: bool) -> (String, Cue) {
        let (duel, session) = (&mut self.duel, &mut self.round.session);
        session.valid &= by_hand;
        let verdict = duel.on_lap(lap);
        let (banner, cue) = match verdict {
            Verdict::Waiting => (None, Cue::Lap),
            Verdict::Beaten => (Some(Banner::Beaten), Cue::Record),
            Verdict::Lost => (Some(Banner::Lost), Cue::LastLap),
            Verdict::Won => (Some(Banner::Won), Cue::Finish),
            Verdict::Over => (Some(Banner::Over), Cue::Finish),
        };
        session.banner = banner.map(|banner| (banner, session.steps));
        if duel.is_over() {
            session.finished_step = Some(session.steps);
        }
        let mut text = announcement(duel, verdict);
        if session.valid && !duel.save_mark() {
            text.push_str(", marca sin guardar");
        }
        (text, cue)
    }

    /// The gap to the generation on the track (s): negative is ahead of it.
    pub fn gap(&self, racer: &Racer) -> Option<f64> {
        let rival = self.duel.rival()?;
        let driven = racer.progress.distance - f64::from(racer.laps()) * racer.track.length;
        (driven > 1.0).then(|| racer.lap_time() - rival.drive.time_at(driven))
    }

    /// The rows of the results with their colours.
    pub fn result_rows(&self) -> Vec<(String, Ink)> {
        result_rows(&self.duel, self.round.session.valid)
    }

    /// The time of the lap for the beginners (s): they drive during the countdown too.
    fn clock(&self, racer: &Racer) -> f64 {
        let waiting = COUNTDOWN_FRAMES.saturating_sub(self.round.session.frame);
        racer.lap_time() - f64::from(waiting) * DT
    }

    /// The karts at this moment of the lap: the beginners, and `rival` for the generation that
    /// is on the track. `mine` is the colour of the player.
    pub fn place(&mut self, around: &Around, racer: &Racer, mine: usize, rival: &mut Ghost) {
        let clock = self.clock(racer);
        let duel = &self.duel;
        self.beginners
            .resize_with(duel.beginners().len(), Ghost::default);
        let generations = duel.beginners().iter().zip(&mut self.beginners);
        for (k, (generation, ghost)) in generations.enumerate() {
            let moment = (&generation.drive, clock + generation.head_start());
            ghost.follow(around, Some(moment), &tag(duel, generation), ramp(k, mine));
        }
        let generation = duel.rival().filter(|_| !duel.is_over());
        let name = generation.map_or(String::new(), |generation| tag(duel, generation));
        let moment = generation.map(|generation| (&generation.drive, racer.lap_time()));
        rival.follow(around, moment, &name, ramp(duel.beaten as usize, mine));
    }

    /// Paint on the ground the X of the beginners that are out.
    pub fn mark_wrecks(&mut self, game: &mut GameView, racer: &Racer, mine: usize) {
        let clock = self.clock(racer);
        let first_lap = racer.laps() == 0;
        for (k, generation) in self.duel.ladder.beginners.iter().enumerate() {
            let ended = clock + generation.head_start() >= generation.lap_time();
            if self.wrecks >> k & 1 == 0 && (!first_lap || ended) {
                let (x, y) = generation.wreck();
                let ink = kart_ink(ramp(k, mine));
                game.world.texture.cross(x, y, WRECK_REACH, ink);
                self.wrecks |= 1 << k;
            }
        }
    }
}

/// The tag over the kart of a generation. The beginners carry how long they have practised.
fn tag(duel: &Duel, generation: &Generation) -> String {
    if generation.beginner {
        practice(generation.steps)
    } else if generation.veteran {
        "La mejor IA".to_owned()
    } else {
        format!("Gen {}", duel.number())
    }
}

/// Over the track, in the middle: the generation and its lap, the gap to it, the lives, and how
/// much it has practised.
pub fn panel(canvas: &mut Surface, hud: &mut Hud, duel: &Duel, delta: Option<f64>) {
    let h = if duel.learning() { 28 } else { 22 };
    let x = clear_of_panels(hud.reserved(), (CANVAS_W - PANEL_W) / 2, 3, PANEL_W, h);
    let y = 3;
    ui::plate(canvas, hud.reserve(Rect::new(x, y, PANEL_W, h)), ui::SLATE);
    let title = match (duel.rival(), duel.ladder.complete) {
        (Some(rival), _) if rival.veteran => "La mejor IA".to_owned(),
        (_, true) => format!("Generación {}/{}", duel.number(), duel.ladder.count()),
        (_, false) => format!("Generación {}", duel.number()),
    };
    Text::new(&title).ink(ui::YELLOW).draw(canvas, x + 5, y + 4);
    // One square per life: red while it lasts.
    for life in 0..LIVES as i32 {
        let ink = if (life as u32) < duel.lives {
            ui::RED
        } else {
            ui::NIGHT
        };
        let left = x + PANEL_W - 5 - 7 * (LIVES as i32 - life) + 2;
        canvas.fill_rect(Rect::new(left, y + 5, 5, 5), rgb(ink));
    }
    let (left, right, right_ink) = match duel.rival() {
        Some(rival) => {
            let (gap, ink) = match delta {
                Some(delta) if delta <= 0.0 => (format_delta(delta), ui::GREEN),
                Some(delta) => (format_delta(delta), ui::RED),
                None => (practice(rival.steps), ui::STONE_LIGHT),
            };
            (
                format!("IA {}", fmt_clock(Some(rival.lap_time()))),
                gap,
                ink,
            )
        }
        None if duel.learning() => (
            "Está aprendiendo".to_owned(),
            practice(duel.learned),
            ui::WHITE,
        ),
        None => ("Aún no sabe".to_owned(), String::new(), ui::WHITE),
    };
    let ty = y + 13;
    Text::new(&left)
        .ink(ui::STONE_LIGHT)
        .tabular()
        .draw(canvas, x + 5, ty);
    Text::new(&right)
        .ink(right_ink)
        .right()
        .tabular()
        .draw(canvas, x + PANEL_W - 5, ty);
    if duel.learning() {
        let room = PANEL_W - 10;
        let share = duel.learned as f64 / duel.total_steps.max(1) as f64;
        let done = (f64::from(room) * share.clamp(0.0, 1.0)) as i32;
        canvas.fill_rect(Rect::new(x + 5, y + 23, room, 2), rgb(ui::NIGHT));
        canvas.fill_rect(Rect::new(x + 5, y + 23, done, 2), rgb(ui::YELLOW));
    }
}

/// What to say when a lap ends.
fn announcement(duel: &Duel, verdict: Verdict) -> String {
    let next = |rival: &Generation| {
        let (time, hours) = (fmt_clock(Some(rival.lap_time())), practice(rival.steps));
        if rival.veteran {
            format!("La mejor IA: {hours} de práctica, {time}")
        } else {
            format!("Generación {}: {hours} de práctica, {time}", duel.number())
        }
    };
    match (verdict, duel.rival()) {
        // What went wrong is of no use to the player.
        (Verdict::Waiting, _) if duel.problem.is_some() => "La IA no ha podido aprender".to_owned(),
        (Verdict::Waiting, _) | (Verdict::Beaten, None) => "La IA sigue aprendiendo".to_owned(),
        (Verdict::Beaten, Some(rival)) => next(rival),
        (Verdict::Lost, _) => ui::plural(u64::from(duel.lives), "vida", "vidas"),
        (Verdict::Won, _) => "Has superado a todas las generaciones".to_owned(),
        (Verdict::Over, _) => format!("Te ha parado la generación {}", duel.number()),
    }
}

/// The table at the end: cells apart by two spaces, as the results card takes them.
fn result_rows(duel: &Duel, valid: bool) -> Vec<(String, Ink)> {
    let mut rows = vec![("Gen  IA  Tú".to_owned(), ui::STONE_LIGHT)];
    let from = duel.laps.len().saturating_sub(TABLE_ROWS);
    rows.extend(duel.laps[from..].iter().map(|lap| {
        let ai = lap
            .ai
            .map_or("no llega".to_owned(), |time| fmt_clock(Some(time)));
        let mine = fmt_clock(Some(lap.mine));
        let ink = if lap.won { ui::YELLOW } else { ui::STONE_LIGHT };
        (format!("{}  {ai}  {mine}", lap.generation), ink)
    }));
    let count = ui::plural(u64::from(duel.beaten), "generación", "generaciones");
    rows.push((format!("Has superado {count}"), ui::WHITE));
    rows.push(if !valid {
        (
            "Sin marca con piloto automático".to_owned(),
            ui::STONE_LIGHT,
        )
    } else if duel.is_record() {
        ("Nueva marca".to_owned(), ui::YELLOW)
    } else {
        (format!("Tu marca: {}", duel.mark), ui::STONE_LIGHT)
    });
    rows
}
