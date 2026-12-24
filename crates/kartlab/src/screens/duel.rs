//! What a duel adds to the driving screen: which generation is on the track, how it is learning,
//! and the table at the end. The rules are in [`crate::play::duel`].

use kart_render::CANVAS_W;
use kart_render::hud::{Hud, format_delta};
use kart_render::palette::{Ink, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Text, fmt_clock};

use crate::panels::racehud::clear_of_panels;
use crate::play::duel::{Duel, Generation, LIVES, Verdict, practice};

/// Rows of the table: the last generations raced against.
const TABLE_ROWS: usize = 6;
const PANEL_W: i32 = 130;

/// The tag over the kart of a generation. The beginners carry how long they have practised.
pub fn tag(duel: &Duel, generation: &Generation) -> String {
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
pub fn announcement(duel: &Duel, verdict: Verdict) -> String {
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
pub fn result_rows(duel: &Duel, valid: bool) -> Vec<(String, Ink)> {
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
