//! What goes over everything: the message, the help and the text field.

use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::ui::{self, Icon, LINE, Text, rgb};
use kart_render::{CANVAS_H, CANVAS_W};

use super::{EditorApp, MAP, Tone};

const HELP_ROWS: [(&str, &str); 17] = [
    ("Arrastrar esquina", "mover (Ctrl: de 5 en 5 m)"),
    ("Clic en un borde", "añadir una esquina"),
    ("Clic der. / Supr", "quitar la esquina o el cruce"),
    ("Rueda sobre esquina", "radio ±2 m (Mayús ±10 m)"),
    ("Rueda, + / -, F", "zoom y encuadrar"),
    ("Botón central / Espacio", "mover la vista"),
    ("Flechas", "mover la esquina 1 m (Mayús 10)"),
    ("Re Pág / Av Pág", "anchura ±1 m"),
    ("D / Mayús + D", "cambiar el decorado"),
    ("F2", "cambiar el nombre"),
    ("C", "hacer cruce donde se corta"),
    ("Clic en una X", "elegir un cruce"),
    ("B / O", "puente / rama de arriba"),
    ("Arrastrar la meta", "moverla (solo si hay cruces)"),
    ("Ctrl + Z / Ctrl + Y", "deshacer / rehacer"),
    ("Ctrl + S", "guardar (Mayús: guardar como)"),
    ("F5 / F6", "conducir / que la IA aprenda"),
];

impl EditorApp {
    pub(super) fn draw_overlays(&self, canvas: &mut Surface) {
        self.draw_toast(canvas);
        if self.help {
            draw_help(canvas);
        }
        self.draw_prompt(canvas);
    }

    fn draw_toast(&self, canvas: &mut Surface) {
        let Some(toast) = &self.toast else { return };
        let (colour, symbol) = match toast.tone {
            Tone::Ok => (ui::GREEN, Some(Icon::Check)),
            Tone::Error => (ui::RED, Some(Icon::Cross)),
            Tone::Warn => (ui::YELLOW, Some(Icon::Warn)),
            Tone::Info => (ui::TEXT, None),
        };
        let lead = if symbol.is_some() { 9 } else { 0 };
        let mut lines = ui::wrap(&toast.text, MAP.w - 24 - lead, 1);
        lines.truncate(5);
        let widest = lines.iter().map(|line| ui::measure(line)).max();
        let width = widest.unwrap_or(0) + 10 + lead;
        let height = lines.len() as i32 * LINE + 5;
        let plate = Rect::new(MAP.center_x() - width / 2, 4, width, height);
        ui::plate(canvas, plate, ui::NAVY);
        if let Some(symbol) = symbol {
            ui::icon(canvas, symbol, plate.x + 4, plate.y + 4, colour);
        }
        for (k, line) in (0..).zip(&lines) {
            ui::text(
                canvas,
                line,
                plate.x + 5 + lead,
                plate.y + 3 + k * LINE,
                colour,
            );
        }
    }

    fn draw_prompt(&self, canvas: &mut Surface) {
        let Some(prompt) = &self.prompt else { return };
        let plate = Rect::centered(MAP.center(), (MAP.w - 16).min(200), 47);
        ui::plate(canvas, plate, ui::NAVY);
        ui::text(canvas, prompt.label(), plate.x + 5, plate.y + 5, ui::YELLOW);
        let field = Rect::new(plate.x + 5, plate.y + 16, plate.w - 10, 13);
        ui::plate_edged(canvas, field, ui::NIGHT, ui::STONE);
        let shown = ui::ellipsize_start(&prompt.text, field.w - 8);
        let width = ui::measure(&shown);
        if prompt.selected && !shown.is_empty() {
            let marked = Rect::new(field.x + 2, field.y + 2, width + 3, 9);
            canvas.fill_rect(marked, rgb(ui::NAVY_LIGHT));
        }
        ui::text(canvas, &shown, field.x + 4, field.y + 3, ui::TEXT);
        // The caret blinks twice a second.
        if (self.now * 2.0) as i64 % 2 == 0 && !prompt.selected {
            ui::vline(canvas, field.x + 5 + width, field.y + 2, 9, ui::WHITE);
        }
        let below = plate.bottom() - 13;
        if prompt.is_full() {
            let hint = format!("LÍMITE DE {} CARACTERES", prompt.max_chars());
            ui::text(canvas, &hint, plate.x + 5, below, ui::YELLOW);
        } else {
            let hint = "INTRO ACEPTAR, ESC CANCELAR";
            ui::text(canvas, hint, plate.x + 5, below, ui::STONE_LIGHT);
        }
    }
}

fn draw_help(canvas: &mut Surface) {
    let plate = Rect::new(4, 3, CANVAS_W - 8, CANVAS_H - 6);
    ui::plate(canvas, plate, ui::NAVY);
    ui::text(canvas, "AYUDA", plate.x + 6, plate.y + 5, ui::YELLOW);
    Text::new("H O ESC CIERRAN")
        .ink(ui::STONE_LIGHT)
        .right()
        .draw(canvas, plate.right() - 6, plate.y + 5);
    ui::hline(canvas, plate.x + 1, plate.y + 14, plate.w - 2, ui::NIGHT);
    let keys = HELP_ROWS.iter().map(|(key, _)| ui::measure(key));
    let column = keys.max().unwrap_or(0) + 10;
    for (row, (key, what)) in (0..).zip(HELP_ROWS) {
        let y = plate.y + 19 + row * LINE;
        ui::text(canvas, key, plate.x + 6, y, ui::TEXT);
        let x = plate.x + 6 + column;
        debug_assert!(x + ui::measure(what) < plate.right(), "cut: {what}");
        ui::text(canvas, what, x, y, ui::STONE_LIGHT);
    }
}
