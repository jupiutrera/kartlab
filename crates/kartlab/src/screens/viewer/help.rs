//! The keys of the viewer (H).

use kart_render::surface::Surface;
use kart_render::ui;

use crate::panels::overlays::{HelpRow, build_help};

/// Keys and actions, in two columns: the first [`LEFT`] rows go on the left.
pub const ROWS: [(&str, &str); 31] = [
    ("M", "cambiar de modo"),
    ("Esc", "volver"),
    ("← →", "versión o kart"),
    ("Re Pág", "10 atrás"),
    ("Av Pág", "10 adelante"),
    ("Inicio", "la primera"),
    ("Fin", "la última"),
    ("Rueda", "elegir versión"),
    ("WASD", "conducir"),
    ("Mayús", "derrape y turbo"),
    ("Tab", "piloto automático"),
    ("Intro", "repetir"),
    ("J", "enjambre"),
    ("4 5 6 7", "sabotear a la IA"),
    ("0", "quitar el sabotaje"),
    ("1 2 3", "Puerto, Cañón, Meseta"),
    ("E", "otra evaluación"),
    ("N", "circuito aleatorio"),
    ("R", "reiniciar"),
    ("C", "cambiar de cámara"),
    ("V", "cambiar la luz"),
    ("G", "ver los rayos"),
    ("B", "panel cerebro"),
    ("L", "modo ligero"),
    ("P", "pausa"),
    ("S", "cámara lenta"),
    ("F3", "diagnóstico"),
    ("F9", "sonido"),
    ("F11", "pantalla completa"),
    ("F12", "captura"),
    ("H", "ayuda"),
];
pub const LEFT: usize = 16;

/// The plate with every key.
pub fn plate() -> Surface {
    let column = |rows: &[(&'static str, &'static str)]| {
        rows.iter()
            .map(|&(key, action)| HelpRow {
                key,
                action,
                heading: false,
            })
            .collect()
    };
    build_help(None, &[column(&ROWS[..LEFT]), column(&ROWS[LEFT..])])
}

/// The plate in the middle of a dimmed frame.
pub(super) fn draw(canvas: &mut Surface, plate: &Surface) {
    let whole = canvas.rect();
    ui::dither(canvas, whole, 2, ui::NIGHT);
    let x = (canvas.width() - plate.width()) / 2;
    let y = (canvas.height() - plate.height()) / 2;
    canvas.blit(plate, x, y);
}
