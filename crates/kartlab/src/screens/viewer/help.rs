//! The keys of the viewer (H).

use kart_render::surface::Surface;

use crate::panels::overlays::help_plate;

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
    help_plate(&ROWS, LEFT)
}
