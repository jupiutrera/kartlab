//! The keys of the viewer (H).

use kart_render::surface::Surface;

use crate::panels::overlays::help_plate;
use crate::play::keys::Keys;

/// Keys and actions of the modes that show the AI, in two columns: the first [`LEFT`] rows go on
/// the left.
pub const ROWS: [(&str, &str); 27] = [
    ("M", "cambiar de modo"),
    ("Esc", "volver"),
    ("← →", "versión o kart"),
    ("Re Pág", "10 atrás"),
    ("Av Pág", "10 adelante"),
    ("Inicio", "la primera"),
    ("Fin", "la última"),
    ("Rueda", "elegir versión"),
    ("J", "enjambre"),
    ("4 5 6 7", "sabotear a la IA"),
    ("0", "quitar el sabotaje"),
    ("1 2 3", "Puerto, Cañón, Meseta"),
    ("E", "otra evaluación"),
    ("N", "circuito aleatorio"),
    ("R", "reiniciar"),
    ("P", "pausa"),
    ("S", "cámara lenta"),
    ("C", "cambiar de cámara"),
    ("V", "cambiar la luz"),
    ("G", "ver los rayos"),
    ("B", "panel cerebro"),
    ("L", "modo ligero"),
    ("F3", "diagnóstico"),
    ("F9", "sonido"),
    ("F11", "pantalla completa"),
    ("F12", "captura"),
    ("H", "ayuda"),
];
pub const LEFT: usize = 14;

/// The same for the race against the AI. The first two are the keys of the player.
pub const RACE_ROWS: [(&str, &str); 13] = [
    ("Flechas/WASD", "conducir"),
    ("Mayús/Espacio", "derrapar"),
    ("Esc o P", "pausa"),
    ("C", "cámara"),
    ("V", "luz"),
    ("G", "rayos"),
    ("B", "cerebro"),
    ("L", "modo ligero"),
    ("F3", "diagnóstico"),
    ("F9", "sonido"),
    ("F11", "pantalla completa"),
    ("F12", "captura"),
    ("H", "ayuda"),
];
pub const RACE_LEFT: usize = 7;

/// The plate with every key: those of the race against the AI, or those of the other modes.
pub fn plate(race: bool, keys: &Keys) -> Surface {
    if race {
        let (steering, drifting) = (keys.steering(), keys.drifting());
        let mut rows: [(&str, &str); RACE_ROWS.len()] = RACE_ROWS;
        (rows[0].0, rows[1].0) = (&steering, &drifting);
        help_plate(&rows, RACE_LEFT)
    } else {
        help_plate(&ROWS, LEFT)
    }
}
