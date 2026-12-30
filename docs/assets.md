# Procedencia de recursos

Todo el material gráfico, tipográfico y sonoro del proyecto es original o tiene licencia libre. Cada recurso que entra en el repositorio se anota aquí.

## Reglas

- Nada de personajes, sprites, circuitos, nombres, logotipos, música ni sonidos de Nintendo ni de otros juegos comerciales.
- Gráficos y sonidos generados por código o con licencia CC0.
- Si algún día entra una fuente, con licencia SIL Open Font License (OFL) y su texto junto a ella en `assets/`.

## Recursos de fuera

| Recurso | Tipo | Fichero | Autor | Licencia | Origen | Añadido |
| --- | --- | --- | --- | --- | --- | --- |
| Resurrect 64 | Paleta de 64 colores usada en todo el juego | `assets/palettes/resurrect-64.hex` | Kerrie Lake | Publicada en Lospec para uso libre (una lista de colores) | [lospec.com/palette-list/resurrect-64](https://lospec.com/palette-list/resurrect-64) | 2026-11-04 |

La versión en Python usaba además IBM Plex Mono, IBM Plex Sans y Silkscreen, las tres con licencia OFL. Están en la etiqueta `python-final`; el juego de ahora no las usa.

## Material propio

Todo lo demás se dibuja o se sintetiza por código, sin recursos externos:

- **Letra de la interfaz**: mapa de bits original de 5×7 con tildes (`crates/kart-render/src/font.rs`). Los números grandes y los rótulos salen de ella (`bigtext.rs`), también «KART LAB» en la pantalla de título.
- **Mundo**: suelo, cielo, karts, árboles, arbustos, postes, paneles con flechas, pórticos, gradas, banderas, conos, puente, sombras, chispas y rachas de aire (`crates/kart-render/src/`).
- **Interfaz**: placas, iconos, HUD, paneles y mapas (`crates/kart-render/src/ui.rs` y `hud.rs`, `crates/kartlab/src/panels/`).
- **Circuitos de exhibición** (Puerto, Cañón y Meseta): trazados diseñados para este proyecto (`crates/kart-core/src/tracksets.rs`).
- **Circuitos en fichero** (`tracks/ejemplo.json`, «Bahía del Faro»; `tracks/ocho.json` y `tracks/ocho_puente.json`, «Lazo del Molino»): diseños originales. No copian ningún circuito de otros juegos.
- **Circuitos aleatorios y de evaluación**: generados a partir de una semilla (`crates/kart-core/src/track.rs`).
- **Sonidos** (motor, derrape y sus niveles, hierba, golpes, cuenta atrás, vueltas y menú): osciladores y ruido (`crates/kartlab/src/sound/synth.rs`). No hay ficheros de audio.
- **Música** (tema de los menús y tema de carrera): compuesta para este juego y escrita nota a nota en `crates/kartlab/src/sound/music.rs`.
- **IA de serie** (`assets/ia/de-serie/`): el entrenamiento del 24 de diciembre de 2026 (`docs/experimentos.md`), hecho con este programa y sin datos de nadie. Lleva la configuración, las métricas, el mejor modelo y 8 de sus versiones.
- **Capturas de la documentación** (`docs/img/`): hechas con el propio juego.
