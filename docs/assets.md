# Procedencia de recursos

Todo el material gráfico, tipográfico y sonoro del proyecto es original o tiene licencia libre. Cada recurso que entra en el repositorio se anota aquí.

## Reglas

- Nada de personajes, sprites, circuitos, nombres, logotipos, música ni sonidos de Nintendo ni de otros juegos comerciales.
- Gráficos generados por código o con licencia CC0.
- Fuentes con licencia SIL Open Font License (OFL). El texto de la licencia se guarda junto a la fuente en `assets/`.

## Recursos

| Recurso | Tipo | Fichero | Autor | Licencia | Origen | Añadido |
| --- | --- | --- | --- | --- | --- | --- |
| IBM Plex Mono (Regular y SemiBold) | Fuente de la interfaz: cifras y vista de depuración | `assets/fonts/ibm-plex-mono/` | IBM Corp. | SIL OFL 1.1 (`OFL.txt` junto a la fuente) | [google/fonts](https://github.com/google/fonts/tree/main/ofl/ibmplexmono) | 2026-11-04 |
| IBM Plex Sans (Regular y SemiBold) | Fuente de la interfaz: textos | `assets/fonts/ibm-plex-sans/` | IBM Corp. | SIL OFL 1.1 (`OFL.txt` junto a la fuente) | [IBM/plex](https://github.com/IBM/plex/tree/master/packages/plex-sans/fonts/complete/ttf) | 2026-11-04 |
| Silkscreen | Fuente pixel para las etiquetas del mundo (320×180) y el rótulo y el aviso «Pulsa una tecla» de la pantalla de título | `assets/fonts/silkscreen/` | The Silkscreen Project Authors (Jason Kottke) | SIL OFL 1.1 (`OFL.txt` junto a la fuente) | [google/fonts](https://github.com/google/fonts/tree/main/ofl/silkscreen) | 2026-11-04 |
| Resurrect 64 | Paleta de 64 colores usada en todo el mundo | `assets/palettes/resurrect-64.hex` | Kerrie Lake | Publicada en Lospec para uso libre (una lista de colores) | [lospec.com/palette-list/resurrect-64](https://lospec.com/palette-list/resurrect-64) | 2026-11-04 |

## Material propio

- **Circuitos escaparate** (Puerto, Cañón y Meseta): trazados diseñados para este proyecto en `src/kartlab/sim/showcase.py`.
- **Circuito de ejemplo en fichero** (`tracks/ejemplo.json`, «Bahía del Faro»): diseño original hecho para este proyecto; no copia ningún circuito de otros juegos.
- **Circuito en 8 con cruce a nivel** (`tracks/ocho.json`, «Lazo del Molino») y la captura `docs/img/circuito-ocho.png`: diseño original hecho para este proyecto (cinco esquinas y un cruce a 90°); no copia ningún circuito de otros juegos. La captura es del propio visor.
- **Editor de circuitos** (`src/kartlab/show/editor.py`) y su captura `docs/img/editor.png`: interfaz dibujada por código con la paleta de la vista cenital y las fuentes IBM Plex Mono ya listadas arriba; la captura es del propio editor sobre `tracks/ejemplo.json`. `docs/img/editor-cruces.png` es otra captura suya, con un circuito en ocho dibujado en él. Sin recursos externos nuevos.
- **Circuitos aleatorios y de evaluación**: generados por código a partir de una semilla (`src/kartlab/sim/track.py`).
- **Vista cenital de depuración**: colores, pianos, línea de meta y flechas dibujados por código (`src/kartlab/render/topdown.py`). La paleta definitiva del juego se elige en la fase 4.
- **Contrarreloj** (fantasma azul con halo aditivo, etiqueta «Récord» y diferencia verde o roja del HUD): dibujados por código con la paleta Resurrect 64 y las fuentes ya anotadas (`src/kartlab/render/view.py`, `src/kartlab/show/drive.py`). Los récords de cada jugador se guardan en `records/` y no entran en el repositorio. Captura `docs/img/contrarreloj.png` generada con el propio juego. Sin recursos externos.
- **Efectos del barrido** (chispas, estela y destello del impulso, marcas en el asfalto y barra de carga): partículas y rectángulos dibujados por código con colores de la paleta Resurrect 64 (`src/kartlab/render/scene.py` y `view.py`). Sin recursos externos.
- **Pantalla de título del visor** (`src/kartlab/show/title.py`): el rótulo «KART LAB» es la fuente Silkscreen dibujada sin suavizado con un degradado de colores de la paleta Resurrect 64, contorno y relieve, escalada con el mismo factor entero que el mundo; la franja de cuadros que se desplaza y el destello son rectángulos y polígonos dibujados por código. El fondo es el propio mundo 3D con el mejor modelo conduciendo. Sin recursos externos.
- **Paneles del visor de exhibición** (`src/kartlab/show/overlays.py`, `scenes.py`, `viewer.py`): barra de versiones, clasificación, tarjetas, ayuda y avisos, dibujados por código con las fuentes IBM Plex.
- **Vista cerebro** (`src/kartlab/show/brain.py`) y su captura `docs/img/cerebro.png`: radar de rayos, barras y minigráfica del valor estimado dibujados por código con colores de la paleta Resurrect 64 y las fuentes IBM Plex; la captura es del propio visor. Sin recursos externos.
- **Capturas de la documentación** (`docs/img/`: `fase-4-persecucion.png`, `fase-5-titulo.png`, `fase-5-visor.png`, `fase-5-progresion.png`, `fase-5-carrera.png`, `fase-5-demo.png`, `derrape.png`): generadas con el propio proyecto, sin recursos externos. Los vídeos (`videos/`, ignorado por git) se renderizan con el mismo código.
