# Tests de Python y su equivalente en Rust

Tabla para retirar la versión de Python (fase 4). Una fila por cada fichero de `tests/`.

Rutas abreviadas:

- `rules/`, `parity/`: `crates/kart-core/tests/rules/`, `crates/kart-core/tests/parity/`.
- `render/`: `crates/kart-render/tests/`. `render src/`: tests dentro de `crates/kart-render/src/`.
- `train/`: `crates/kart-train/tests/`.
- `app/`: `crates/kartlab/tests/`.

**PENDIENTE (integrador)** marca lo que depende de las pantallas `menu`, `visor` y `conducir`, que no estaban en la rama donde se hizo esta tabla. Al fusionar hay que comprobarlo contra `app/menu*`, `app/visor.rs` y los tests de conducir, y cambiar la marca.

Los datos de referencia de `tests/golden/` se grabaron con Python y se quedan como valores fijos. Los scripts `generate*.py` dejan de funcionar al borrar `src/`: un cambio buscado en la física, los circuitos o el dibujo tendrá que volver a grabarlos desde Rust.

## Tabla

| Python | Rust que lo cubre | Sin cubrir, y por qué |
|---|---|---|
| `conftest.py`, `data/track_pins.json` | `crates/kart-core/tests/golden/track_pins.json` (copia idéntica), `rules/pins.rs` | Nada. Los circuitos de evaluación, 10 semillas de entrenamiento y los escaparates quedan fijados con las mismas tolerancias. |
| `test_brain.py` | `app/panels.rs` (panel, colores de rayos, barras, entrada, hueco libre), `app/logica/drivers.rs` (V(s) solo con el panel abierto, diez segundos) | El coste en milisegundos (depende de la máquina). Panel dentro del visor y del visor en directo: PENDIENTE (integrador). |
| `test_bridge_file.py` | `parity/files.rs` (veredictos `bridge_*`), `rules/files.rs`, `app/editor/crossings.rs` (los ochos se vuelven a guardar byte a byte) | Los casos que solo se provocaban parcheando constantes (`bridge_branches_close`, `bridge_deck_bend`). |
| `test_bridge_fit.py` | `render src/bridge.rs` | Nada. |
| `test_bridge_render.py` | `render/bridge.rs` (dibujo desde todas las alturas), `render/world.rs` (suelo y fotogramas) | El hash del suelo a altura cero se comprueba a través de los fotogramas grabados, no aparte. |
| `test_bridge_world.py` | `render src/bridge.rs`, `render src/scene.rs` (chispas a la altura del tablero y sin marcas debajo), `render/bridge.rs` (bocas, túnel, cámaras sobre el puente y sin saltos), `render/world.rs` (`frames_with_a_bridge_match_the_recorded_ones`), `render/topdown.rs` | Fantasma a la altura de su ramal y `drive --at/--lateral`: PENDIENTE (integrador, conducir). |
| `test_close_pairs.py` | `parity/files.rs` (mismos cruces y veredictos), `rules/files.rs` | El límite de memoria de `find_crossings`: era un problema de numpy. |
| `test_common.py` | `rules/files.rs` (`an_atomic_write_replaces_the_file_or_keeps_the_old_one`) | El reintento con el destino ocupado y la herencia de la prioridad baja: necesitan simular el sistema operativo y el código no permite sustituirlo. El entrenamiento es un solo proceso con hilos, así que no hay hijos que hereden. El ida y vuelta de YAML con acentos lo hacía una función que Rust no tiene (no escribe YAML propio). |
| `test_contact.py` | `rules/contact.rs`, `parity/core.rs` (`karts_bump_the_same`) | Nada relevante. |
| `test_cpu_only.py` | `app/project.rs` (ninguna dependencia de GPU en `Cargo.lock`, `softbuffer` sin características) | Las comprobaciones de PyTorch: ya no se usa. |
| `test_crossings.py` | `rules/crossings.rs`, `parity/files.rs`, `render src/scene.rs`, `render/topdown.rs` | Nada relevante. |
| `test_crossings_parallel.py` | `rules/files.rs` (`stretches_in_line_or_almost_parallel_are_not_crossings`, ochos movidos al azar), `parity/files.rs` | Nada relevante. |
| `test_crossings_render.py` | `render/bridge.rs` (la cámara de retransmisión no salta en el cruce), `render src/scene.rs`, `render/topdown.rs`, `render/world.rs` | Nada relevante. |
| `test_display.py` | `app/window.rs` (mayor escala entera) | La declaración DPI: la hace `winit`. |
| `test_docs_utf8.py` | `app/project.rs` | Nada. |
| `test_drift.py` | `rules/kart.rs` y `rules/driving.rs` (entrada, fin en hierba, turbo, rearme), `parity/core.rs` (mismas trayectorias con y sin derrape) | La comparación contra una copia literal de `step_kart`: la sustituyen las trayectorias grabadas. El derrape dibujado en `drive.py`: PENDIENTE (integrador). |
| `test_drive.py` | `render/view.rs`, `render/hud.rs` | Todo lo que es la pantalla de conducir (teclas, órdenes, capturas): PENDIENTE (integrador). |
| `test_editor.py` | `app/editor/` (`editing`, `model`, `saving`, `command`, `pictures`) | Los tests de la validación en segundo plano: en Rust es inmediata. |
| `test_editor_crossings.py` | `app/editor/crossings.rs`, `parity/files.rs` (`crossing_edits_give_the_same_designs`) | Nada relevante. |
| `test_env.py` | `rules/environment.rs`, `parity/core.rs` (observaciones y recompensas) | `check_env` y el registro en Gymnasium: no hay Gymnasium. |
| `test_hub.py` | `app/logica/settings.rs` (ajustes y colores) | Menú (teclado, ratón, pantallas, entrenamiento, `--open`): PENDIENTE (integrador). `Jugar.bat`, `.gitignore`, torch y la caché de memoria no tienen equivalente en el programa. |
| `test_hub_race.py` | `app/logica/settings.rs` | Opciones de carrera en el menú: PENDIENTE (integrador). |
| `test_import_boundaries.py` | `app/project.rs` (`kart-core` y `kart-train` no dependen de dibujo ni ventanas) | Nada. |
| `test_kart.py` | `rules/kart.rs`, `rules/driving.rs`, `parity/core.rs` | Nada relevante. |
| `test_levels.py` | `rules/bridge.rs`, `rules/driving.rs`, `rules/contact.rs`, `rules/time_trial.rs` (récords separados de los dos ochos) | El fantasma cruzando el puente sin cambiar de ramal: PENDIENTE (integrador, conducir). |
| `test_live.py` | `app/logica/drivers.rs` (pasos, kart atascado, parrilla), `app/panels.rs` (gráfica, métricas a medio escribir) | Visor en directo: PENDIENTE (integrador). |
| `test_memory.py` | Ninguno | Límites de memoria de arrays de numpy. No hay un medidor equivalente sin dependencias nuevas. |
| `test_menu_pixel.py` | `app/panels.rs`, `app/glyphs.rs` | Pantallas del menú: PENDIENTE (integrador). |
| `test_palette.py` | `render/foundations.rs` (tablas de luz y niebla grabadas), `render src/sprites.rs` | Nada relevante. |
| `test_pixel_hud.py` | `app/panels.rs`, `render/hud.rs` | Avisos y ayudas dentro de cada pantalla: PENDIENTE (integrador). |
| `test_pixel_screens.py` | `app/panels.rs` | Lo que arranca las pantallas: PENDIENTE (integrador). |
| `test_pixelui.py` | `render/foundations.rs`, `app/glyphs.rs`, `app/window.rs` (ampliación y posición del ratón) | La prohibición de fuentes vectoriales: no hay ninguna. El coste por fotograma se mide con `kartlab render-bench`. |
| `test_policyfile.py` | `train/parity.rs` y `app/logica/parity.rs` (la red da lo mismo que en Python), `train/training.rs` (`wrong_configurations_are_refused`, con `normalize_obs`) | Convertir un run de `.zip`: es del conversor de Python y desaparece con él. Antes de borrar `src/` hay que convertir los runs que se quieran conservar. |
| `test_progress.py` | `rules/progress.rs` | Nada. |
| `test_race.py` | `rules/driving.rs`, `rules/environment.rs`, `rules/progress.rs`, `parity/core.rs` | Nada relevante. |
| `test_render_floor.py` | `render src/floor.rs`, `render src/scene.rs`, `render/foundations.rs` (cámaras) | Nada relevante. |
| `test_render_scene.py` | `render src/scene.rs`, `render src/sprites.rs`, `render/world.rs`, `render/view.rs` | El presupuesto de sprites: no existe en Rust. |
| `test_sensors.py` | `rules/sensors.rs`, `parity/core.rs` | Nada relevante. |
| `test_smoke.py` | `app/cli.rs` (entrenar, ficheros, evaluar, vídeo, galería, validar y exportar) | Importaciones, ffmpeg incluido y pygame: no aplican. La captura de `drive`: PENDIENTE (integrador). |
| `test_sparks.py` | `render src/sparks.rs`, `render src/scene.rs`, `render src/topdown.rs` | Nada relevante. |
| `test_time_trial.py` | `rules/time_trial.rs` (con la misma huella de la física) | «Cada parámetro mueve la huella» (probaba el propio test). Lo de `drive.py`: PENDIENTE (integrador). |
| `test_topdown.py` | `render src/topdown.rs`, `render/topdown.rs` | Nada relevante. |
| `test_track.py` | `rules/tracks.rs`, `parity/core.rs` (`every_seed_gives_the_same_track`), `rules/pins.rs` | Nada relevante. La salida en la recta más larga entre las empatadas es una diferencia buscada. |
| `test_track_pins.py` | `rules/pins.rs` | Nada. |
| `test_trackedit.py` | `parity/files.rs`, `app/editor/model.rs` | Nada relevante. |
| `test_trackfile.py` | `parity/files.rs` (veredictos, textos, ficheros ilegibles), `rules/files.rs`, `app/cli.rs` | `drive` con un fichero: PENDIENTE (integrador). |
| `test_trackissues.py` | `parity/files.rs` (`every_design_gets_the_same_verdict_messages_and_places`) | Que el módulo de análisis no lea texto: en Rust los problemas son tipos con código. |
| `test_tracksets.py` | `rules/tracks.rs`, `rules/environment.rs` (`training_never_uses_evaluation_tracks`), `rules/pins.rs` | Nada. |
| `test_train.py` | `train/training.rs`, `train/collecting.rs`, `train/parity.rs` | Entornos en subprocesos (`spawn`): no hay. |
| `test_train_stop.py` | `train/training.rs` (`stopping_keeps_the_last_policy_and_skips_the_evaluation`), `app/logica/training.rs` | Parar desde el menú: PENDIENTE (integrador). |
| `test_training_job.py` | `app/logica/training.rs` | Nada relevante. |
| `test_trial_session.py` | `app/logica/session.rs` | La sesión dentro de `drive.py`: PENDIENTE (integrador). |
| `test_video.py` | `app/video.rs`, `app/logica/versions.rs` (elección de versiones), `app/panels.rs` (rótulos y gráfica) | Nada relevante. |
| `test_view.py` | `render/view.rs`, `app/window.rs`, `render src/scene.rs` | El presupuesto de sprites: no existe. |
| `test_viewer.py` | `app/logica/versions.rs` | Visor de exhibición: PENDIENTE (integrador). La carga en hilo y VecNormalize no existen en Rust. |
| `test_vsai.py` | `app/logica/race.rs`, `drivers.rs`, `versions.rs`, `app/panels.rs` | Escena, HUD y línea de órdenes de la carrera: PENDIENTE (integrador). |
| `test_vsai_bridge.py` | `app/logica/race.rs` | Altura del jugador al dibujar y clasificación dando la vuelta entera al puente: PENDIENTE (integrador). |
