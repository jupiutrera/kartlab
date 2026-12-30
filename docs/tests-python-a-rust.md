# Tests de Python y su equivalente en Rust

La versión en Python se retiró en la fase 4 de la migración. Está entera en la etiqueta `python-final`. Esta tabla dice qué test de Rust cubre lo que comprobaba cada fichero de su carpeta `tests/`.

Rutas abreviadas:

- `rules/`, `parity/`: `crates/kart-core/tests/rules/`, `crates/kart-core/tests/parity/`.
- `render/`: `crates/kart-render/tests/`. `render src/`: tests dentro de `crates/kart-render/src/`.
- `train/`: `crates/kart-train/tests/`.
- `app/`: `crates/kartlab/tests/`.

Los datos de referencia de `tests/golden/` se grabaron con Python y se quedan como valores fijos. Los scripts que los grabaron (`generate*.py`) también están en la etiqueta. Las capturas se regraban desde Rust con `KARTLAB_RECORD=1`; un cambio buscado en la física o en los circuitos necesitaría escribir cómo regrabar esos números.

## Tabla

| Python | Rust que lo cubre | Sin cubrir, y por qué |
|---|---|---|
| `conftest.py`, `data/track_pins.json` | `crates/kart-core/tests/golden/track_pins.json` (copia idéntica), `rules/pins.rs` | Nada. Los circuitos de evaluación, 10 semillas de entrenamiento y los escaparates quedan fijados con las mismas tolerancias. |
| `test_brain.py` | `app/panels.rs` (panel, colores de rayos, barras, entrada, hueco libre), `app/logica/drivers.rs` (V(s) solo con el panel abierto, diez segundos), `app/visor.rs` (`the_value_is_only_computed_while_the_panel_is_open`, `the_panel_follows_the_kart_the_camera_follows`), `app/conducir.rs` (`the_brain_follows_only_the_current_version_and_only_while_open`) | El coste en milisegundos (depende de la máquina). |
| `test_bridge_file.py` | `parity/files.rs` (veredictos `bridge_*`), `rules/files.rs`, `app/editor/crossings.rs` (los ochos se vuelven a guardar byte a byte) | Los casos que solo se provocaban parcheando constantes (`bridge_branches_close`, `bridge_deck_bend`). |
| `test_bridge_fit.py` | `render src/bridge.rs` | Nada. |
| `test_bridge_render.py` | `render/bridge.rs` (dibujo desde todas las alturas), `render/world.rs` (suelo y fotogramas) | El hash del suelo a altura cero se comprueba a través de los fotogramas grabados, no aparte. |
| `test_bridge_world.py` | `render src/bridge.rs`, `render src/scene.rs` (chispas a la altura del tablero y sin marcas debajo), `render/bridge.rs` (bocas, túnel, cámaras sobre el puente y sin saltos), `render/world.rs` (`frames_with_a_bridge_match_the_recorded_ones`), `render/topdown.rs` | Nada relevante. El fantasma a la altura de su ramal y `drive --at/--lateral`: `app/conducir.rs` (`the_ghost_reads_the_height_of_its_own_road_on_a_bridge`, `a_bridge_and_a_start_place_look_as_in_python`). |
| `test_close_pairs.py` | `parity/files.rs` (mismos cruces y veredictos), `rules/files.rs` | El límite de memoria de `find_crossings`: era un problema de numpy. |
| `test_common.py` | `rules/files.rs` (`an_atomic_write_replaces_the_file_or_keeps_the_old_one`) | El reintento con el destino ocupado y la herencia de la prioridad baja: necesitan simular el sistema operativo y el código no permite sustituirlo. El entrenamiento es un solo proceso con hilos, así que no hay hijos que hereden. El ida y vuelta de YAML con acentos lo hacía una función que Rust no tiene (no escribe YAML propio). |
| `test_contact.py` | `rules/contact.rs`, `parity/core.rs` (`karts_bump_the_same`) | Nada relevante. |
| `test_cpu_only.py` | `app/project.rs` (ninguna dependencia de GPU en `Cargo.lock`, `softbuffer` sin características) | Las comprobaciones de PyTorch: ya no se usa. |
| `test_crossings.py` | `rules/crossings.rs`, `parity/files.rs`, `render src/scene.rs`, `render/topdown.rs` | Nada relevante. |
| `test_crossings_parallel.py` | `rules/files.rs` (`stretches_in_line_or_almost_parallel_are_not_crossings`, ochos movidos al azar), `parity/files.rs` | Nada relevante. |
| `test_crossings_render.py` | `render/bridge.rs` (la cámara de retransmisión no salta en el cruce), `render src/scene.rs`, `render/topdown.rs`, `render/world.rs` | Nada relevante. |
| `test_display.py` | `app/window.rs` (mayor escala entera) | La declaración DPI: la hace `winit`. |
| `test_docs_utf8.py` | `app/project.rs` | Nada. |
| `test_drift.py` | `rules/kart.rs` y `rules/driving.rs` (entrada, fin en hierba, turbo, rearme), `parity/core.rs` (mismas trayectorias con y sin derrape) | La comparación contra una copia literal de `step_kart`: la sustituyen las trayectorias grabadas. El derrape al conducir: `app/conducir.rs` (`shift_and_space_drift_in_both_views_and_the_autopilot_never_does`). |
| `test_drive.py` | `app/conducir.rs` (`arrows_and_wasd_drive_and_opposite_keys_cancel`, `keys_switch_tracks_cameras_views_and_modes`, `restarting_goes_back_to_the_line_and_the_pause_leaves`, imágenes comparadas), `render/view.rs`, `render/hud.rs` | Nada relevante. |
| `test_editor.py` | `app/editor/` (`editing`, `model`, `saving`, `command`, `pictures`) | Los tests de la validación en segundo plano: en Rust es inmediata. |
| `test_editor_crossings.py` | `app/editor/crossings.rs`, `parity/files.rs` (`crossing_edits_give_the_same_designs`) | Nada relevante. |
| `test_env.py` | `rules/environment.rs`, `parity/core.rs` (observaciones y recompensas) | `check_env` y el registro en Gymnasium: no hay Gymnasium. |
| `test_hub.py` | `app/menu.rs` (teclado, ratón, pantallas comparadas, entrenamiento, `--open`), `app/logica/settings.rs` (ajustes y colores) | `Jugar.bat`, `.gitignore`, torch y la caché de memoria no tienen equivalente en el programa. |
| `test_hub_race.py` | `app/menu.rs` (`the_race_options_follow_the_mouse_and_the_wheel`, `looks_race`), `app/logica/settings.rs` | Nada relevante. |
| `test_import_boundaries.py` | `app/project.rs` (`kart-core` y `kart-train` no dependen de dibujo ni ventanas) | Nada. |
| `test_kart.py` | `rules/kart.rs`, `rules/driving.rs`, `parity/core.rs` | Nada relevante. |
| `test_levels.py` | `rules/bridge.rs`, `rules/driving.rs`, `rules/contact.rs`, `rules/time_trial.rs` (récords separados de los dos ochos), `app/conducir.rs` (`the_ghost_reads_the_height_of_its_own_road_on_a_bridge`) | Nada relevante. |
| `test_live.py` | `app/conducir.rs` (cambio de versión, fantasmas, gráfica, avisos y rótulos, imágenes comparadas), `app/logica/drivers.rs` (pasos, kart atascado, parrilla), `app/panels.rs` (gráfica, métricas a medio escribir) | Los rótulos dentro del túnel solo se comprueban en `render/topdown.rs`, no en el directo. |
| `test_memory.py` | Ninguno | Límites de memoria de arrays de numpy. No hay un medidor equivalente sin dependencias nuevas. |
| `test_menu_pixel.py` | `app/menu.rs` (12 tiras de imágenes de Python, sin un píxel distinto), `app/panels.rs`, `app/glyphs.rs` | Nada relevante. |
| `test_palette.py` | `render/foundations.rs` (tablas de luz y niebla grabadas), `render src/sprites.rs` | Nada relevante. |
| `test_pixel_hud.py` | `app/panels.rs`, `render/hud.rs`, `app/visor.rs` (`panels_keep_clear_of_each_other_and_notices_of_them_all`, `the_help_fits_the_canvas`), `app/conducir.rs` (imágenes comparadas) | Nada relevante. |
| `test_pixel_screens.py` | `app/panels.rs`, `app/visor.rs` (`every_mode_drives_and_draws`), `app/conducir.rs` | Nada relevante. |
| `test_pixelui.py` | `render/foundations.rs`, `app/glyphs.rs`, `app/window.rs` (ampliación y posición del ratón) | La prohibición de fuentes vectoriales: no hay ninguna. El coste por fotograma se mide con `kartlab render-bench`. Un tiempo de 59,999 s se lee «1:00,00», y no «0:60,00» como en Python: es una diferencia buscada. |
| `test_policyfile.py` | `train/parity.rs` y `app/logica/parity.rs` (la red da lo mismo que en Python), `train/training.rs` (`wrong_configurations_are_refused`, con `normalize_obs`) | Convertir un run de `.zip`: es del conversor de Python y está con él en la etiqueta. |
| `test_progress.py` | `rules/progress.rs` | Nada. |
| `test_race.py` | `rules/driving.rs`, `rules/environment.rs`, `rules/progress.rs`, `parity/core.rs` | Nada relevante. |
| `test_render_floor.py` | `render src/floor.rs`, `render src/scene.rs`, `render/foundations.rs` (cámaras) | Nada relevante. |
| `test_render_scene.py` | `render src/scene.rs`, `render src/sprites.rs`, `render/world.rs`, `render/view.rs` | El presupuesto de sprites: no existe en Rust. |
| `test_sensors.py` | `rules/sensors.rs`, `parity/core.rs` | Nada relevante. |
| `test_smoke.py` | `app/cli.rs` (entrenar, ficheros, evaluar, vídeo, galería, validar y exportar), `app/conducir.rs` (`the_commands_drive_and_live_save_captures_and_refuse_bad_tracks`) | Importaciones, ffmpeg incluido y pygame: no aplican. |
| `test_sparks.py` | `render src/sparks.rs`, `render src/scene.rs`, `render src/topdown.rs` | Nada relevante. |
| `test_time_trial.py` | `rules/time_trial.rs` (con la misma huella de la física), `app/conducir.rs` (`laps_by_hand_set_the_record_and_say_so`, `restarting_another_track_and_the_autopilot_start_or_spoil_the_lap`, `a_record_of_the_first_version_loads_and_stays_as_it_was_if_not_beaten`) | «Cada parámetro mueve la huella» (probaba el propio test). |
| `test_topdown.py` | `render src/topdown.rs`, `render/topdown.rs` | Nada relevante. |
| `test_track.py` | `rules/tracks.rs`, `parity/core.rs` (`every_seed_gives_the_same_track`), `rules/pins.rs` | Nada relevante. La salida en la recta más larga entre las empatadas es una diferencia buscada. |
| `test_track_pins.py` | `rules/pins.rs` | Nada. |
| `test_trackedit.py` | `parity/files.rs`, `app/editor/model.rs` | Nada relevante. |
| `test_trackfile.py` | `parity/files.rs` (veredictos, textos, ficheros ilegibles), `rules/files.rs`, `app/cli.rs`, `app/conducir.rs` (`the_commands_drive_and_live_save_captures_and_refuse_bad_tracks`) | Nada relevante. |
| `test_trackissues.py` | `parity/files.rs` (`every_design_gets_the_same_verdict_messages_and_places`) | Que el módulo de análisis no lea texto: en Rust los problemas son tipos con código. |
| `test_tracksets.py` | `rules/tracks.rs`, `rules/environment.rs` (`training_never_uses_evaluation_tracks`), `rules/pins.rs` | Nada. |
| `test_train.py` | `train/training.rs`, `train/collecting.rs`, `train/parity.rs` | Entornos en subprocesos (`spawn`): no hay. |
| `test_train_stop.py` | `train/training.rs` (`stopping_keeps_the_last_policy_and_skips_the_evaluation`), `app/logica/training.rs`, `app/menu.rs` (`stop_and_leave_waits_for_the_trainer_to_save`) | Nada relevante. |
| `test_training_job.py` | `app/logica/training.rs` | Nada relevante. |
| `test_trial_session.py` | `app/logica/session.rs`, `app/conducir.rs` (`the_countdown_freezes_the_controls_and_a_held_shift_starts_no_drift`, `three_laps_end_with_results_and_enter_repeats`) | Nada relevante. |
| `test_video.py` | `app/video.rs`, `app/logica/versions.rs` (elección de versiones), `app/panels.rs` (rótulos y gráfica) | Nada relevante. |
| `test_view.py` | `render/view.rs`, `app/window.rs`, `render src/scene.rs` | El presupuesto de sprites: no existe. |
| `test_viewer.py` | `app/visor.rs` (título, modos, versiones, teclas, circuitos, errores y órdenes), `app/logica/versions.rs` | La carga en hilo, la caché de vistas y VecNormalize no existen en Rust. |
| `test_vsai.py` | `app/logica/race.rs`, `drivers.rs`, `versions.rs`, `app/panels.rs`, `app/visor.rs` (`the_player_drives_with_the_arrows_or_wasd_and_s_brakes`, `enter_races_again_once_the_results_are_out`, `the_command_takes_its_options_and_saves_a_screenshot`) | Los casos que usaban un run concreto del usuario: los tests no dependen de sus ficheros. |
| `test_vsai_bridge.py` | `app/logica/race.rs`, `app/visor.rs` (`every_kart_is_drawn_at_the_height_of_its_road`, `the_standings_work_all_the_way_round_a_circuit_with_a_bridge`) | Nada relevante. |

## Capturas regrabadas

Las referencias se comparan píxel a píxel, sin margen, en Windows y en Linux. Solo se regraba una cuando el dibujo cambia a propósito, y se anota aquí.

- `drive_countdown.png`, `drive_help.png` y `drive_results_3d.png` (24 de diciembre de 2026): el halo del fantasma o el kart quedan un píxel al lado. El kart está en el centro de la pantalla (x = 160 ± 10⁻¹²) y, si el dibujo mide un número impar de píxeles, su borde cae justo entre dos. Lo decidía el último decimal de los senos, que no es igual en todos los sistemas. Ahora `draw::steady` quita ese ruido antes de redondear. Se probaron 27 reglas fijas de redondeo y ninguna reproducía todas las referencias, porque unas se grabaron con el ruido hacia un lado y otras hacia el otro.
- Funciones nuevas y repaso de los paneles (24 de diciembre de 2026):
  - `title.png`: las versiones ya no quedan debajo de «Pulsa una tecla», y sobra la línea con el nombre del entrenamiento.
  - `chart.png` y `overlays.png`: «Esperando datos…», los nombres largos y la línea de versiones caben en su sitio.
  - `menu_options.png`: filas de sonido y volumen.
  - `menu_track.png`: las flechas del circuito de evaluación van a los lados del dibujo; antes tapaban el final del nombre.
  - `menu_train.png` y `menu_job.png`: fila «Aprender un circuito» y barra de desplazamiento. En `menu.json`, el recorrido de `train` baja una fila más para llegar al mismo entrenamiento largo.
  - `drive_help.png`, `drive_above_help.png` y `editor/help.png`: teclas nuevas, y ningún texto cortado.
  - `live_3d.png`, `live_3d_brain.png` y `live_above_brain.png`: ayuda con la H, la gráfica separada del panel, el rayo que más mira la IA, y el cerebro sin el minimapa asomando por debajo.
  - `drive_countdown.png`: el aviso del récord ya no se pone encima de la cuenta atrás.
  - `brain.png`: las flechas de LAT y RUE no tocan la etiqueta.
- `chart.png` (24 de diciembre de 2026, al alargar los entrenamientos): las etiquetas de pasos ya no pisan el borde del panel, ni se cortan ni se tocan («1M» en vez de «1,0M»).
- Sensación de velocidad y distancia de dibujado (24 de diciembre de 2026). Las 113 escenas del mundo se miraron una a una antes de regrabarlas:
  - `mundo.json`, `bridge_world.json` y `mundo-*.png`: asfalto a franjas claras y oscuras con el grano a lo largo, línea central, hierba segada a través junto a la pista, postes, arbustos, bosque lejano y pórticos. La niebla empieza a 220 m (antes 110) y se ve hasta 1500 m (antes 420). `crates/kart-render/tests/world.rs` escribe los dos JSON con `KARTLAB_RECORD=1`.
  - `drive_bridge.png`, `drive_countdown.png`, `drive_free.png`, `drive_ghost.png`, `drive_help.png`, `drive_results_3d.png`, `live_3d.png` y `live_3d_brain.png`: el mismo mundo y, en la cámara de persecución, la vista que se abre con la velocidad.
  - `menu_options.png`: fila «Velocidad».
  - `cameras.json`, `bridge.json` y `bridge.png` no cambian: con el kart parado, la cámara y el puente son los de siempre.
- El duelo (24 de diciembre de 2026): `menu_main.png`, `menu_run.png`, `menu_live.png`, `menu_options.png`, `menu_train_empty.png` y `menu_job.png`, por la entrada nueva «Duelo: la IA aprende», que es la primera. En `menu.json`, los recorridos que parten de la primera entrada bajan una o dos filas más para llegar a las mismas páginas; las capturas de esas páginas no cambian.
- Los colores del derrape (24 de diciembre de 2026):
  - `topdown_harbor.png`, `topdown_eval7.png`, `topdown_eight.png` y `topdown_bridge.png`: solo cambian las chispas y la llama, que tienen los colores y los tamaños de los tres niveles.
  - `menu_options.png`: fila «Vibración de cámara» y filas un píxel más juntas.
  - `mundo-derrape.png` es nueva: cada nivel, el empujón y un derrape perdido, de día y de noche.
- La pausa y los botones (24 de diciembre de 2026):
  - `drive_help.png` y `drive_above_help.png`: las teclas nuevas. La ayuda para el juego, así que ahora se abre al final, después de los mismos 100 fotogramas.
  - `drive_results.png`, `drive_results_3d.png` y `results.png`: botones en vez de la línea «Intro repetir, Esc salir».
- El menú corto (24 de diciembre de 2026). En `menu.json`, todos los recorridos parten de la lista nueva; `menu_known.png` es nueva y su recorrido está en el test:
  - `menu_main.png` y `menu_run.png`: una columna de cinco o seis filas de 13 píxeles y sus submenús.
  - `menu_options.png`: secciones, la página de teclas y la frase que explica cada línea.
  - `menu_track.png`, `menu_live.png` y `menu_loading.png`: franja de dos líneas con el récord y la IA, y el pie de las tarjetas un píxel más arriba para no tocar el marco. `menu_editor.png`, solo la franja y el pie.
  - `menu_train.png`, `menu_train_empty.png` y `menu_job.png`: las tres filas para el jugador, la página «Avanzado» y la barra de progreso.
  - `menu_known.png`: récord con medalla, récord sin ella, circuito sin récord y la vuelta de la IA.
  - `sheet::assert_strip` graba también una captura nueva o con otro número de fotogramas, solo con `KARTLAB_RECORD=1`.
- Leer la carrera (24 de diciembre de 2026):
  - `mundo.json` y `mundo-*.png`: los paneles con flechas y su sombra en la hierba. Es lo único que cambia: entre 84 y 236 píxeles en las capturas de la cámara de persecución. Las del puente no cambian, porque allí todas las curvas se toman a fondo.
  - `hud_panels.png` y `hud_notices.png`: el minimapa mayor, con la flecha, y la contrarreloj en un panel. En `hud_panels.png` se ha añadido la siguiente medalla.
  - `drive_*.png` y `live_3d*.png`: lo mismo, dentro del juego. En las vistas cenitales, los datos del modo ya se han retirado. Con los resultados en pantalla ya no está el panel de los tiempos.
  - Nuevas: `drive_wrong_way_3d.png`, `drive_wrong_way_above.png`, `vsai_race.png` y `vsai_race_night.png`.
- La primera partida (24 de diciembre de 2026):
  - `menu_options.png`: fila «Consejos».
  - Nuevas: `drive_tip_3d.png`, `drive_tip_above.png` y `vsai_tip.png`. En las demás no hay consejos: `DriveOptions` y `ViewerOptions` los traen todos por sabidos.
- El turbo de salida (24 de diciembre de 2026): `drive_launch_3d.png` y `drive_launch_above.png` son nuevas. Desde arriba, la cuenta atrás va más alta para no tapar el kart.
- La música (24 de diciembre de 2026): `menu_options.png`, fila «Música», y «Efectos» en vez de «Volumen».
- Entrenar un tramo (24 de diciembre de 2026): `losses.png`, `drive_practice_start.png`, `drive_practice_done.png` y `drive_practice_above.png` son nuevas. `losses.png` se regrabó después: el número de un tramo con el mismo hueco a los dos lados caía a un lado en Windows y al otro en Linux, y ahora el desempate es fijo.
- Los objetivos (24 de diciembre de 2026): `menu_track.png`, `menu_known.png` y `menu_loading.png`, por los cuadros de las tarjetas y los nombres en la franja. En `menu_known.png`, además, dos circuitos con objetivos hechos.
- La IA en el editor (24 de diciembre de 2026): `editor/ai_lap.png` y `editor/ai_stops.png` son nuevas. Las demás del editor no cambian: en ellas no conduce ninguna IA.
- La flecha del minimapa (30 de diciembre de 2026): `live_3d.png`. Señala el kart que sigue la cámara, la última versión; antes señalaba el fantasma más antiguo.
- Borradores y línea de meta en el editor (30 de diciembre de 2026):
  - `editor/refused_save.png`: guardar con un problema ya no se rechaza. El aviso dice que es un borrador, y el panel también. En `editor/scenarios.json`, el mensaje y el asterisco de ese recorrido son los de antes; la excepción está en `tests/editor/pictures.rs` (`CHANGED`).
  - `editor/help.png`: una fila para la meta, y F5 y F6 juntas.
  - `menu_editor.png`: un fichero dañado dice «NO VÁLIDO», no «EN BLANCO».
  - Nuevas: `editor/start_in_curve.png` y `menu_drafts.png`.
