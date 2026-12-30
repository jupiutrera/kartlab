# CLAUDE.md

KART LAB: un juego de karts en el que la IA aprende a conducir con RL (PPO) sobre una simulación 2D, con un visor pseudo-3D de 16 bits aparte. Todo en Rust.

La especificación original está en `docs/especificacion.md`. Es solo local (está en `.gitignore`); si no existe, pídesela al usuario. Si algo es ambiguo o ves una opción mejor, proponlo antes de implementarlo.

## Comandos

```sh
cargo run --release                          # el juego, con su menú (--open <entrada>, --track)
cargo run --release -- drive --track canyon  # conducir (--time-trial, --track-file, --view topdown, --autopilot)
cargo run --release -- drive --duel                         # duelo: la IA aprende mientras corres
cargo run --release -- learn tracks/ejemplo.json            # la IA aprende un circuito (pilots/)
cargo run --release -- train configs/random_tracks.yaml     # entrenar (runs/<fecha>_<nombre>/)
cargo run --release -- live                                 # ver el último entrenamiento en directo
cargo run --release -- viewer --mode race                   # visor: watch, race, progression o vsai
cargo run --release -- evaluate --run runs/<run>            # 3 vueltas en los circuitos de evaluación
cargo run --release -- editor tracks/ejemplo.json           # editor de circuitos (--new)
cargo run --release -- track validate tracks/ejemplo.json   # también: track export
cargo run --release -- video progression --out videos/x.mp4 # vídeos 1080p60 (necesita ffmpeg)
cargo run --release -- bench                                # pasos/s de la simulación
cargo run --release -- render-bench                         # ms de cada parte del render (--drift, --light)
cargo test                                   # todos los tests
cargo clippy --all-targets -- -D warnings
cargo fmt
uvx pre-commit run --all-files               # los hooks de cada commit
```

Sin ventana (CI, capturas): `--frames N --screenshot f.png` en cualquier orden con ventana. `--mute` para no hacer ruido.

## Estructura

- `crates/kart-core`: la simulación. Circuitos, física, rayos, entorno, contrarreloj (`timetrial.rs`, con `PHYSICS_VERSION`), circuitos en fichero (`trackfile.rs`, `trackcheck.rs`). No dibuja nada.
- `crates/kart-train`: PPO, runs, modelos (`policy.rs`) y evaluación.
- `crates/kart-render`: el dibujo a 320×180 en software. Lee el estado de la simulación y nunca lo cambia.
- `crates/kartlab`: el programa.
  - `app/`: ventana y pila de pantallas (`Activity`). `Stage` las ejecuta sin ventana, para tests y capturas.
  - `screens/`: menú, conducir, aprender, directo, visor, enjambre y mapa de pérdidas. `editor/`: el editor.
  - `play/`: lo que pasa en el juego sin dibujar: conductores, reglas, récords, rival, duelo, especialistas y entrenamientos lanzados.
  - `panels/`: paneles compartidos. `sound/`: sintetizador y altavoz. `video/`: vídeos. `commands/`: la línea de comandos.
- `configs/`: YAML de entrenamiento. `tracks/`: circuitos en JSON. `assets/palettes/`: la paleta. `assets/ia/de-serie/`: la IA que viene con el juego.
- `docs/assets.md`: procedencia y licencia de cada recurso. `docs/experimentos.md`: registro de entrenamientos. `docs/funciones-nuevas.md`: especificación de lo añadido en Rust. `docs/tests-python-a-rust.md`: de dónde sale cada test y capturas regrabadas.
- Ignorado por git: `runs/`, `pilots/` (especialistas), `records/`, `settings.json`, `logs/`, `videos/` y `capturas/`.

## Arquitectura (no negociable)

- La IA aprende de sensores numéricos (rayos, velocidad, ángulo…), nunca de píxeles.
- `kart-core` y `kart-train` nunca dependen de `kart-render`, de `kartlab` ni de nada que dibuje o abra ventanas. Lo comprueba `crates/kartlab/tests/project.rs`.
- El render nunca se ejecuta durante el entrenamiento.
- Paso de física fijo de 1/60 s; el agente decide cada 4 pasos y su acción se mantiene entre medias.
- Convenciones de la simulación: metros, `y` hacia arriba, rumbos en radianes en sentido antihorario, desplazamiento lateral positivo a la izquierda, `steer > 0` gira a la izquierda. La muestra 0 de cada circuito es la línea de meta.
- El progreso es la distancia neta a lo largo de la línea central (`progress.rs`): ir hacia atrás resta y una vuelta solo cuenta una vez.
- Las semillas de evaluación (`tracksets.rs`) están fuera del rango de entrenamiento; nunca entrenes con ellas, tampoco un especialista.
- Circuitos en fichero: `load_track_file` y `resolve_track` validan siempre; la IA nunca recibe un circuito sin validar. `tests/rules/pins.rs` fija los circuitos de evaluación, 10 semillas de entrenamiento y los escaparates: no cambies los valores para que un cambio pase.
- Cruces y puentes (`crossings` y `start`, formato 2): `Track.crossings` está vacío en todo circuito procedural. Con cruces, una vuelta exige pasar por todo el trazado, y nada que se mueva se localiza sin decir dónde estaba. No se entrena ni se evalúa con ellos.
- El derrape (`drift.rs`) es el mismo para el jugador y para la IA. El entorno solo lo usa con `drift: true`: la acción gana un botón y la observación cuatro números. Sin esa opción, todo es idéntico a la versión en Python, y los modelos sin botón siguen valiendo.
- En las carreras, la dificultad de una IA que derrapa es `Racer.pace` (su kart va a cámara lenta), no un limitador: limitada se sale. Nada más usa `pace`.
- `turbo_value` adelanta al agente lo que vale un turbo, pero al final no suma nada: no lo cambies por un premio que se quede.
- Si cambias cómo se mueve el kart o el conteo de vueltas, sube `PHYSICS_VERSION` en `timetrial.rs`: invalida los récords guardados. `physics_fingerprint` (`tests/rules/time_trial.rs`) falla si lo olvidas.
- Cualquier cambio de la recompensa (`env.rs`) necesita su test en `tests/rules/environment.rs`: ir y volver sobre la meta y dar vueltas en círculo nunca deben sumar.

## Datos de referencia

- `crates/*/tests/golden/` guarda lo que hacía la versión en Python (etiqueta `python-final`): trayectorias, observaciones, recompensas, números de PPO y capturas. `tests/parity` y los tests de imágenes comparan con ello.
- Las capturas se comparan píxel a píxel, igual en Windows y en Linux. Las que fallan quedan en `target/pictures/`.
- Nunca regrabes ni aflojes una tolerancia para que un test pase. Si el cambio del dibujo es a propósito: `KARTLAB_RECORD=1 cargo test`, mira cada captura cambiada y anótala en `docs/tests-python-a-rust.md`.
- El margen entre dos píxeles no puede depender del último decimal de un seno: usa `draw::steady` antes de redondear una posición.

## Nada de GPU (no negociable)

- Sin CUDA, OpenGL, Vulkan, shaders ni librerías que los necesiten. La ventana es `winit` y `softbuffer`: un buffer de píxeles que copia la CPU. Lo comprueba `tests/project.rs` sobre `Cargo.lock`.
- Una dependencia nueva tiene que ahorrar mucho código.
- Render: precalcular todo lo posible y no reservar memoria en cada fotograma. Mide con F3 o con `render-bench` antes de optimizar.
- Entrenamiento: red MLP pequeña y prioridad baja. Cada entorno recoge su parte de la tanda por separado, así que el resultado depende de la semilla y no del número de hilos.

## Render pseudo-3D (`kart-render`)

- El mundo se dibuja a 320×180 en índices de la paleta Resurrect 64 (`palette.rs`). Nada sale de los 64 colores, salvo los halos aditivos de los fantasmas.
- Atardecer y noche son reasignaciones de índices; la niebla son tablas índice a índice por nivel que ya incluyen la variante.
- El suelo (`floor.rs`) usa tablas precalculadas por cámara. Textura y decorado se pintan una vez al cargar el circuito. Las marcas de derrape se estampan en la textura.
- La vista se abre con la velocidad (`CameraPose::wide`) sin mover el horizonte: así valen el cielo y las tablas del suelo.
- Los sprites se generan por código al tamaño en que se ven y se guardan. No reescalar pixel art.
- Toda la interfaz va en la misma cuadrícula de 320×180, con la paleta y la letra de píxel de `font.rs`. Nada de fuentes vectoriales. El lienzo se amplía por un número entero.
- Cada panel reserva su sitio en el `Hud`, para que los avisos no lo tapen.

## Pantallas (`kartlab`)

- Una pantalla es una `Activity`; un modo del visor es una `Scene` (`screens/viewer/`); un modo de conducir, un `Mode` (`screens/drive/mode.rs`), que lleva dentro todo lo que solo es suyo.
- Lo que el jugador elige en Opciones entra en una pantalla con `DriveOptions::of_player` o `ViewerOptions::of_player`, nunca campo a campo.
- Lo que tarda se hace después de pintar «Cargando…». Un fallo al abrir algo es un mensaje, nunca un cierre.
- La física avanza a pasos de 1/60 s; sin ventana, un fotograma es un paso. La opción «Velocidad» solo cambia cuántos pasos hay por segundo de reloj, y lo que se mueve se dibuja adelantado lo que falta para el siguiente (`Stepper::left_over`).
- Si añades una tecla, anótala en la ayuda de la pantalla y en las tablas de los dos README y, si es una letra de una pantalla donde se conduce, en `SHORTCUTS` (`play/keys.rs`): el jugador no puede elegirla para conducir.
- El menú es una lista corta con dos submenús (`Group` en `menu/entries.rs`). Lo nuevo va en un submenú; las claves de `--open` no cambian.
- Un intento de «Entrenar un tramo» (`play/practice.rs`) no es una vuelta: no pasa por `TimeTrial` y nunca puede dar un récord.
- El sabotaje a la IA filtra lo que recibe la red en el visor; el entorno no se toca.
- El duelo (`play/duel.rs`) entrena de verdad, siempre con la misma receta y la semilla 0: si cambias `duel_recipe` o `duel_checkpoints`, cambian las generaciones y las marcas guardadas (`duelo.json`) dejan de ser comparables. Su carpeta se borra al salir.
- Textos en español llano, sin nombres internos. Los términos son derrape, turbo y colisiones.
- Sonido: efectos, motor y música propia, todo sintetizado y sin ficheros de audio. La música va por debajo del motor y de los avisos. Cada pantalla dice en cada fotograma lo que suena (`Sound::ride` y `Sound::music`). Los tests nunca suenan.

## Vídeos (`video/`)

- Siempre 1920×1080 a 60 fps exactos, enviados a ffmpeg por una tubería. Un paso de física por fotograma y acciones deterministas: el mismo run da el mismo vídeo.
- Van a `videos/`. El fichero solo toma su nombre cuando está entero.

## Modelos y entrenamientos

- Un JSON por política (`policy.rs`). Los `.zip` de la versión en Python se convierten con `scripts/convert_models.py` de la etiqueta `python-final`.
- Preguntar al usuario antes de lanzar cualquier entrenamiento de más de 30 minutos, y antes de cambiar hiperparámetros, la física o la recompensa.
- Configuración en YAML y semillas fijas. Commit antes de un entrenamiento largo, para que el run quede ligado a un commit.
- Sin elegir ninguna, corre la mejor de `runs/` que haya aprobado el examen (`exam.rs`: tres vueltas en los 20 circuitos de evaluación, y al menos 18 sin salirse) y, si no hay, la IA de serie (`Paths::built_in_ai`). El examen lo hace `train` al acabar y lo repite `evaluate`; con otros circuitos o vueltas, `evaluate` no guarda nada. Si cambias lo que ve o lo que hace la IA, hay que cambiarla también.
- Anotar cada entrenamiento relevante en `docs/experimentos.md`: commit, qué se probó, resultados y conclusiones.
- Derrapar o no depende de la semilla: compara recetas con al menos cuatro y mira el porcentaje de derrape de `evaluate`, no solo el éxito. En un solo circuito no lo descubre: necesita `practice` en otros.
- Si el agente no aprende, diagnosticar (recompensa, observaciones, escalas) antes de tocar hiperparámetros.

## Código

- Código, nombres, comentarios y documentación del código en inglés; mensajes para el jugador, en español. `README.md` en inglés, con su traducción en `README.es.md`: un cambio en uno va también al otro. El resto de la documentación y los commits, en español.
- Lo que lee otro proceso (modelos, métricas, ajustes) se escribe con `write_atomic`: fichero temporal y cambio de nombre.
- Los ficheros de texto llevan LF, salvo `*.bat`. Los mensajes de commit con tildes se pasan por Bash con heredoc: PowerShell 5.1 los estropea.
- Propiedad intelectual: todo original. Nada de personajes, sprites, circuitos, nombres, logotipos, música ni sonidos de Nintendo ni de otros juegos comerciales. Cada recurso nuevo se anota en `docs/assets.md`.

## Git

- `main` siempre funciona. Una rama por bloque de trabajo: `feat/<tema>`, `fix/<tema>`.
- Commits pequeños y frecuentes, cada vez que un paso funciona y pasan los tests. Conventional Commits en español (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`, `ci:`).
- Push al acabar cada bloque. Nunca force push a `main` ni reescribir historial publicado.
- PR con `gh`: qué se ha hecho, cómo probarlo y captura si hay algo visual. No fusionar sin la revisión del usuario.
- Versiones: se sube `version` en `Cargo.toml` y, ya en `main`, la etiqueta `v<version>`. `.github/workflows/release.yml` hace los paquetes de Windows y de Linux, los prueba y deja la versión en borrador; publicarla es cosa del usuario. Una carpeta nueva que lea el juego se añade en `.github/paquete/empaquetar.sh`.
- Nunca subir modelos (salvo la IA de serie, `assets/ia/de-serie/`, de menos de 2 MB), vídeos, `runs/`, ficheros de más de 10 MB ni secretos (`.env`).
