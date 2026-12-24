# KART LAB

Un kart que aprende a conducir solo, con aprendizaje por refuerzo (PPO), por circuitos generados proceduralmente. Un visor pseudo-3D de estilo 16 bits (suelo en perspectiva tipo «Mode 7», cámara detrás del kart y pixel art) permite ver cómo mejora, en directo y en vídeo.

[English version](README.md)

## Principios

- **Simulación y visualización separadas.** La simulación es 2D (vista cenital), rápida y sin gráficos, y es lo único que usa el entrenamiento. La IA aprende de sensores numéricos (rayos de distancia, velocidad…), nunca de píxeles. El render pseudo-3D es una capa aparte que solo lee el estado de la simulación.
- **Todo en CPU.** Nada de CUDA, OpenGL ni shaders. PyTorch se instala en su versión solo CPU. Pensado para un portátil modesto sin tarjeta gráfica.
- **Todo original.** Gráficos generados por código o con licencia CC0 y fuentes con licencia OFL. La procedencia de cada recurso está en [docs/assets.md](docs/assets.md).

## Requisitos

- Windows o Linux (la CI prueba los dos).
- [uv](https://docs.astral.sh/uv/). Si no tienes Python 3.12 o 3.13, uv lo descarga.
- No hace falta tarjeta gráfica.

## Instalación

```sh
git clone https://github.com/jupiutrera/kartlab.git
cd kartlab
uv sync
uv run pre-commit install
```

## Qué probar primero

```sh
uv run python scripts/viewer.py                                                  # título y tres modos, a pantalla completa con --fullscreen
uv run python scripts/viewer.py --mode race --track-file tracks/ocho.json        # carrera de versiones por el 8 con cruce a nivel
uv run python scripts/viewer.py --mode watch --brain --track-file tracks/ocho.json  # vista cerebro: lo que ve y decide la IA
uv run python scripts/drive.py --time-trial --track-file tracks/ocho.json        # conducir tú: Mayús para el barrido, contrarreloj con fantasma
uv run python scripts/editor.py tracks/ejemplo.json                              # editor con ratón; F5 prueba el circuito conduciendo
```

Los tres primeros enseñan un entrenamiento: necesitan un run con checkpoints en `runs/` (`uv run python scripts/train.py configs/random_tracks.yaml`, unos 20 minutos). Conducir y editar funcionan sin entrenar. Detalles en las secciones de abajo.

## Conducir a mano

```sh
uv run python scripts/drive.py                    # circuito escaparate «Puerto», vista 3D
uv run python scripts/drive.py --track canyon     # harbor, canyon, plateau, eval:1-20 o una semilla
uv run python scripts/drive.py --variant night    # day, sunset o night
uv run python scripts/drive.py --help             # todas las opciones
```

![Vista de persecución](docs/img/fase-4-persecucion.png)

| Tecla | Acción |
| --- | --- |
| Flechas o WASD | Girar, acelerar y frenar (con el kart parado, marcha atrás) |
| R | Volver a la línea de salida |
| 1, 2, 3 | Circuitos escaparate: Puerto, Cañón y Meseta |
| E | Siguiente circuito de evaluación |
| N | Circuito aleatorio nuevo |
| C | Cámara: persecución, retransmisión o cenital |
| V | Día, atardecer o noche |
| G | Mostrar los sensores (rayos) sobre el suelo |
| T | Vista cenital de depuración |
| Mayús (izquierda o derecha) | Barrido: mantener con el volante girado (ver abajo) |
| K | Activar o desactivar la contrarreloj (ver abajo) |
| F | Mostrar u ocultar el fantasma del récord |
| Tab | Piloto automático de referencia |
| P | Pausa |
| F3 | Diagnóstico: fps y milisegundos de cada parte del dibujo |
| L | Modo ligero (30 fps, suelo a media resolución vertical, menos efectos) |
| F11 | Pantalla completa |
| H | Mostrar u ocultar la ayuda |
| Esc | Salir |

### Contrarreloj

![Contrarreloj: fantasma del récord y diferencia de tiempo](docs/img/contrarreloj.png)

```sh
uv run python scripts/drive.py --time-trial                      # empieza ya en contrarreloj
uv run python scripts/drive.py --time-trial --track-file tracks/ejemplo.json
```

O pulsa **K** en cualquier momento para activarla o desactivarla. Da vueltas al circuito: la primera completa se guarda como récord y, a partir de ahí, cada vuelta más rápida lo sustituye. Los datos son solo poses (x, y, rumbo) con su tiempo, así que el barrido cuenta igual que cualquier otra forma de conducir.

- **Fantasma.** El récord se reproduce como un kart azul con halo, siguiendo el reloj de tu vuelta actual: cada vez que cruzas la meta vuelve a salir de la línea. Si llega antes que tú, espera un segundo en la meta y desaparece. **F** lo oculta o lo muestra.
- **Diferencia en vivo.** Bajo el cronómetro: `−0,42` en verde si vas por delante del récord, `+1,03` en rojo si vas por detrás. Se calcula con el tiempo que tardó el récord en llegar al mismo punto de la línea central (por progreso, no por reloj) y se suaviza para que no tiemble. Debajo, el tiempo del récord y el de tu última vuelta.
- **Qué cuenta.** Solo las vueltas completas, conducidas a mano y salidas desde la línea (con **R** o cruzando la meta). Reiniciar, cambiar de circuito, usar el piloto automático (Tab) o salir marcha atrás sin completar la vuelta nunca tocan el récord. La primera vuelta sale parada y las siguientes lanzadas, por eso la segunda suele batir a la primera.
- **Dónde se guarda.** En `records/` (ignorado por git), un JSON pequeño por circuito, con escritura atómica. `--records-dir` elige otra carpeta. Borrar el fichero borra el récord.
- **Cuándo se ignora un récord.** Si el circuito ya no es el mismo (otra forma, ancho o nombre), si cambió la física del kart (`PHYSICS_VERSION` en `src/kartlab/sim/version.py`) o si el fichero está dañado: aparece un aviso y se empieza sin récord, sin romper nada. Quien cambie la física del kart debe subir esa constante.

### Barrido (deslizamiento)

![Barrido con chispas y barra de carga](docs/img/derrape.png)

Solo en conducción manual. Con el kart a más de 10 m/s (36 km/h), el volante girado más de un tercio y sin pisar la hierba, mantén **Mayús** para entrar en un barrido: el kart pierde agarre lateral, desliza y cierra más la curva. La dirección del barrido queda fijada al entrar; girar hacia dentro la cierra y contravolantear la abre. Se sale soltando Mayús, bajando de unos 7 m/s o tocando la hierba.

Al soltar, el kart recibe un impulso **proporcional al tiempo barrido**, con un tope (1,5 s dan el máximo, unos +6 m/s durante poco más de un segundo). Es continuo: no hay niveles ni colores por nivel. La barra de abajo muestra la carga mientras barres y se vacía mientras dura el impulso. Salir por la hierba o por falta de velocidad no da impulso.

El piloto automático y el entorno de aprendizaje no usan el barrido: no cambia las observaciones, las acciones ni la física del entrenamiento. Las constantes están en `src/kartlab/sim/drift.py` (`DriftParams`).

### Cómo se dibuja

La ventana usa la mayor escala entera de 320×180 que cabe en la pantalla: ×4 (1280×720) en una de 1366×768 y ×5 (1600×900) en una de 1920×1080. A pantalla completa en 1080p, ×6 encaja exacto.


- **El mundo** se dibuja a 320×180 con la paleta Resurrect 64 y se escala por un factor entero, sin suavizado. Texto, paneles y minimapa van encima, a la resolución de la ventana.
- **El suelo** está en perspectiva, calculado por filas con numpy.
  - La textura sale del circuito: asfalto, pianos, hierba segada y meta a cuadros.
  - Tiene la iluminación y las sombras pintadas al generarla, y mipmaps.
  - Lleva niebla tramada hacia el horizonte.
- **El cielo** tiene degradado tramado, y montañas, colinas y nubes en parallax.
- **Los karts** son modelos de vóxeles dibujados por código con *sprite stacking* en 32 ángulos y al tamaño exacto en que se ven. El decorado también se dibuja por código.
- **Efectos:** sombras, polvo, humo, marcas de derrape que se quedan y halos de los fantasmas.
- **Día, atardecer y noche** son reasignaciones de la misma paleta, sin coste por fotograma.

Para medir el tiempo de cada parte en tu equipo:

```sh
uv run python scripts/benchmark_render.py
```

Para ver de un vistazo cómo salen los circuitos generados:

```sh
uv run python scripts/track_gallery.py --showcase --count 8 --out galeria.png
```

## Entorno de aprendizaje por refuerzo

`KartEnv` ([src/kartlab/env/kart_env.py](src/kartlab/env/kart_env.py)) es un entorno Gymnasium registrado como `kartlab/Kart-v0`:

- **Observación**: 11 rayos de distancia a los bordes de la pista en un abanico frontal de 180°, velocidad, ángulo respecto a la dirección de la pista (seno y coseno), acción anterior, posición real del volante y velocidad lateral (derrape).
- **Acción**: dirección y acelerador/freno, continuos en [-1, 1]. El agente decide cada 4 pasos de física (unos 15 Hz).
- **Recompensa**: avance neto a lo largo de la línea central (negativo hacia atrás), bonus por vuelta, penalización pequeña por volantazos y penalización con fin de episodio al salirse. La velocidad no se premia por sí misma.
- **Fin de episodio**: al salirse, si no progresa en 4 s y por límite de tiempo.
- **Circuitos**: uno aleatorio nuevo y una salida aleatoria en cada episodio, o un circuito fijo (`track="harbor"`). Los de evaluación nunca salen al entrenar.

Todos los parámetros están en `EnvConfig`.

```python
from kartlab.env.kart_env import KartEnv

env = KartEnv(track="harbor", terminate_off_track=False)
obs, info = env.reset(seed=0)
```

Para medir los pasos por segundo (un entorno, y `DummyVecEnv` frente a `SubprocVecEnv` con 1, 4, 6 y 8):

```sh
uv run python scripts/benchmark_env.py
```

## Entrenar

Con `configs/random_tracks.yaml` (1,5M pasos, unos 20 minutos en un portátil con un i5-1135G7 y sin tarjeta gráfica), el agente completa 3 vueltas sin salirse en los 20 circuitos de evaluación, que nunca ve durante el entrenamiento. También las completa en los tres circuitos escaparate. Los detalles están en [docs/experimentos.md](docs/experimentos.md).

```sh
uv run python scripts/train.py configs/fixed_track.yaml      # un circuito fijo sencillo
uv run python scripts/train.py configs/random_tracks.yaml    # circuitos aleatorios (generalizar)
uv run python scripts/live.py                                # visor del último run, en otra terminal
uv run python scripts/live.py --track-file tracks/ejemplo.json   # el visor en directo en un circuito propio (se valida antes)
uv run python scripts/evaluate.py --tracks 20                # 3 vueltas en los 20 circuitos reservados
uv run tensorboard --logdir runs
```

Cada entrenamiento crea `runs/<fecha>_<hora>_<nombre>/` con:
- la configuración y el commit;
- los checkpoints, que llevan los pasos en el nombre y van con sus estadísticas de VecNormalize;
- las métricas en `metrics.csv` y TensorBoard;
- las evaluaciones en `eval.csv` y el mejor modelo en `best_model.zip`.

El entrenamiento va con prioridad baja (también sus subprocesos), así que el visor puede quedarse abierto al lado:
- muestra la última versión conduciendo en un circuito reservado, o en el del entrenamiento si es fijo;
- deja las versiones anteriores como fantasmas;
- dibuja la curva de recompensa;
- usa la vista 3D con cámara de retransmisión, y la T cambia a la vista cenital.

Cerrar el visor no afecta al entrenamiento.

`configs/demo_live.yaml` es la configuración para enseñar en directo cómo aprende desde cero. Los resultados de cada entrenamiento se anotan en [docs/experimentos.md](docs/experimentos.md).

Para elegir el tipo de VecEnv, el número de entornos y los hilos de PyTorch más rápidos en tu equipo:

```sh
uv run python scripts/benchmark_train.py
```

## Visor de exhibición

Para enseñar un entrenamiento terminado (o en curso) sin tocar nada más que el teclado: una pantalla de título con el kart conduciendo detrás y tres modos. Es un proceso aparte, solo CPU, y va a 60 fps.

```sh
uv run python scripts/viewer.py                                   # el último run con checkpoints
uv run python scripts/viewer.py --run runs/2026-11-04_2159_random-tracks --fullscreen
uv run python scripts/viewer.py --mode race --track canyon        # sin título, directo a la carrera
uv run python scripts/viewer.py --mode watch --version 300000     # empieza en la versión de 300k pasos
uv run python scripts/viewer.py --track-file tracks/ejemplo.json  # un circuito propio
uv run python scripts/viewer.py --help
```

![Pantalla de título](docs/img/fase-5-titulo.png)

El título muestra el mejor modelo conduciendo, con la luz cambiando despacio de día a noche. Se elige el modo con ↑ ↓ y cualquier otra tecla (o un clic) lo empieza.

| Modo | Qué enseña |
| --- | --- |
| Ver conducir | Una versión al volante, con la curva de recompensa y una barra con todas las versiones del run. Se cambia con ← →. |
| Carrera de versiones | Hasta siete versiones (escala logarítmica de pasos y la última) a la vez desde la misma parrilla (la peor en la pole), con cuenta atrás, clasificación y minimapa. Al acabar, otra carrera empieza sola. |
| Progresión | De «sin entrenar» a la última versión, una detrás de otra en escala logarítmica de pasos, con contador, curva y cinta de versiones. Al llegar al final vuelve a empezar. |

![Modo «Ver conducir» en el Cañón con la versión de 300k pasos](docs/img/fase-5-visor.png)

| Tecla | Acción |
| --- | --- |
| M | Cambiar de modo (ver, carrera, progresión) |
| Esc | Volver al título; en el título, salir |
| ← → | Versión anterior o siguiente (en la carrera, a quién sigue la cámara; en la progresión, salta de versión) |
| Re Pág, Av Pág | Diez versiones atrás o adelante |
| Inicio, Fin | La primera o la última versión |
| Rueda del ratón, clic en la barra | Lo mismo con el ratón |
| 1, 2, 3 | Circuitos escaparate: Puerto, Cañón y Meseta |
| E | Siguiente circuito de evaluación |
| N | Circuito aleatorio |
| R | Reiniciar (la vuelta o la carrera) |
| C | Cámara: persecución, retransmisión o cenital |
| V | Día, atardecer o noche |
| G | Mostrar los sensores (rayos) en el mundo |
| B | Panel cerebro: lo que ve y decide la IA |
| L | Modo ligero (30 fps) |
| P o Espacio | Pausa |
| S | Cámara lenta: 0,5× y 0,25× |
| F3 | Diagnóstico: fps y milisegundos de cada parte, incluida la simulación con la IA |
| F11 | Pantalla completa |
| H o F1 | Ayuda con todas las teclas |

Las teclas son las mismas que en `drive.py` donde significan lo mismo; aquí no se conduce, así que las flechas y la S quedan libres. Cada modo elige su cámara hasta que se pulsa C: persecución en el título y con versiones ya entrenadas, retransmisión en la carrera, la progresión y las versiones torpes (marean menos).

- **Sin tirones.** Los checkpoints se cargan en un hilo aparte y se guardan en caché (el primero tarda unos segundos porque hay que importar PyTorch, con el título ya en pantalla). Mientras tanto, la ventana sigue dibujando y avisa con «Cargando…». Cambiar de circuito tarda un segundo y medio la primera vez y es instantáneo al volver a uno ya visto.
- **Checkpoints que faltan.** Se muestran los que haya: los huecos no estorban, un fichero que no se puede leer se salta con un aviso, y si no hay `best_model.zip` el título usa la última versión. Si el entrenamiento sigue en marcha, la curva se actualiza y, en «Ver conducir», las versiones nuevas entran solas en la barra.
- **Sin ventana.** `SDL_VIDEODRIVER=dummy uv run python scripts/viewer.py --mode race --frames 600 --screenshot carrera.png` avanza un paso de física por fotograma y guarda el último.

## Vista cerebro

La tecla **B** abre un panel con lo que la IA percibe y decide, en el visor de exhibición (en «Ver conducir», en la carrera —sobre el kart que sigue la cámara— y en la progresión) y en el visor en directo (`live.py`, también en la vista cenital). Se cierra con la misma tecla. También se abre al arrancar con `--brain`, y **G** (o `--rays`) dibuja en el mundo los mismos rayos, coloreados igual.

![Vista cerebro en el Cañón: el kart roza el borde derecho, los rayos de ese lado se ponen rojos, el volante gira a fondo a la izquierda y V se hunde un instante](docs/img/cerebro.png)

- **Sensores.** Los 11 rayos tal como los recibe la red (la observación, no un lanzamiento nuevo), en un radar con el kart abajo y su izquierda a la izquierda. Cada rayo se colorea por la distancia: rojo cerca, naranja, amarillo, verde, turquesa y azul claro lejos (alcance de 60 m). El radio sigue la raíz cuadrada de la distancia, para que los rayos laterales, siempre cortos en una pista de 12 m, no queden aplastados; los anillos marcan 10, 30 y 60 m.
- **Volante, acelerador y freno.** La acción que sostiene el kart entre decisiones (la IA decide unas 15 veces por segundo). El volante es una barra centrada: hacia la izquierda gira a la izquierda. El acelerador y el freno salen del signo de una sola orden de aceleración. Los visores usan la política determinista, así que se ve la media de la distribución, no una acción muestreada.
- **Valor estimado (V).** Lo que la red cree que va a ganar de aquí en adelante, en los últimos 10 s. Cae cuando el kart se pega a un borde, como en la captura, y se recupera en cuanto vuelve a tener pista libre delante. Sale de `policy.predict_values` de Stable-Baselines3, solo mientras el panel está abierto, y se reescala con las estadísticas de VecNormalize guardadas: son **unidades de recompensa descontada** (a 0,1 por metro de progreso), no las normalizadas con las que se entrena la red. Si un checkpoint no trae esas estadísticas, el panel lo avisa («unidades normalizadas»).
- **Lo que recibe.** Velocidad (0 a 1 sobre la máxima), error de rumbo (el ángulo entre el kart y la pista), derrape (velocidad lateral) y posición real de las ruedas, que sigue a la orden de volante con retraso. Las flechas indican el lado, y la barra se llena hacia donde apunta el valor.

El panel se pinta con una capa base preparada de antemano y unas pocas operaciones de dibujo por fotograma: medido en un portátil, cuesta entre 0,5 y 0,6 ms por fotograma a 1080p (F3 lo muestra como «cerebro») y, apagado, nada. Calcular V(s) cuesta entre 70 y 120 µs por decisión, unas 15 veces por segundo.

## Vídeos

Los vídeos se renderizan fuera de tiempo real y van directos a ffmpeg (sin fotogramas sueltos en disco), siempre a 1920×1080 y 60 fps exactos (H.264, `yuv420p`, crf 18). El mundo de 320×180 se escala ×6 y el HUD se dibuja a 1080p. No hace falta ventana ni GPU. Cada paso de física (1/60 s) es un fotograma, con acciones deterministas, así que el mismo run y el mismo circuito dan siempre el mismo vídeo.

```sh
RUN=runs/2026-11-04_2159_random-tracks
uv run python scripts/make_video.py progression --run $RUN --track harbor --out videos/progresion.mp4
uv run python scripts/make_video.py race --run $RUN --track harbor --laps 2 --out videos/carrera.mp4
uv run python scripts/make_video.py demo --run $RUN --track eval:3 --laps 3 --out videos/demo.mp4
```

- `progression`: el mismo circuito recorrido por checkpoints en escala logarítmica de pasos (sin entrenar, 10k, 30k, 100k, 300k, 1M y el final). Cada versión rueda una vuelta o `--seconds` segundos (30 por defecto; el doble para la última). Lleva tarjeta de versión con transición suave, contador de pasos, curva de recompensa con un marcador y la cinta de versiones. Las malas siguen rodando por la hierba y se reinician al atascarse 3 s; tras el segundo reinicio se pasa a la siguiente versión.
- `race`: todas las versiones a la vez desde una parrilla de dos columnas, con la mejor al final, sin colisiones. Cámara de retransmisión siguiendo a la mejor, clasificación, minimapa y una etiqueta y un color por versión. Termina cuando la mejor completa `--laps` vueltas.
- `demo`: `best_model.zip` en un circuito que no vio durante el entrenamiento (`eval:3` por defecto), con cámara de persecución y un resumen de vueltas al final.

![Vídeo de progresión](docs/img/fase-5-progresion.png)

![Carrera de versiones](docs/img/fase-5-carrera.png)

![Demo en un circuito inédito](docs/img/fase-5-demo.png)

Otras opciones: `--camera broadcast|chase|top`, `--variant day|sunset|night`, `--steps 0,10000,100000` (versiones a mostrar) y `--normal-priority` (por defecto el proceso y ffmpeg van con prioridad baja). En un i5-1135G7 se renderizan unos 20-25 fotogramas por segundo de vídeo: la progresión de referencia (200 s de vídeo) tarda unos 10 minutos y pesa unos 170 MB. `videos/` está en `.gitignore`.

## Circuitos propios

Un circuito es un fichero JSON con las esquinas del trazado: `[x, y, radio]` en metros, en el orden de conducción (vale en sentido horario o antihorario). El radio es un máximo: si las esquinas vecinas no dejan sitio, el arco se reduce, como hace el generador. La línea de meta se coloca sola en la recta más larga.

```json
{
  "format": 1,
  "name": "Bahía del Faro",
  "width": 12,
  "decoration_seed": 7,
  "corners": [[0, 0, 40], [320, -10, 30], [400, 100, 25], [330, 190, 16]]
}
```

El circuito se construye por el mismo camino que el generador y no llega a la IA si no pasa el validador. Rechaza, con un mensaje que dice qué esquina o qué tramo falla:
- cruces del trazado consigo mismo, salvo los cruces a nivel declarados (ver «El circuito en 8»);
- esquinas con radio menor de 14 m (lo que el kart puede tomar) o curvas más cerradas que eso una vez suavizadas;
- anchura fuera de 8-20 m;
- menos de 8 m de hierba entre tramos que no son vecinos;
- longitud fuera de 400-2500 m, entre 3 y 40 esquinas, esquinas a menos de 5 m una de otra.

Los campos desconocidos son un error. El campo `crossings` solo existe en el formato 2 (ver abajo); un fichero de formato 1 que lo traiga se rechaza.

```sh
uv run python scripts/track_file.py validate tracks/ejemplo.json
uv run python scripts/track_file.py export --seed 7 --out mio.json     # punto de partida desde un circuito generado
uv run python scripts/track_file.py export --showcase harbor --out mio.json
uv run python scripts/drive.py --track-file tracks/ejemplo.json        # conducirlo a mano
uv run python scripts/evaluate.py --track-file tracks/ejemplo.json     # 3 vueltas con el último modelo
```

`evaluate.py` se niega a evaluar un fichero que no pasa la validación (código de salida distinto de cero) y no pisa el resultado oficial del run.
`tracks/ejemplo.json` es un diseño original; el detalle del formato está en `src/kartlab/sim/trackfile.py`.

### Editor de circuitos con ratón

![El editor con «Bahía del Faro»: la carretera suavizada, las esquinas arrastrables y el veredicto del validador](docs/img/editor.png)

```sh
uv run python scripts/editor.py tracks/ejemplo.json     # editar un circuito existente
uv run python scripts/editor.py --new                   # empezar uno nuevo (sin argumentos, también)
uv run python scripts/editor.py tracks/mio.json --new   # nuevo, y se guardará en tracks/mio.json
```

Lo que se ve es lo que se carga: el asfalto y la línea central salen de las mismas funciones que `load_track_file` y la IA (`sim/trackfile.py`). El panel de la derecha dice si el circuito es válido (verde) o no (rojo), con los mensajes del validador tal cual; las esquinas y los tramos que fallan se marcan en rojo en el mapa (pulsa un mensaje para centrarlo). También muestra la longitud, el radio mínimo, la hierba mínima entre tramos, el número de esquinas, la anchura y la semilla del decorado.

| Gesto o tecla | Qué hace |
| --- | --- |
| Arrastrar una esquina | La mueve (con `Ctrl` se ajusta a 5 m; las posiciones se guardan con 0,1 m) |
| Clic en un borde del polígono | Inserta una esquina ahí y la arrastra; un clic sin mover la deja en el borde |
| Clic derecho o `Supr` | Borra la esquina (siempre quedan al menos 3) o el cruce |
| `C`, o un clic en el aviso | Convierte en cruce el punto donde la carretera se corta |
| Clic en la X de un cruce | Lo elige |
| `B` | El cruce elegido: a nivel o puente (como mucho un puente) |
| `O` | Cambia cuál de las dos carreteras va por arriba en el puente |
| Rueda sobre una esquina | Cambia su radio: ±2 m (con `Mayús`, ±10 m) |
| Rueda en otro sitio, `+` y `-` | Acerca y aleja (sobre el cursor con la rueda) |
| Botón central, `Espacio` + arrastrar, o arrastrar en vacío | Mueve la vista; `F` encuadra el circuito |
| Flechas | Mueven 1 m la esquina elegida (con `Mayús`, 10 m) |
| `Re Pág` y `Av Pág` | Anchura del asfalto ±1 m (límites del validador: 8-20 m) |
| `D` y `Mayús`+`D`, o los botones `+`/`-` | Semilla del decorado ±1 |
| `F2` | Cambia el nombre del circuito |
| `Ctrl`+`Z`, `Ctrl`+`Y` | Deshacer y rehacer (200 pasos; un arrastre es un paso) |
| `Ctrl`+`S` | Guarda en el fichero abierto, o en `tracks/<nombre>.json` si es nuevo |
| `Ctrl`+`Mayús`+`S` | Guardar como: pide un nombre (`tracks/<nombre>.json`) o una ruta dentro del proyecto (relativa a su raíz; `../x` se rechaza) |
| `F5` o `T` | Prueba el circuito conduciendo (abre `drive.py` en otro proceso) |
| `H`, `Esc` | Ayuda; salir (si hay cambios sin guardar, hay que pulsarlo dos veces) |

Flujo de trabajo: editar, guardar y probar.

```sh
uv run python scripts/editor.py tracks/mio.json --new       # 1. dibujar y guardar con Ctrl+S (F5 lo prueba al instante)
uv run python scripts/drive.py --track-file tracks/mio.json         # 2. conducirlo a mano
uv run python scripts/evaluate.py --track-file tracks/mio.json      # 3. 3 vueltas con el último modelo
```

Reglas del editor:
- **Guardar** (`Ctrl`+`S`) escribe sobre el fichero abierto: para conservar el original, guarda una copia con `Ctrl`+`Mayús`+`S`. Solo escribe un circuito válido (la validación completa se ejecuta justo antes) y lo hace de forma atómica, en UTF-8 y con LF. Un circuito inválido se rechaza con un mensaje y el fichero no se toca. «Guardar como» solo escribe dentro del proyecto (salvo sobre el propio fichero abierto). Un circuito nuevo no sobrescribe un fichero que ya exista: se avisa y se elige otro nombre con `Ctrl`+`Mayús`+`S`.
- **Probar** (`F5`) necesita un circuito válido. Si está guardado y sin cambios, se conduce el propio fichero; si no, una copia temporal, así que probar no escribe nada en `tracks/`. Solo hay una prueba a la vez.
- **Abrir un fichero inválido** (pero bien formado) está permitido, para poder arreglarlo; un fichero que no se puede leer se rechaza con el motivo.
- **Cruces y puentes (formato 2).** Dibuja una carretera que se corte y pulsa `C`: el cruce se declara en el punto real y, si el diseño no tenía `start`, se escribe también. Al arrastrar una esquina, los puntos declarados se mueven con el corte; si el corte desaparece, el cruce se queda en rojo con su motivo hasta que arregles la carretera o lo borres. Sin ningún cruce, el fichero vuelve a ser de formato 1. La salida no se puede mover a mano: si un cambio la deja en una curva, borra los cruces y hazlos otra vez.

![El editor con un puente elegido: pretiles, tablero y el resumen en el panel](docs/img/editor-cruces.png)
- **Coste.** La carretera se reconstruye a cada movimiento con una validación rápida (parámetros, polígono, redondeo, longitud y curva más cerrada; 2-30 ms) y, si tarda más de 12 ms, como mucho cada tres veces su coste mientras arrastras. La validación completa (comparar cada tramo con los demás, 70-250 ms en circuitos normales y más en uno de 40 esquinas) corre en un hilo aparte, 0,12 s después del último cambio y nunca a mitad de un arrastre; si editas mientras tanto, su respuesta se descarta y se pide la del diseño nuevo. Hasta que llega, el panel dice «Comprobando…» salvo que ya haya un error seguro; con la completa en marcha el fotograma más lento medido es de unos 20-35 ms (frente a 100-185 ms si corriera en el hilo principal). Guardar y probar (`F5`) esperan siempre a una validación completa y reciente.

Sin ventana (capturas y pruebas): `SDL_VIDEODRIVER=dummy uv run python scripts/editor.py tracks/ejemplo.json --frames 3 --size 1280x800 --screenshot docs/img/editor.png`.

### El circuito en 8 (cruce a nivel)

![Cruce a nivel de «Lazo del Molino» en la vista de persecución](docs/img/circuito-ocho.png)

`tracks/ocho.json` («Lazo del Molino», 1.277 m, 13 m de ancho) es un 8 con **cruce a nivel**: las dos carreteras se cortan a 90° sobre el mismo plano, sin puente ni túnel. Es un circuito de exhibición: no se usa para entrenar ni para la evaluación oficial.

```sh
uv run python scripts/drive.py --track-file tracks/ocho.json                     # a mano, vista 3D
uv run python scripts/drive.py --track-file tracks/ocho.json --view topdown      # cenital
uv run python scripts/drive.py --track-file tracks/ocho.json --camera broadcast  # cámara de retransmisión
uv run python scripts/evaluate.py --track-file tracks/ocho.json --laps 3         # modelo de referencia
```

Un circuito con cruces usa el **formato 2**: el de siempre más `"crossings": [[x, y], ...]` con los puntos aproximados donde la línea central se cruza consigo misma (el formato 2 exige al menos un cruce; sin cruces el fichero sigue siendo de formato 1). El validador solo acepta un autocruce donde esté declarado (a menos de 12 m) y si es una X limpia: ángulo de al menos 60°, los dos tramos rectos en 34 m alrededor, lejos de la meta y sin otras partes del circuito demasiado cerca. El formato 2 admite además `"start": [x, y]` (la salida, a menos de 3 m de la línea central y en recta): sin él la meta se coloca en la recta más larga lejos del cruce, pero un empate entre rectas casi iguales puede resolverse distinto en otra plataforma, así que un fichero compartido debe declararla.

Cómo se trata el cruce:
- **Rama.** Cada punto del kart pertenece a una de las dos carreteras (la que sigue desde el paso anterior), de modo que el progreso, la cámara y los sensores no saltan de una a otra al cruzar. Si el kart gira dentro del cruce y sale por la otra carretera, pasa a esa rama y ese salto nunca suma progreso (ver «Vueltas»). Atravesar el cruce de frente no cambia de rama.
- **Hierba.** En el cruce, la otra carretera también es asfalto. Con cruces, `Racer.on_grass` pregunta a todo el circuito; sin cruces es el cálculo de siempre.
- **Vueltas y progreso.** Girar en el cruce para repetir un solo lazo ni cuenta vueltas ni suma progreso: el salto de un punto del circuito a otro (por ejemplo, del final del lazo al principio) se carga al progreso neto como el camino de vuelta por la línea central, nunca como crédito, así que un lazo completo suma cero, en el entorno también (recompensa por progreso incluida). Saltarse un lazo hacia delante tampoco da crédito por lo saltado. Es el precio de girar en el cruce: el progreso baja de golpe y el entorno acaba terminando el episodio por falta de avance. Como segunda guarda, una vuelta solo cuenta si además se ha avanzado por todas las décimas del circuito. Una vuelta normal no cambia.
- **Salida y reinicios.** La línea de meta queda fuera de la zona del cruce. Si un reinicio cae justo en el cruce, la rama es la de `start_s`; sin hint (por ejemplo, `locate(x, y)` suelto) gana la muestra más cercana, y en un empate exacto la de menor índice.
- **Sensores.** Los rayos ven solo los bordes de la propia rama, así que dentro del cruce detectan «paredes» que en realidad son la otra carretera. Es un límite conocido; ver `docs/experimentos.md`.

## Versión en Rust (en curso)

El programa se está pasando de Python a Rust por fases. Ya está entero: la simulación en `crates/kart-core`, el entrenamiento en `crates/kart-train`, el dibujo en `crates/kart-render` y el programa en `crates/kartlab`. La versión de Python sigue aquí mientras se comprueba, y todo lo que explica este README funciona igual.

Hace falta [Rust](https://rustup.rs/). En Windows, su instalador pide además las Build Tools de Visual Studio (C++).

```sh
cargo run --release                                                              # el juego: menú con todo
cargo run --release -- drive --time-trial                                        # contrarreloj (y viewer, live, editor)
cargo run --release -- video race --run runs/<run> --out videos/x.mp4            # vídeo de 1080p60 (necesita ffmpeg)
cargo run --release -- track validate tracks/ejemplo.json                        # comprobar un circuito
cargo run --release -- track export --showcase canyon --out tracks/mi-canon.json # guardar uno como fichero editable
cargo run --release -- bench                                                     # pasos por segundo de la simulación
cargo run --release -- train configs/random_tracks.yaml                          # entrenar
cargo run --release -- evaluate                                                  # 3 vueltas en los 20 circuitos reservados
cargo test                                                                       # tests
```

El entrenamiento usa las mismas configuraciones de `configs/` y deja el mismo tipo de carpeta en `runs/`. El algoritmo es el mismo, PPO, escrito en el propio proyecto y solo para CPU. Con `random_tracks.yaml`, 1,5 millones de pasos tardan unos 20 segundos. En el mismo portátil, la versión de Python tarda entre 8 y 19 minutos.

Los modelos entrenados con Rust se ven conducir en el visor de siempre (`uv run python scripts/viewer.py --run runs/<run>`). Los entrenados con Python se convierten para usarlos en Rust, sin tocar los originales:

```sh
uv run python scripts/convert_models.py            # todos los runs, o solo las carpetas que se indiquen
```

Los tests repiten circuitos, trayectorias, choques, observaciones y recompensas grabados con la versión de Python y comprueban que salen iguales. También comparan una tanda de aprendizaje completa con Stable-Baselines3, número a número. La única diferencia buscada es la línea de salida de los circuitos que no la traen marcada (los generados y los de fichero sin `start`). El trazado es el mismo, pero donde hay varios sitios igual de rectos, en Python decide el redondeo y en Rust se elige el centro de la recta más larga.

### Funciones nuevas

Solo están en la versión en Rust:

- **La IA aprende tu circuito.** En «Entrenar a la IA», «Aprender un circuito»; o F6 en el editor; o `cargo run --release -- learn tracks/ejemplo.json`. Entrena desde cero y dibuja en el mapa hasta dónde llega cada intento. No vale para los circuitos con cruces ni para los de evaluación.
- **Fantasma de la IA y medallas.** En la contrarreloj, si la IA sabe el circuito, corre a tu lado y su mejor vuelta marca el oro. La plata está a un 5 % y el bronce a un 12 %. Al acabar, la M enseña en un mapa dónde ganas y dónde pierdes.
- **Sabotear a la IA.** Con el panel cerebro abierto, se le tapan los rayos de un lado, se le mete ruido o se le retrasan los reflejos. El rayo que más mueve el volante sale en blanco.
- **Enjambre.** En la progresión, 200 karts de cuatro versiones salen a la vez.
- **Sonido.** Motor, derrape, turbo, golpes y avisos, generados por el programa. Sin música.

| Tecla | Dónde | Acción |
|---|---|---|
| F6 | Editor | Que la IA aprenda el circuito |
| I | Contrarreloj | Mostrar u ocultar el fantasma de la IA |
| M | Resultados de la contrarreloj | Mapa de dónde pierdes contra la IA |
| 4, 5 | Ver conducir, con el panel cerebro | Tapar los rayos de la izquierda o de la derecha |
| 6 | Ver conducir, con el panel cerebro | Ruido en los rayos |
| 7 | Ver conducir, con el panel cerebro | Reflejos lentos |
| 0 | Ver conducir, con el panel cerebro | Quitar el sabotaje |
| J | Progresión | Enjambre |
| H | Entrenamiento en directo | Ayuda con todas las teclas |
| F9 | En todas partes | Quitar o poner el sonido |
| F12 | En todas partes | Guardar una captura en `capturas/` |

## Comandos

| Qué | Comando |
| --- | --- |
| Tests | `uv run pytest` |
| Solo el smoke test | `uv run pytest -m smoke` |
| Lint | `uv run ruff check` |
| Formato | `uv run ruff format` |
| Todos los hooks de pre-commit | `uv run pre-commit run --all-files` |

## Estructura

```
src/kartlab/
  common/   utilidades compartidas (config, semillas, ficheros)
  sim/      simulación 2D: circuitos y física (solo numpy); además, drift.py (barrido),
            timetrial.py (contrarreloj), version.py (PHYSICS_VERSION), trackfile.py y
            trackissues.py (circuitos en JSON y su validador) y trackcli.py (track_file.py)
  env/      entorno Gymnasium
  train/    entrenamiento PPO, checkpoints y métricas
  render/   render pseudo-3D (numpy + pygame-ce)
  show/     visor de exhibición (viewer.py, title.py, scenes.py), vista cerebro (brain.py),
            visor en directo (live.py), editor de circuitos (editor.py), vídeos (video.py);
            compartido: overlays.py (paneles), versions.py (checkpoints de un run en caché),
            drivers.py (la IA al volante) y cli.py (comprobación de argumentos)
crates/     versión en Rust: kart-core (la simulación), kart-train (el entrenamiento),
            kart-render (el dibujo) y kartlab (el programa)
scripts/    puntos de entrada: drive, viewer, live, editor, make_video, evaluate, track_file,
            track_gallery, train y los benchmarks
tracks/     circuitos en fichero JSON (ejemplo.json y ocho.json)
records/    récords de la contrarreloj, uno por circuito (ignorado por git)
configs/    configuraciones de entrenamiento (YAML)
assets/     fuentes y paleta
docs/       procedencia de recursos y registro de experimentos
tests/
```

`sim`, `env` y `train` nunca importan `render`, `show` ni pygame; un test lo comprueba.

## Estado

| Fase | Contenido | Estado |
| --- | --- | --- |
| 0 | Esqueleto del repo | Hecha |
| 1 | Simulación 2D y control manual | Hecha |
| 2 | Entorno Gymnasium | Hecha |
| 3 | Entrenamiento | Hecha |
| 4 | Render pseudo-3D y dirección de arte | Hecha |
| 5 | Herramientas de exhibición (visor, vídeos, vista cerebro) | Hecha |
| 6 | Editor de circuitos con ratón (opcional) | Hecha |

## Licencia

Código bajo licencia [MIT](LICENSE). Los recursos de terceros conservan su propia licencia; ver [docs/assets.md](docs/assets.md).
