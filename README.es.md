# KART LAB

Un juego de karts en el que la IA aprende a conducir sola, por prueba y error. Puedes entrenarla, ver cómo mejora, correr contra ella y enseñarle los circuitos que dibujes. Todo con aspecto de consola de 16 bits y sin tarjeta gráfica.

[English version](README.md)

![Menú principal](docs/img/menu.png)

## Empezar

Funciona en Windows y en Linux, sin instalar nada. Descarga el paquete de tu sistema de la [última versión](https://github.com/jupiutrera/kartlab/releases/latest), descomprímelo en una carpeta donde puedas escribir y abre `kartlab`. La primera vez, Windows avisa de que no conoce el programa, porque no va firmado: «Más información» → «Ejecutar de todas formas». En Linux hace falta una distribución de 2024 o posterior.

### Desde el código

Hace falta [Rust](https://rustup.rs/): en Windows, su instalador pide además las Build Tools de Visual Studio (C++); en Debian o Ubuntu, el paquete `libasound2-dev`.

```sh
git clone https://github.com/jupiutrera/kartlab.git
cd kartlab
cargo run --release
```

La primera vez tarda uno o dos minutos en compilar. En Windows también vale con abrir `Jugar.bat`.

Los comandos de esta página son para el código. Con el juego descargado, abre un terminal en su carpeta y escribe `./kartlab` donde pone `cargo run --release --`: por ejemplo, `./kartlab drive --track canyon`.

### La primera partida

Todo funciona desde el principio: el juego trae una IA ya entrenada, la «IA de serie». Para entrenar la tuya, en el menú, «La IA» → «Entrenar a la IA» → «Aprender todos los circuitos»; tarda unos tres minutos. Al acabar hace un examen: tres vueltas en 20 circuitos que no ha visto nunca. Si completa al menos 18 sin salirse, corre la tuya; si no, sigue corriendo la de serie. En Opciones → «IA» eliges cuál usar, apruebe o no.

La primera vez que conduces, el juego te dice qué pulsar para acelerar, derrapar y ganar el turbo. Cada consejo deja de salir cuando lo haces.

![Un consejo durante el primer derrape](docs/img/consejos.png)

El menú tiene pocas líneas. «Jugar» y «La IA» abren un submenú; «Circuitos» es el editor. Desde la segunda vez, la primera línea es «Seguir», que repite tu última partida con un Intro.

## Duelo: la IA aprende mientras corres

![El duelo: en la primera vuelta, los karts que aún no saben conducir se salen en la curva](docs/img/duelo.png)

```sh
cargo run --release -- drive --duel --track harbor
```

La IA empieza a aprender el circuito desde cero cuando tú empiezas a correr. No está grabado: es un entrenamiento de verdad, que va en segundo plano y dura unos veinte segundos.

- **Primera vuelta.** Corres entre karts con minutos de práctica. Se salen en las curvas y dejan una X en el suelo. Acabar la vuelta ya los supera.
- **Las siguientes.** En cada una te espera una generación más rápida, con su tiempo y lo que ha practicado: la primera que da una vuelta entera en Puerto lleva 2,8 horas al volante. Si la superas, viene la siguiente.
- **Tres vidas.** Cada vuelta perdida cuesta una y la misma generación repite. Un empate es tuyo.
- **La última** es la mejor IA que tengas para ese circuito. Si no has entrenado ninguna, la de serie.

En un mismo circuito las generaciones son siempre las mismas, así que tu marca, cuántas has superado, se puede comparar. Se guarda en `pilots/`. No vale para circuitos con cruces ni para los de evaluación.

## Diez minutos de visita

1. **Enséñale un circuito.** «La IA» → «Entrenar a la IA» → «Aprender un circuito». Verás en el mapa hasta dónde llega cada intento, hasta que da la vuelta entera; en naranja, donde derrapa. Tarda algo más de un minuto.
2. **Corre contra su fantasma.** «Jugar» → «Contrarreloj» en ese mismo circuito: su mejor vuelta marca el oro.
3. **Estropéale los sentidos.** «La IA» → «Ver a la IA», abre el panel cerebro con B y pulsa 4: deja de ver por la izquierda.
4. **Suelta el enjambre.** «La IA» → «Progresión» y J: 200 karts de cuatro versiones salen a la vez.

## Principios

- **La IA no ve la pantalla.** Recibe 22 números: 11 distancias a los bordes de la pista, su velocidad, su rumbo, cómo va el derrape y poco más. El dibujo es una capa aparte que solo lee el estado de la simulación, y no se ejecuta al entrenar.
- **Todo en CPU.** Nada de CUDA, OpenGL ni shaders. Está pensado para un portátil modesto.
- **Todo original.** Gráficos, letra, circuitos y sonido salen del código. La única pieza de fuera es la paleta de colores; está anotada en [docs/assets.md](docs/assets.md).

## Conducir

```sh
cargo run --release -- drive                                    # conducción libre en Puerto
cargo run --release -- drive --track canyon --variant night     # harbor, canyon, plateau, eval:1-20 o una semilla
cargo run --release -- drive --time-trial --track-file tracks/ejemplo.json
```

![Persecución por el Cañón](docs/img/conducir.png)

| Tecla | Acción |
| --- | --- |
| Flechas o WASD* | Girar, acelerar y frenar (con el kart parado, marcha atrás) |
| Espacio o Mayús* | Derrape: mantener con el volante girado |
| Esc o P | Pausa: seguir, reiniciar, opciones, otro circuito o salir |
| R | Volver a la línea de salida |
| K | Activar o desactivar la contrarreloj |
| F, I | Fantasma del récord y fantasma de la IA |
| Tab | Piloto automático de referencia |
| 1, 2, 3 | Circuitos fijos: Puerto, Cañón y Meseta |
| E, N | Siguiente circuito de evaluación; circuito aleatorio |
| C, V | Cámara; día, atardecer o noche |
| T, G | Vista cenital; rayos que ve la IA |
| L | Modo ligero (30 fps) |
| F3, F9, F11, F12 | Diagnóstico; todo el sonido; pantalla completa; captura en `capturas/` |
| H | Ayuda, que también para el juego |

\* WASD y Mayús se cambian en **Opciones** → «Teclas». Las flechas y Espacio valen siempre.

En contrarreloj, duelo y carrera, las teclas de probar cosas (Tab, 1, 2, 3, E y N) no hacen nada: están pegadas a las de conducir. Si la ventana pierde el foco, el juego se pausa solo. Al acabar, los botones de los resultados repiten, pasan al siguiente circuito o vuelven al menú.

![El menú de pausa en una carrera](docs/img/pausa.png)

**Qué mirar en la pista:**

- Los **paneles con flechas** están por fuera de las curvas que no se pueden tomar a fondo, y apuntan hacia donde giran.
- En el **mapa**, tú eres la flecha y los demás, los cuadrados.
- En carrera, la **clasificación** dice a cuántos segundos de ti va cada uno.
- Si vas al revés más de un segundo, sale «Dirección contraria».

Las **Opciones** van por secciones: juego, pantalla, sonido, teclas e IA. «Velocidad» decide a qué ritmo va todo: Normal, Rápida (la de fábrica, un 25 % más) o Muy rápida (un 50 % más). Son más pasos de la misma simulación por segundo, así que el cronómetro del juego corre igual de deprisa que los karts, y los récords y la IA valen en las tres. «Vibración de cámara» quita la sacudida de los golpes. «Consejos» los quita todos o los vuelve a sacar. Los efectos y la música tienen cada uno su volumen.

La **música** son dos temas propios, uno para los menús y otro para correr, que se acelera en la última vuelta. Los toca el propio juego: no hay ficheros de audio.

### Contrarreloj y medallas

![El fantasma de la IA por delante, en contrarreloj](docs/img/contrarreloj-ia.png)

Tres vueltas con cuenta atrás. Tu mejor vuelta en cada circuito se guarda en `records/` y reaparece como un fantasma azul, con la diferencia en vivo bajo el cronómetro, en verde si vas por delante y en naranja si vas por detrás. Solo cuentan las vueltas completas y conducidas a mano. Si cambia el circuito o la física del kart, el récord se ignora con un aviso.

Si la IA sabe el circuito, su fantasma corre a tu lado, vuelta contra vuelta: en la primera sale parada, como tú, y en las otras dos da las mejores que sabe. La más rápida marca el **oro**. La plata está a un 5 % y el bronce a un 12 %. Al acabar, «Comparar» (o la M) abre un mapa con los tramos donde ganas y donde pierdes.

![Entrenando el peor tramo, con tu vuelta y la IA por delante](docs/img/peor-tramo.png)

**Entrena tu peor tramo.** En ese mapa, Intro te lleva al sitio donde más tiempo pierdes, y 2 y 3 a los dos siguientes. Lo repites sin parar: sales lanzado unos 3 s antes, contra tu propia vuelta y contra la IA, y ves el tiempo de cada intento. Dos líneas amarillas marcan dónde empieza y dónde acaba. R repite el intento y Esc lo pausa; desde ahí, «Salir» vuelve al mapa. El récord no se toca.

![Elegir circuito: tu récord, los objetivos y el tiempo de la IA](docs/img/circuitos.png)

Al elegir circuito se ve lo que ya tienes en cada uno: tu récord, la medalla, los objetivos y si la IA lo sabe, con su mejor vuelta.

**Tres objetivos por circuito.** Consigue el oro, da una vuelta sin pisar la hierba y saca tres turbos amarillos o magenta en la misma vuelta. Los de la salida no cuentan. Se ven al acabar y en la tarjeta del circuito, y se guardan aparte del récord, en `records/objetivos/`.

### Derrape y turbo

![Derrape con chispas](docs/img/derrape.png)

A más de 36 km/h, con el volante girado y sin pisar la hierba, mantén **Mayús** o **Espacio**: el kart desliza y cierra más la curva. Girar hacia dentro la cierra y contravolantear la abre. Al soltar, da un turbo proporcional al tiempo derrapado, con un máximo a los 2,4 s. Las chispas dicen cuánto llevas:

| Chispas | Derrapando | Turbo |
|---|---|---|
| Puntos cian | desde 0,2 s | corto |
| Cruces amarillas | desde 1,2 s | medio |
| Estrellas magenta | desde 2,4 s | el máximo: ya no crece más |

Cada nivel se anuncia con un anillo y un tic más agudo que el anterior. La llama, la estela y los km/h conservan el color mientras dura el empujón. Salirse a la hierba lo pierde todo, con humo gris.

**Turbo de salida.** En contrarreloj, duelo y carrera, acelera justo antes del «¡YA!» y sales con un turbo. Cuanto más cerca, mejor: cian en los últimos 0,8 s, amarillo en los últimos 0,45 y magenta en los últimos 0,2. El color sale en las ruedas en cuanto pisas. Si pisas demasiado pronto no ganas ni pierdes nada, y puedes soltar y volver a probar.

![Salida con el turbo máximo](docs/img/turbo-de-salida.png)

La IA tiene el mismo botón de derrape y aprende sola a usarlo: derrapes largos en las curvas y cortos, encadenados, en las rectas.

## La IA

### Enseñarle un circuito

![La IA aprendiendo Bahía del Faro](docs/img/aprender.png)

```sh
cargo run --release -- learn tracks/ejemplo.json
```

Aprende desde cero, en algo más de un minuto. Primero practica en circuitos al azar, porque quien solo ve uno no aprende a derrapar, y después se concentra en el tuyo. Dibuja cada intento en tu circuito según se guarda: rojo al principio, blanco al final, y una X donde se salió. La mejor vuelta lleva en naranja los derrapes. Está también en el menú y en el editor (F6). Lo aprendido se guarda en `pilots/`. En la contrarreloj, tu rival es el más rápido entre este especialista y la IA de siempre; en las carreras, el especialista entra cuando la de siempre no sabe el circuito. No vale para circuitos con cruces ni para los de evaluación.

### Entrenarla para cualquier circuito

```sh
cargo run --release -- train configs/random_tracks.yaml   # un circuito aleatorio nuevo en cada intento
cargo run --release -- live                               # verla mientras entrena, en otra terminal
cargo run --release -- evaluate                           # 3 vueltas en los 20 circuitos de evaluación
```

Son 12 millones de pasos: 2 minutos y 45 segundos en un portátil con un i5-1135G7. El modelo que sale completa tres vueltas sin salirse en los 20 circuitos de evaluación, que nunca ve al entrenar, y pasa el 90 % del tiempo derrapando. Con otras tres semillas fueron 20, 20 y 19 de 20. Tarda 36,2 s por vuelta; la IA de antes, que no derrapaba, 37,9 s. Los datos están en [docs/experimentos.md](docs/experimentos.md).

Cada entrenamiento crea `runs/<fecha>_<nombre>/` con la configuración, el commit, las versiones guardadas por el camino, las métricas en CSV y el mejor modelo. Va con prioridad baja, así que se puede jugar mientras tanto.

El algoritmo es PPO, escrito en este proyecto (`crates/kart-train`):

- **Qué recibe:** 11 rayos de distancia en un abanico de 180°, velocidad, ángulo con la pista, su última acción, la posición real del volante, la velocidad lateral y el estado del derrape y del turbo.
- **Qué decide:** volante, acelerador o freno y botón de derrape, unas 15 veces por segundo.
- **Qué se le premia:** los metros avanzados por la pista (ir hacia atrás resta), menos los que haría en ese tiempo a 50 km/h: ir despacio no sale a cuenta. Se le quita un poco por los volantazos y más por salirse, que acaba el intento.

### Verla conducir

```sh
cargo run --release -- viewer                             # título y todos los modos
cargo run --release -- viewer --mode race --track canyon  # directo a una carrera de versiones
```

| Modo | Qué enseña |
| --- | --- |
| Ver a la IA | Una versión al volante, con su curva de recompensa y una barra para cambiar de versión |
| Carrera de versiones | Hasta siete versiones a la vez, de la que no sabe nada a la última |
| Progresión | De «sin entrenar» a la última versión, una detrás de otra. Con J, el enjambre |
| Carrera contra la IA | Tú contra hasta tres karts de la IA, con dificultad, vueltas y colisiones a elegir |

![Carrera contra tres karts de la IA](docs/img/carrera-vs-ia.png)

![Carrera de versiones](docs/img/carrera.png)

| Tecla | Acción |
| --- | --- |
| M | Cambiar de modo |
| ← →, Re Pág, Av Pág, Inicio, Fin, rueda | Cambiar de versión, o de kart en la carrera |
| B | Panel cerebro |
| 4, 5, 6, 7 | Con el panel abierto en «Ver a la IA»: ciego por la izquierda, ciego por la derecha, ruido y reflejos lentos |
| 0 | Quitar el sabotaje |
| J | Enjambre (en la progresión) |
| S | Cámara lenta |
| P o Espacio | Pausa |
| R, 1, 2, 3, E, N, C, V, G, L, F3, F9, F11, F12, H | Como al conducir |
| Esc | Volver |

En la carrera contra la IA se conduce, se derrapa y se pausa con las mismas teclas que en las demás.

### Panel cerebro

![Panel cerebro con la IA ciega por la izquierda](docs/img/sabotaje.png)

Enseña lo que la red recibe y decide en cada momento: los 11 rayos, el volante, el acelerador, el freno y **V(s)**, la recompensa que espera de ahí en adelante, en los últimos 10 segundos. El rayo que más mueve el volante sale en blanco, con la etiqueta «Mira». Abajo, DER es el turbo que lleva ganado en el derrape. Al sabotearla, los rayos tapados salen en gris y se ve cómo cae V(s).

### Enjambre

![200 karts de cuatro versiones](docs/img/enjambre.png)

Cuatro versiones con 50 karts cada una. Las que no saben conducir se van quedando por el camino; una X marca dónde.

## Circuitos propios

```sh
cargo run --release -- editor tracks/ejemplo.json   # editar uno (--new para empezar de cero)
cargo run --release -- track validate tracks/ejemplo.json
cargo run --release -- track export --showcase canyon --out tracks/mi-canon.json
```

![Editor de circuitos, con una X donde se sale la IA](docs/img/editor.png)

Se dibuja con el ratón y se comprueba al momento. El panel dice si el circuito es válido y, si no, qué falla y dónde; un clic en el mensaje lleva al sitio.

En cuanto sueltas una esquina, la IA prueba el circuito. El panel dice lo que tarda en una vuelta o, si no la acaba, que se sale, y una X marca dónde.

Un circuito con problemas también se guarda, como borrador, en `tracks/borradores/`. El juego sigue usando el último que guardaste sin problemas. Al volver a abrirlo sigues por el borrador, y Ctrl + Z te devuelve al circuito guardado. Cuando ya no tenga problemas, guárdalo otra vez: pasa a ser el circuito y el borrador desaparece.

| Gesto o tecla | Qué hace |
| --- | --- |
| Arrastrar una esquina | La mueve (con Ctrl, de 5 en 5 m) |
| Clic en un borde | Añade una esquina |
| Clic derecho o Supr | Quita la esquina o el cruce |
| Rueda sobre una esquina | Cambia su radio: ±2 m (con Mayús, ±10 m) |
| Rueda en otro sitio, +, -, F | Zoom y encuadrar |
| Botón central o Espacio y arrastrar | Mueve la vista |
| Flechas | Mueven la esquina elegida 1 m (con Mayús, 10 m) |
| Re Pág, Av Pág | Anchura ±1 m |
| D, Mayús + D | Cambia el decorado |
| C | Convierte en cruce el punto donde la carretera se corta |
| Clic en una X | Elige un cruce |
| B, O | En el cruce elegido: a nivel o puente, y qué carretera va por arriba |
| Arrastrar la meta | La cambia de sitio, solo si hay cruces; si no, se pone sola en el tramo más recto |
| F2 | Cambia el nombre |
| Ctrl + Z, Ctrl + Y | Deshacer y rehacer |
| Ctrl + S, Ctrl + Mayús + S | Guardar y guardar como, en `tracks/`; si tiene problemas, como borrador |
| F5 o T | Probar el circuito conduciendo |
| F6 | Que la IA lo aprenda |
| H, Esc | Ayuda; salir (dos veces si hay cambios sin guardar) |

El fichero es un JSON con las esquinas en metros, en el orden de conducción: `[x, y, radio]`.

```json
{
  "format": 1,
  "name": "Bahía del Faro",
  "width": 12,
  "decoration_seed": 7,
  "corners": [[0, 0, 40], [320, -10, 30], [400, 100, 25], [330, 190, 16]]
}
```

El validador pide entre 400 y 2.500 m de longitud, entre 8 y 20 m de anchura, curvas de al menos 14 m de radio y 8 m de hierba entre tramos que no son vecinos. La IA nunca recibe un circuito sin validar.

### Cruces y puentes

![Editor con un puente](docs/img/editor-cruces.png)

El formato 2 añade `crossings`, los puntos donde la carretera se cruza consigo misma, `start`, la salida, y `bridge` si uno de los cruces es un puente. Hay un ejemplo de cada: `tracks/ocho.json`, a nivel, y `tracks/ocho_puente.json`, con puente. Girar en un cruce para saltarse medio circuito no suma: una vuelta exige pasar por todo el trazado.

![Cruce a nivel de Lazo del Molino](docs/img/circuito-ocho.png)

![Un puente en Lazo del Molino](docs/img/puente.png)

## Vídeos

```sh
cargo run --release -- video progression --out videos/progresion.mp4   # de no saber nada a la última versión
cargo run --release -- video race --track canyon --laps 2
cargo run --release -- video demo --track eval:3
```

Siempre a 1920×1080 y 60 fps, sin sonido. Hace falta [ffmpeg](https://ffmpeg.org/) en el PATH. El mismo entrenamiento y el mismo circuito dan siempre el mismo vídeo.

## Por dentro

| Carpeta | Contenido |
| --- | --- |
| `crates/kart-core` | La simulación: física, circuitos, rayos, récords y entorno de aprendizaje. No dibuja nada |
| `crates/kart-train` | PPO, entrenamientos, modelos y evaluación |
| `crates/kart-render` | El dibujo a 320×180: suelo, cielo, karts, interfaz y letra |
| `crates/kartlab` | El programa: ventana, menú, pantallas, editor, sonido y vídeos |
| `configs/`, `tracks/` | Configuraciones de entrenamiento y circuitos |
| `docs/` | Experimentos, procedencia de los recursos y especificaciones |

La física avanza a pasos fijos de 1/60 s. El mundo se dibuja con una paleta de 64 colores y se amplía por un número entero, sin suavizar.

```sh
cargo test                                    # tests
cargo clippy --all-targets -- -D warnings     # avisos
cargo run --release -- bench                  # pasos por segundo de la simulación
cargo run --release -- render-bench           # milisegundos de cada parte de un fotograma
```

Las capturas de referencia de los tests están en `crates/*/tests/golden/`. Si un cambio del dibujo es a propósito, `KARTLAB_RECORD=1 cargo test` las vuelve a grabar; antes hay que mirarlas y anotarlo en [docs/tests-python-a-rust.md](docs/tests-python-a-rust.md). Para revisar cada commit antes de hacerlo, instala [pre-commit](https://pre-commit.com/) y ejecuta `pre-commit install`.

### La versión en Python

El proyecto empezó en Python, con PyTorch y pygame. Esa versión está en la etiqueta [`python-final`](https://github.com/jupiutrera/kartlab/tree/python-final). Los tests de ahora comparan física, observaciones, aprendizaje y dibujo con datos que se grabaron con ella.

En un portátil con un i5-1135G7:

| | Python | Rust |
| --- | --- | --- |
| Arrancar | 1,6 s | 0,06 s |
| Dibujar un fotograma a 1080p | 3 ms | 0,7 ms |
| Simular, un solo kart | 6.300 pasos/s | 508.000 pasos/s |
| Entrenar 1,5 millones de pasos | 8-19 min | 20 s |

Los récords y los ajustes de entonces siguen valiendo. Los modelos (`.zip`) hay que convertirlos una vez con `scripts/convert_models.py` de esa etiqueta.

## Licencia

Código bajo licencia [MIT](LICENSE). La procedencia de cada recurso está en [docs/assets.md](docs/assets.md).
