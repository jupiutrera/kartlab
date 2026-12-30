# Funciones nuevas: qué se hace y cómo se comprueba

Resultado del debate de la noche del 23 de diciembre de 2026 entre un agente que propuso trece ideas, otro que las criticó midiendo y otro que decidió. Es la especificación de la sección D de `docs/plan-rust.md`.

## Lista y orden

Se construyen **después** del port completo (fases 3 y 4 de `docs/plan-rust.md`) y en este orden. Cada una va en su commit y no aparece en el juego hasta que pasa sus criterios. Si la noche se acaba, se corta por abajo.

| Orden | Función | Líneas (con tests) | Acumulado |
|---|---|---|---|
| F1 | La IA aprende tu circuito | 700-900 | 900 |
| F2 | Rival: fantasma de la IA y medallas | 350-450 | 1.350 |
| F3 | Sabotea a la IA y "qué mira" | 250-300 | 1.650 |
| F4 | Sonido (solo efectos) | 700-900 | 2.550 |
| F5 | Enjambre | 250-350 | 2.900 |
| F6 | Mapa "dónde pierdes" | 150-250 | 3.150 |
| F7 | Captura con F12 | 30 | 3.180 |

F8 y F9 se añadieron el 24 de diciembre, a petición del usuario. F9 salió de otro debate, entre dos agentes que eligieron por separado la misma idea.

De F10 en adelante salen de un repaso de todo el juego como diseño, también del 24 de diciembre: qué confunde, qué no se ve y qué falta, comparado con guías de diseño y de accesibilidad.

## Hechos comprobados (donde las dos partes no coincidían)

- **Tiempo de aprendizaje:** tiene razón el crítico. El entrenador en Rust hace 1,5M pasos en unos 20 s; "30-60 s de aprendizaje visible" no existe. Por eso F1 no frena el entrenador: dibuja los intentos en cola, a su ritmo.
- **Hay que crear la opción de arrancar desde una política (`--init`)?** No hace falta: `kartlab train` no la tiene y F1 entrena desde cero. `env.track` admite una ruta `*.json` (`resolve_track`).
- **`runs/`:** el peligro es real. `current_run` (hub.py) y `latest_run_with_checkpoints` cogen el run más reciente. Nada de lo nuevo escribe en `runs/`.
- **Muestras del clon:** 3 vueltas son 2.500-3.000, no 600.
- **Menú:** ya tiene 10 entradas. No se añade ninguna. (Rehecho después: ver F12.)
- **Modelos:** los 6 runs del usuario ya tienen sus `.json` junto a los `.zip`; el juego en Rust puede usarlos.
- **Que ninguna de las dos vio:** CLAUDE.md prohíbe entrenar con las semillas de evaluación. F1 excluye `eval:1-20` además de los circuitos con cruce (cualquier cruce, también con puente).
- Las cifras "la referencia hace un 13 % de `nuevo-circuito.json`" y "desde cero da 3 vueltas a los 200k" son medidas del crítico (scratchpad/crit). No las he repetido; los criterios de F1 las vuelven a medir.

## Reglas comunes

- No se toca física, recompensa, observaciones ni `PHYSICS_VERSION`. `kart-core` y `kart-train` no dibujan ni suenan.
- El juego **nunca** escribe en `runs/`. Carpetas nuevas: `pilots/` y `capturas/`, ambas en `.gitignore`.
- `records/` conserva su formato; ninguna función nueva escribe en él (solo la contrarreloj, como hoy).
- `settings.json`: escritura atómica, claves nuevas con valor por defecto, un fichero sin ellas carga igual.
- Todos los tests usan carpetas temporales. Antes y después de la verificación, el hash de `runs/`, `records/`, `settings.json` y `tracks/nuevo-circuito.json` de la carpeta del usuario es el mismo. Nunca se prueba escribiendo sobre esos ficheros: se copian.
- Todo en el lienzo de 320×180, con la paleta y la letra de píxel. Los textos de abajo son los definitivos. Si uno no cabe, se parte en dos líneas; no se cambia la letra.
- Toda tecla nueva va a la ayuda (H) y a la tabla de los dos README.

---

## F1. La IA aprende tu circuito

**Qué es:** eliges un circuito, la IA lo aprende desde cero en alrededor de un minuto y ves en un mapa cómo cada intento llega un poco más lejos.

### Dónde está
1. Pantalla "Entrenar a la IA": primera fila nueva, `Aprender un circuito`, con la descripción `La IA aprende el que elijas`. Las configuraciones siguen debajo igual.
2. Editor de circuitos: **F6**. Exige circuito válido, como F5; usa el diseño actual sin guardar nada en `tracks/`. Añadir `F6 Que la IA lo aprenda` a la ayuda del editor. Al salir de la pantalla se vuelve al editor sin perder cambios.

### Pantallas
**Elegir circuito:** el selector de siempre. Los de evaluación y los que tienen cruce salen deshabilitados, con `La IA no se entrena en los de evaluación` o `La IA no aprende circuitos con cruces`.

**Si ya lo aprendió** (hay especialista), cuadro con título `Ya sabe este circuito` y botones `Ver cómo aprendió` / `Aprender otra vez` / `Cancelar`.

**Aprendiendo:**
- Título `APRENDIENDO` y debajo el nombre del circuito.
- Mapa cenital del circuito entero, lo más grande posible.
- Columna de datos:
  - `Pasos 128k de 1,0M`
  - `Intento 8 de 14`
  - `Llega al 63 %`, o `Vuelta 1:11,20` cuando completa una
  - `Antes: se sale al 13 %` (el modelo de referencia; si completa, `Antes: vuelta 1:10,40`; sin modelo, la línea no sale). Al final compara la mejor de tres vueltas de cada uno
- Cada checkpoint es un **intento**: se simula (determinista, desde la meta, hasta salirse, atascarse o dar 1 vuelta) y su trazada se dibuja animada en 1,2 s. Los intentos se encolan: la animación dura lo mismo aunque el entrenador ya haya acabado. Una X donde se sale.
- Colores por orden: rojo, naranja, amarillo, verde y blanco (5 tramos); las trazadas viejas en un tono apagado.
- Pie: `Intro saltar   Esc salir`.
- Esc con el entrenamiento en marcha: cuadro `¿Dejar de aprender?` con `Seguir` / `Parar`.

**Final:**
- Su mejor vuelta se dibuja en blanco, y en naranja donde derrapa.
- `¡APRENDIDO!` si el mejor modelo da 3 vueltas limpias. Si no, `Aún no completa la vuelta`.
- Con éxito: `Intro verlo conducir`, `C correr contra él`, `R repetir`, `Esc volver`.
- Sin éxito: `Intro probar otra vez` (semilla + 1), `R repetir`, `Esc volver`.
- `Verlo conducir` abre el visor "Ver conducir" con el run del especialista (M pasa a Carrera de versiones y Progresión sin código extra). `Correr contra él` abre las opciones de carrera con ese circuito.

### Ficheros
- `pilots/<clave>/`, con `<clave>` = el mismo nombre-hash que usa el récord de ese circuito (sin `.json`). Un circuito editado da otra clave.
- Dentro: `circuito.json` (copia; los escaparates y aleatorios se exportan), `aprende.yaml` y las carpetas de run que crea el entrenador (`runs_dir = pilots/<clave>`).
- **Especialista** = el run más reciente de esa carpeta cuyo `best_model.json` da 3 vueltas sin salirse (se comprueba simulando).

### Técnica
- Proceso aparte: el propio ejecutable con `train pilots/<clave>/aprende.yaml --runs-dir pilots/<clave> --stop-file <ruta>`, hilos por defecto y prioridad baja.
- `aprende.yaml` (escrito con serde, no a mano por las rutas de Windows) sale de `recipe()`, en `play/pilots.rs`. Con derrape desde el 24 de diciembre de 2026: hasta los 2M pasos practica en circuitos al azar (`practice`), porque quien solo ve uno no aprende a derrapar, y después se concentra en el suyo (`curriculum`). Las semillas con las que empieza están comprobadas (ver `experimentos.md`). Los que se dibujan son siempre en el elegido.
- No usa `logs/current-training.json`. **El proceso hijo muere** al parar, al salir de la pantalla y al cerrar el juego (no se adopta: dura segundos).
- Si ya hay un entrenamiento del menú en marcha: `Ya hay un entrenamiento en marcha` y no arranca.
- Si el proceso falla: cuadro `No se pudo aprender` con las últimas líneas del registro.

### Límites y fuera de alcance
Sin afinar desde el modelo de referencia, sin deslizador de pasos, sin frenar el entrenador, sin nombres ni garaje de pilotos, sin borrar especialistas desde el juego.

### Aceptación
- En una copia temporal de `tracks/nuevo-circuito.json`, semilla 0: el intento de 0 pasos no completa la vuelta y el especialista da 3 vueltas limpias. Tiempo total en esta máquina anotado, objetivo ≤ 60 s.
- Mismo `best_model.json` byte a byte con 2 y con 4 hilos.
- Un circuito con cruce y `eval:1` se rechazan con su mensaje (test).
- Tras usarlo no hay nada nuevo en `runs/` y el run por defecto del menú es el mismo (test).
- Salir a mitad no deja ningún proceso hijo vivo (test).
- Capturas sin ventana con un run pregrabado: a mitad de la animación y final, con trazadas de al menos 3 colores.

---

## F2. Rival: fantasma de la IA y medallas

**Qué es:** en la contrarreloj corres también contra el fantasma de la IA, y su vuelta marca las medallas.

### Tiempo de la IA
- Candidatos: el especialista del circuito (F1) y el `best_model` del run que usa la carrera contra la IA.
- Cada uno se simula 3 vueltas, determinista, desde la meta. Solo vale si las completa sin salirse. Gana el más rápido.
- Desde el 24 de diciembre de 2026 el jugador corre contra tres vueltas de la IA, una por cada una suya: la primera, saliendo parada a su lado, y las dos mejores de las siguientes, la mejor al final. Para elegirlas da hasta 6. Antes su fantasma era siempre una vuelta lanzada, y en la primera ganaba desde la salida. Las medallas salen de la mejor.
- **Oro** ≤ tiempo IA. **Plata** ≤ 1,05×. **Bronce** ≤ 1,12×.
- No se guarda nada: la medalla se calcula del récord actual y del tiempo de la IA.

### En pantalla (contrarreloj)
- Segundo fantasma, de un color distinto del jugador y del fantasma del récord, con la etiqueta `IA`. Sale de la meta a la vez que el del récord. Tecla **I**: avisos `Fantasma de la IA: Sí` / `Fantasma de la IA: No`. Activado al entrar.
- Bajo el récord, una sola línea con el siguiente objetivo: `Bronce 1:17,28`, `Plata 1:12,45`, `Oro 1:09,00` o, ya con oro, `Oro conseguido`.
- Al pasar de medalla con una vuelta: aviso grande `¡BRONCE!`, `¡PLATA!` o `¡ORO!`.
- Tabla de resultados, dos filas más: `IA 1:09,00` y `Medalla: Oro` (o `Sin medalla`).
- Sin IA capaz: `La IA aún no sabe este circuito` y, en la tabla, `Enséñale en Entrenar a la IA`. Sin fantasma ni medallas. El piloto automático **no** se usa de sustituto.
- La diferencia en vivo sigue siendo contra tu récord. La conducción libre no cambia.

### Rival en "Carrera contra la IA"
Si el run de siempre no completa 3 vueltas en el circuito y hay especialista, se usa el especialista, con el aviso `Rival: especialista de este circuito`. Si no hay ninguno: `La IA no sabe este circuito: enséñale en Entrenar` y la carrera sigue como hoy. No se cambia `last_run`.

### Fuera de alcance
Sectores, circuito del día, pantalla de medallas, medallas guardadas, medallas en el selector.

### Aceptación
- Mismo tiempo y mismas medallas en dos ejecuciones (test).
- El fantasma de la IA nunca escribe en `records/` (hash de una carpeta temporal).
- Umbrales probados en los bordes exactos; con un tiempo de IA de 69,0 s, 67,13 s da Oro y 74,0 s Bronce.
- Caso sin IA capaz cubierto por test y captura.
- Captura con los dos fantasmas visibles.
- Test: en un circuito donde la referencia falla y hay especialista, la carrera usa el especialista.

---

## F3. Sabotea a la IA y "qué mira"

**Qué es:** con la vista cerebro abierta en "Ver conducir", estropeas sus sensores y ves cómo duda. Demuestra que solo ve números.

### Teclas (solo en "Ver conducir" y con el panel B abierto)
| Tecla | Efecto | Aviso fijo en pantalla |
|---|---|---|
| 4 | Los rayos de la izquierda marcan libre (1,0) | `CIEGO IZQUIERDA` |
| 5 | Lo mismo a la derecha | `CIEGO DERECHA` |
| 6 | Ruido gaussiano (σ 0,15, con semilla) en los rayos | `RUIDO` |
| 7 | Recibe la observación de 3 decisiones antes | `REFLEJOS LENTOS` |
| 0 | Quitar todo | ninguno |

- Cada tecla conmuta y se combinan. Cerrar el panel, salir del modo o cambiar de circuito lo quita todo.
- Ojo: el ángulo positivo es la izquierda, así que los índices 0-4 son la **derecha** y 6-10 la izquierda. Test con esto.
- Una línea en el pie del panel: `4 5 6 7 sabotear`. El `0 quitar` va solo en el cartel de arriba: el panel mide 100 píxeles de ancho y le quedan 3 hasta el borde de abajo, así que no caben ni la línea entera ni una segunda.
- El abanico muestra lo que la red **recibe**; los rayos tapados se pintan en gris.
- Con el kart fuera o atascado se aplica el reinicio de siempre del visor.

### Qué mira
En el mismo abanico, el rayo que más mueve el volante se pinta en blanco, con la etiqueta `MIRA` junto al abanico. Cálculo: restar 0,1 a cada rayo por separado y medir |Δvolante|. 11 inferencias por decisión, solo con el panel abierto.

### Técnica y límites
Filtro entre la observación y la red, en el conductor del visor. No toca el entorno. No hay panel de 11 interruptores, ni página de neuronas, ni sabotaje en carrera o en `live`.

### Aceptación
- Sin sabotajes, trayectoria idéntica bit a bit a la de hoy (test).
- Cada sabotaje, en Meseta y `eval:1-3` con semilla fija, baja el avance medio de 30 s. Se anota la tabla. **El que no lo baje se quita.**
- Red construida a mano que solo depende del rayo k: se resalta k.

Medido el 24 de diciembre de 2026 con el modelo de la configuración `random-tracks` (`cargo run --release --example sabotage_table -- runs/<run>`): metros avanzados en 30 s y veces que hubo que devolverlo a la meta. Los cuatro bajan el avance medio, así que se quedan todos.

| | Meseta | eval:1 | eval:2 | eval:3 | Reinicios |
|---|---|---|---|---|---|
| Nada | 730 | 721 | 712 | 711 | 0 |
| `CIEGO IZQUIERDA` | 3 | 2 | 2 | 2 | 31 |
| `CIEGO DERECHA` | 2 | 3 | 3 | 3 | 31 |
| `RUIDO` | 731 | 711 | 628 | 711 | 0 |
| `REFLEJOS LENTOS` | 444 | 348 | 360 | 286 | 8 |

Es la IA que derrapa. Ciega de un lado no se atreve a arrancar, y si ya iba en marcha frena.

- Captura con `CIEGO IZQUIERDA`.

---

## F4. Sonido (solo efectos)

Se hace la versión reducida de `SONIDO.md`. Ese fichero **no se toca**. Todo sintetizado por código, sin ficheros de audio.

### Qué suena
Motor del jugador (o del kart que sigue la cámara), derrape (se agudiza con la carga), turbo, hierba, colisión, pared del puente o túnel, cuenta atrás y `¡YA!`, vuelta, última vuelta, récord o medalla, meta, y clics de menú (mover, aceptar, volver).

**Fuera:** música, eco de túnel, motores de la IA paneados, audio en los vídeos.

### Controles
- Opciones: `Sonido: Sí / No` y `Volumen` de 0 a 10. Por defecto Sí y 5. Claves `sound` y `sound_volume` en `settings.json`.
- **F9** silencia o vuelve: avisos `Sonido: No` / `Sonido: Sí`. Funciona en todas las pantallas.
- Opción `--mute`.
- El motor va bastante más bajo que los efectos y se calla en pausa, en los menús y al perder el foco.

### Técnica
- Módulo en la capa de juego. `kart-core` y `kart-train` no dependen de él.
- Síntesis como función pura (estado y eventos a muestras) separada de la salida `cpal`. Cola de eventos sin bloqueos; nada de reservar memoria en el callback.
- Sin dispositivo, o si falla: el juego sigue mudo y sin error. Sin ventana no se abre dispositivo.
- La CI de Linux necesita `libasound2-dev`.

### Aceptación
- Un test vuelca a WAV cada efecto y 20 s de conducción grabada (en una carpeta temporal o `target/`).
- Pico ≤ 0,9 también con todos a la vez; salto máximo entre muestras acotado, también entre bloques.
- Frecuencia fundamental del motor monótona con la velocidad.
- Silenciado, el búfer es todo ceros. Generar 1 s de audio cuesta < 20 ms.
- El arranque del menú no empeora más de 100 ms.
- El resumen de la mañana dice claramente: **nadie lo ha escuchado**, y que F9 lo calla.

---

## F5. Enjambre

**Qué es:** en Progresión, 200 karts salen a la vez y se ve quién sabe conducir.

- Tecla **J** en Progresión. Pie: `J enjambre`.
- 4 versiones (la primera, dos intermedias en escala logarítmica y la última), 50 karts cada una, un color por versión, con leyenda `0 pasos`, `30k`, etc.
- Solo vista cenital. Salida escalonada (un kart de cada versión cada 6 pasos). Cada uno conduce con el ruido de exploración guardado en su política y semilla fija. Sin colisiones.
- Las dos últimas versiones van por la misma trazada a la vez, así que se pintan un píxel a cada lado; si no, una tapa a la otra.
- Al salirse queda una X de su color y no vuelve. Contador `QUEDAN 37` (los que siguen rodando).
- Termina a los 90 s o cuando no quede ninguno: `Intro repetir   J volver`.
- Fuera de alcance: vista 3D, elegir versiones, enjambre desde el menú.

### Aceptación
- 200 karts y 600 fotogramas sin ventana: media ≤ 8 ms por fotograma.
- Dos ejecuciones dan el mismo fotograma final.
- A los 5 s los karts ocupan al menos 40 posiciones distintas del lienzo (si no, es una mancha: subir el escalonado).
- Captura.

---

## F6. Mapa "dónde pierdes"

**Qué es:** al acabar la contrarreloj, un mapa con tu mejor vuelta pintada según ganes o pierdas contra la IA. Solo tras F2.

- En la tabla de resultados, **M**: `M comparar` (solo si hay IA y al menos una vuelta). El texto previsto, `M ver dónde pierdes`, ensanchaba la tabla hasta tapar los paneles.
- Mapa cenital del circuito. Cada tramo de 25 m en verde si tardas menos que la IA, rojo si tardas más de 0,05 s más, gris si es parecido.
- Los tramos seguidos en los que se pierde cuentan como uno, porque una curva suele ocupar varios, pero nunca más de 250 m (F17). Marcas con número en los tres peores y el texto `Peor tramo: pierdes 0,82 s`. Arriba, `Total: -1,87 s contra la IA`.
- `Esc volver`. La vuelta se guarda solo en memoria.
- Fuera: gráficas, cursor, marcas de frenada, numerar curvas.

### Aceptación
Test con dos vueltas sintéticas: el tramo rojo y el peor son los esperados, y la suma de tramos es la diferencia total (±0,02 s). Captura.

---

## F7. Captura con F12

**F12** guarda lo que se ve en `capturas/AAAA-MM-DD_HHMMSS.png` (sin pisar ficheros) y avisa `Captura guardada`. Test sin ventana con carpeta temporal.

---

## F8. Que se note la velocidad

**Qué es:** el kart va a unos 90 km/h y no se notaba. No se toca la física: se cambia lo que se ve y a qué ritmo corre el reloj del juego.

- **Cámara de persecución:** con la velocidad se abre el ángulo (hasta un 32 %; con turbo, el doble), se acerca y baja. El horizonte no se mueve de su fila, así que ni el cielo ni la tabla del suelo se recalculan: cada fila lleva un factor.
- **Suelo:** franjas de 12 m claras y oscuras en el asfalto y en los primeros 10 m de hierba, grano a lo largo de la pista y línea central.
- **Lo que pasa cerca:** un poste cada 12 m a cada lado, arbustos y un pórtico cada 210 m más o menos, nunca en una curva cerrada ni junto a un cruce o un puente. El de meta es a cuadros.
- **Aire:** motas fijas en el mundo que se ven como rachas a partir de 47 km/h, más con turbo. Nunca en el centro de la imagen. En modo ligero no hay.
- **Distancia:** niebla de 220 a 1300 m y dibujado hasta 1500 m, también en el decorado, que ahora se difumina igual que el suelo.
- **Opción «Velocidad»:** 1, 1,25 (de fábrica) o 1,5 veces más pasos por segundo. Los karts se dibujan adelantados el tiempo que falta para el siguiente paso; sin eso, 75 pasos en 60 fotogramas dan tirones. Sin ventana, un fotograma sigue siendo un paso.

### Aceptación
- Con el horizonte quieto, un punto del suelo cae en el mismo píxel que el sprite que está encima, con cualquier apertura.
- Una vuelta entera dibujada pegado a los postes y bajo los pórticos no falla.
- Media por fotograma en persecución por debajo de 0,5 ms (0,35 ms medidos; antes, 0,26).
- Récords, modelos y `PHYSICS_VERSION` no cambian.

---

## F9. Duelo: la IA aprende mientras corres

**Qué es:** lo que ningún otro juego de karts tiene. El rival no sabe conducir cuando se apaga el semáforo; aprende el circuito mientras el jugador corre, y en cada vuelta sale la siguiente generación.

- **Entrenamiento de verdad.** Un proceso aparte con prioridad baja: 1M de pasos, unos 20 s. Solo ve ese circuito y no derrapa: así da vueltas enteras a los pocos segundos. La receta (`duel_recipe`) no es la de los especialistas y no la toca.
- **Generación 1.** Hasta cuatro karts con 0, 16k, 32k y 64k pasos. Salen antes que el jugador, cada uno a tiempo de acabar justo delante de él, y dejan una X. Cualquier vuelta los supera.
- **Las demás.** De los guardados cada 50k pasos solo corren los que dan tres vueltas limpias y mejoran en 0,3 s o más a la generación anterior. Corre su mejor vuelta lanzada contra la del jugador.
- **La última** es la mejor IA que ya hubiera para el circuito (`rival::find`).
- **Reglas.** Tres vidas; un empate en centésimas es del jugador; una vuelta perdida cuesta una vida y repite la misma generación. Si la siguiente aún no ha aprendido, la vuelta no cuenta.
- **La práctica en horas** es el tiempo simulado: un paso son 1/15 s, así que 1M de pasos son 19 h.
- **Marca:** generaciones superadas, en `pilots/<circuito>/duelo.json`. No se guarda si se ha usado el piloto automático.
- **No deja rastro:** la carpeta del entrenamiento se borra al acabar de aprender o al salir. No escribe en `runs/` ni en `records/`.

### Aceptación
- Con la misma semilla, las mismas generaciones.
- Salir a mitad del entrenamiento lo para y borra su carpeta.
- Ningún fotograma espera: el entrenador va en su proceso y las pruebas de cada generación, en un hilo.
- No admite circuitos de evaluación ni con cruces, ni arranca si ya hay un entrenamiento del menú en marcha.

### Sin comprobar
Nadie lo ha jugado todavía con las manos. La dificultad está medida con tiempos, no con sensaciones: ver `docs/experimentos.md`.

## F10. El derrape se ve y se oye

**Qué es:** la carga del derrape en tres niveles, cada uno con su color, su forma y su sonido. La física no cambia: el turbo sigue creciendo poco a poco entre 0,2 y 2,4 s.

- **Niveles** (`sparks.rs`): cian y puntos desde que hay algo que ganar, amarillo y cruces a 1,2 s, magenta y estrellas a 2,4 s, que es el turbo máximo. Antes de los 0,2 s, chispas grises.
- **Al subir de nivel:** un anillo que se abre alrededor del kart (0,2 s), un destello en las ruedas y un tic más agudo que el anterior; el último, doble. Las ruedas brillan todo el derrape y laten en magenta.
- **Al soltar:** estallido de chispas según el nivel, llama, estela en el suelo y los km/h en ese color hasta que acaba el empujón.
- **Al perderlo** (hierba o poca velocidad): humo gris y un sonido que cae. Soltar antes de los 0,2 s no es perder nada.
- **Golpes** con otro kart o con la pared de un puente: chispas blancas y ámbar en el punto de contacto y una sacudida de 2 píxeles y 0,15 s. En Opciones, «Vibración de cámara» la quita.
- **Hierba:** terrones que saltan de las ruedas.

### Aceptación
- Contraste de cada color con el asfalto: más de 6 sobre 1.
- Los tres colores se distinguen también con los tres tipos de daltonismo, simulados en el test, y cada uno tiene otra forma.
- Cada nivel suena una vez, y después el turbo o la pérdida, nunca los dos.
- El dibujo cuesta lo mismo que antes (`render-bench --drift`).

### Sin comprobar
Los momentos en que cambia el color y la fuerza de la sacudida solo se pueden juzgar jugando.

## F11. Pausa y final de carrera

**Qué es:** ninguna tecla suelta hace perder una carrera, y al parar o al acabar se elige con un menú.

- **Pausa** (`panels/choices.rs`), con Esc o P al conducir, en contrarreloj, en el duelo y en la carrera contra la IA: Seguir, Reiniciar, Opciones, Otro circuito y Salir. La misma tecla vuelve al juego. También se pausa sola si la ventana pierde el foco.
- **Teclas que no actúan con algo en juego** (contrarreloj, duelo y carrera): Tab, 1, 2, 3, E y N, que están pegadas a WASD. La R solo se queda en contrarreloj, donde repetir rápido es normal. K cambia de modo solo si se entró en conducción libre.
- **Derrape con Mayús o con Espacio:** cinco toques de Mayús seguidos abren las teclas especiales de Windows. `screens/hands.rs` lee las teclas para todas las pantallas.
- **Ayuda:** para el juego, y Esc la cierra. Solo enseña las teclas que valen ahí.
- **Opciones desde la pausa:** la página del menú sobre la imagen parada. Al volver se aplica solo lo que se haya cambiado.
- **Resultados con botones:** Repetir, Comparar (contrarreloj), Siguiente, Opciones (carrera) y Menú. Espacio no los pulsa: puede ser el final de un derrape.
- **Siguiente circuito:** otro aleatorio si era aleatorio, la siguiente evaluación si era una de ellas y, si no, el siguiente con nombre que admita ese modo.
- **Ver a la IA** no cambia: P o Espacio la paran, Esc vuelve y perder el foco no la detiene.

### Aceptación
- Esc nunca sale de una carrera sin preguntar. Con los resultados en pantalla sí sale: ya no hay nada que perder.
- Lo que el menú no puede hacer no se ofrece: sin menú debajo (línea de comandos, editor) no están «Otro circuito» ni «Siguiente».

## F12. Menú corto, circuitos con su récord y teclas

**Qué es:** el menú ponía 11 entradas al mismo nivel. Ahora son como mucho 6, y dos tienen un submenú.

- **Lista** (`screens/menu/list.rs`): Seguir, Jugar, La IA, Circuitos, Opciones y Salir, en una columna. Jugar: duelo, carrera, contrarreloj, conducción libre y kart. La IA: ver, carrera de versiones, progresión y entrenar. → solo entra en un submenú: nunca abre nada. Las claves de `--open` son las de siempre, más `kart`.
- **Seguir** abre la última partida (modo y circuito) sin pasar por ninguna página. Sale solo si se puede: si se ha borrado el circuito o falta la IA, no está. Clave `last_game` en `settings.json`.
- **Kart:** se elige en Jugar o en Opciones y se recuerda. Ya no se pregunta en cada partida, así que una contrarreloj son dos Intros menos.
- **Circuitos:** la tarjeta enseña tu récord en vez de los metros, la medalla y «IA» si la IA lo sabe. Debajo, el récord con el nombre de la medalla, la mejor vuelta de la IA y, en los de evaluación, «La IA nunca lo ha practicado». La vuelta de la IA se calcula en otro hilo (`play/aitimes.rs`) y se recuerda durante la sesión: abrir la página no espera.
- **Opciones** en secciones: Juego, Pantalla, Sonido, Teclas e IA, y una frase que explica cada línea. Sobre una partida en pausa no salen el kart ni la IA, porque solo cambian la siguiente.
- **Teclas** (`play/keys.rs`): girar, acelerar, frenar y derrapar se cambian por otra letra, Mayús o Ctrl. Si la tecla era de otra acción, se intercambian. Las que ya hacen algo en el juego no se pueden usar, y lo dice. Las flechas y Espacio valen siempre, así que nadie se queda sin conducir. La ayuda enseña las elegidas. Clave `keys` en `settings.json`.
- **Entrenar:** dos cosas con nombre llano, «Aprender un circuito» y «Aprender todos los circuitos», con lo que tardan y una barra de progreso. Las configuraciones, los pasos y el registro están en «Avanzado».

### Aceptación
- → no abre una partida ni sale del juego desde ninguna línea.
- Dos acciones nunca comparten tecla, tampoco con un `settings.json` escrito a mano.
- Las claves de `settings.json` que no se conocen se conservan.
- Abrir la página de circuitos con 9 tarjetas y la IA de 12M pasos: 18 ms, medido en un test con la ventana simulada.

## F13. Leer la carrera

**Qué es:** saber qué viene y cómo vas sin apartar la vista de la pista.

- **Paneles con flechas** (`place_arrows` en `scene.rs`): tres por curva, por fuera, desde donde empieza hasta su punto más cerrado, así que al final de una recta quedan justo enfrente. Solo en las curvas que no se pueden tomar a fondo (`max_path_curvature` a velocidad de crucero): si no hay panel, no hace falta soltar el gas. No usan el generador aleatorio, así que el resto del decorado no se mueve. De noche brillan, como las señales de verdad.
- **Dirección contraria** (`play/wrongway.rs`): sale tras un segundo mirando a más de 120° del sentido de la pista y en marcha, y se queda hasta que el kart se gira. Dar marcha atrás para salir de un sitio no cuenta. Lejos de la pista no se dice nada: allí no hay sentido bueno.
- **Clasificación:** a cuántos segundos de ti va cada uno, en vez de «1/3», que ya está en la barra de vueltas. Se mide al pasar por marcas cada 10 m, con la hora a la que pasó cada kart, así que no parpadea y no depende de la velocidad de ese momento.
- **Contrarreloj:** un panel en vez de dos. Grande, el tiempo de la vuelta y la diferencia con el récord; pequeños, el récord y la siguiente medalla. El total, la última vuelta y la mejor están en los avisos y en los resultados.
- **Conducción libre:** el modo, la cámara, la luz y el circuito se retiran a los 4 segundos. Vuelven si cambia algo, al abrir la ayuda y al salir de la pausa.
- **Minimapa** de 56 píxeles en vez de 40. Tu kart es una flecha que apunta hacia donde vas; los demás siguen siendo cuadrados.

### Aceptación
- Cada curva cerrada de los tres circuitos fijos tiene sus tres paneles, por fuera y apuntando hacia donde gira; ninguna otra los tiene.
- Una vuelta buena nunca dispara el aviso, tampoco en los circuitos con cruce.
- La distancia entre dos karts que pasan por los mismos sitios con 1,5 s de diferencia es 1,5 s vayan a la velocidad que vayan.

---

## F14. La primera partida

**Qué es:** que alguien que acaba de instalar el juego pueda jugar a todo y sepa qué pulsar.

- **IA de serie** (`assets/ia/de-serie/`): el entrenamiento del 24 de diciembre, con el mejor modelo, las métricas y 8 versiones, que son las que enseña «Progresión». Ocupa 1,4 MB. Es un run como los demás, así que sirve para correr, verla, la progresión, las medallas y la última generación del duelo.
- **Cuál corre:** la elegida en Opciones; si no, la mejor de `runs/` que haya aprobado el examen; si no hay, la de serie. El examen son tres vueltas en los 20 circuitos de evaluación, y se aprueba con 18 sin salirse. Lo hace cada entrenamiento de «Todos los circuitos» al acabar, también si lo paras, así que una IA a medio aprender no ocupa el sitio de la de serie. La de serie solo falta en una carpeta sin `assets/`, y entonces el menú sigue diciendo «Entrena una IA primero».
- **Consejos** (`play/tips.rs`), abajo, entre el mapa y la velocidad:
  - «Acelera con W o ↑», en la cuenta atrás o tras 1,5 s parado.
  - «Mantén Mayús o Espacio y gira», dos segundos antes de una curva con paneles.
  - «Suelta en magenta: más turbo», mientras derrapas.
  - «Acelera justo antes del ¡YA!», en la cuenta atrás de quien ya sabe acelerar (F15).
- **Hasta que lo haces:** acelerar, derrapar 0,2 s, soltar con chispas amarillas o magenta y salir con turbo. Queda en `settings.json` (`tips_done`), así que no vuelve a salir en otra partida. Quien ya sabe jugar no ve ninguno.
- **Sin insistir:** cada uno está al menos 3 s, para poder leerlo, y sale cuatro veces por partida como mucho. Con el piloto automático, en los resultados y con «Dirección contraria» no hay.
- Llevan las teclas elegidas por el jugador. En Opciones → Juego, «Consejos» los quita o los vuelve a sacar.

### Aceptación
- Con una carpeta sin `runs/`, «Carrera contra la IA», «Ver a la IA» y «Progresión» se abren sin mensajes.
- La IA de serie se carga entera, tiene las versiones de la progresión y da tres vueltas limpias en Puerto, Cañón y un circuito de evaluación.
- Un piloto que nunca derrapa ve el consejo del derrape cuatro veces en tres vueltas, nunca menos de 3 s.

---

## F15. El turbo de salida

**Qué es:** acelerar justo antes del «¡YA!» da un empujón. Vale en contrarreloj, duelo y carrera, solo para el jugador.

- **Cuánto** (`play/launch.rs`): magenta si pisas en los últimos 0,2 s, amarillo en los últimos 0,45 y cian en los últimos 0,8. Antes, o después del «¡YA!», nada. Se puede soltar y volver a pisar.
- **Se ve al pisar,** no al salir: las ruedas toman el color, se abre el anillo del derrape y suena el tic de ese nivel. Al salir, el estallido, la llama y los km/h de siempre.
- **Qué da:** es el empujón de un derrape con esa carga (`DriftState::launch`). Con el piloto automático, 0,3, 0,5 y 0,7 s en la primera vuelta.
- **Los récords siguen valiendo:** el paso de física es el mismo y no ha hecho falta subir `PHYSICS_VERSION`. La primera vuelta, aun con el mejor turbo, es 0,4 s más lenta que una lanzada.
- Desde arriba, la cuenta atrás va más alta: antes tapaba el kart.

### Aceptación
- En los tres circuitos fijos y en cinco de evaluación, la mejor salida gana más de 0,5 s y no hace que la primera vuelta sea la más rápida.
- Llegar con el acelerador pisado desde antes no da nada.
- Con el piloto automático no hay turbo de salida.

### Sin comprobar
Si las tres ventanas son fáciles o difíciles solo se sabe jugando. Están en `TURBOS` (`play/launch.rs`).

---

## F16. La música

**Qué es:** dos temas propios, tocados por el sintetizador nota a nota (`sound/music.rs`). No hay ficheros de audio. Sale de la propuesta de `SONIDO.md`.

- **Menús** (92 pulsos por minuto): melodía, arpegio y bajo suaves, sin batería. Suena también al ver a la IA, al aprender y en «Dónde pierdes».
- **Carrera** (136): 32 compases con bajo, arpegio, batería y melodía. En la última vuelta sube a 156 sin cortarse.
- **Calla** en la cuenta atrás, en la pausa, con los resultados y en el editor. Tras una pausa sigue donde estaba; si calla más de 2 s, empieza desde el principio.
- **Opciones:** «Sonido» apaga todo, igual que F9; «Efectos» y «Música» van de 0 a 10, y las dos salen a 5. Claves `sound`, `sound_volume` y `music_volume`.
- **Por debajo de los efectos:** a igual volumen, el tema de carrera suena menos que el motor, y los avisos sobresalen.

### Aceptación
- Ni satura ni da chasquidos, tampoco con todos los efectos a la vez y los dos volúmenes a 10.
- Con el sonido apagado sale silencio exacto.
- Un segundo de todo a la vez cuesta menos de 40 ms.

### Sin comprobar
Si gusta: solo se ha medido, nadie la ha escuchado. Los tests dejan `musica-menu.wav`, `musica-carrera.wav` y `musica-ultima-vuelta.wav` en `target/sounds/`.

---

## F17. Entrena tu peor tramo

**Qué es:** repetir sin parar el sitio donde más tiempo te saca la IA, contra tu propia vuelta.

- **Se llega** desde la contrarreloj: los resultados dicen «La IA te saca 0,82 s en tu peor tramo», y en el mapa de «Comparar» Intro entrena el peor, y 2 y 3 los dos siguientes. Dos líneas amarillas marcan sus extremos, en el mapa y en la pista.
- **Un tramo son 250 m como mucho,** unos diez segundos. Quien no derrapa pierde en toda la vuelta, y sin ese límite su peor tramo sería el circuito entero.
- **Cada intento** (`play/practice.rs`) sale unos 3 s antes, donde estaba tu kart en esa vuelta y a la misma velocidad. Si el tramo está junto a la meta, sale desde el final de la vuelta anterior. Si tu mejor vuelta es la primera, sale parado, y se compara con la primera de la IA. Si en ese momento ibas por la hierba, sale un poco antes.
- **Se ven** tu fantasma (F), el de la IA (I), el tiempo del intento, el mejor, el de tu vuelta y el de la IA. Al acabar, el tiempo se queda 1,6 s, en verde si mejoras, y empieza otro intento.
- **Suena** un pitido al entrar en el tramo, y al salir, la campanilla de la vuelta si es tu mejor intento o la del récord si igualas a la IA.
- **No toca el récord:** un intento no es una vuelta. Tampoco funcionan las teclas que cambian de circuito o de modo.

### Aceptación
- El intento empieza a menos de 5 cm del fantasma, y repetido por el mismo piloto da el mismo tiempo con 0,06 s de margen, también junto a la meta y en el circuito con puente.
- Nunca empieza en la hierba.
- Al salir se vuelve al mapa, y el fichero del récord es el mismo byte a byte.

---

## F18. Tres objetivos por circuito

**Qué es:** algo más que hacer en cada circuito que bajar el tiempo. Solo en contrarreloj.

- **Oro:** el de siempre. Sale del récord y de la vuelta de la IA, así que no se guarda dos veces.
- **Sin hierba:** una vuelta entera, conducida a mano, sin salir del asfalto.
- **3 turbos:** tres turbos de derrape amarillos o magenta en la misma vuelta. Los cian no cuentan: con toques cortos en una recta salen treinta por vuelta. Tampoco el de salida ni los del piloto automático. Se consigue en el momento, sin esperar a la meta.
- **Solo se ofrece lo que se puede hacer.** Sin una IA que sepa el circuito no hay oro. Los tres turbos se ofrecen si la IA los hace en alguna de sus vueltas; si la tuya no derrapa, se mira la de serie. Lo que ya está hecho se ve siempre.
- **Se ven** en los resultados, en la tarjeta (un cuadro por objetivo) y con su nombre en la franja del circuito elegido. En carrera, un aviso lleva la cuenta de los turbos mientras falten.
- **Se guardan** en `records/objetivos/`, un fichero por circuito (`play/goals.rs`).

### Medido
La IA de serie hace entre 3 y 10 turbos amarillos o magenta por vuelta en los tres circuitos del juego, los de `tracks/`, los 20 de evaluación y 12 al azar.

---

## F19. La IA prueba tu circuito

**Qué es:** en el editor, al soltar una esquina, se ve lo que tarda la IA en ese circuito o dónde se sale.

- **Cuándo:** con el circuito válido y 0,3 s sin cambios. Mientras arrastras una esquina o la meta, o si hay problemas, no conduce nadie. Cambiar el decorado no cuenta como cambio.
- **Quién:** la misma IA que en las carreras o, si es más rápida, la que haya aprendido ese circuito con F6. Al volver de otra pantalla se pregunta de nuevo.
- **El tiempo** es el mismo que da el menú en la tarjeta del circuito: su mejor vuelta lanzada (`play/aitimes.rs`).
- **La X** es el último punto del kart antes de darse por perdido, sea porque se sale o porque se atasca. Si el circuito se puede aprender, el panel recuerda que F6 le enseña.
- **En otro hilo.** Si el diseño cambia antes de que llegue la respuesta, no se enseña: cada una va con su diseño. Volver con Ctrl + Z a uno ya probado no lo repite.

### Aceptación
- El tiempo y la X son los de la misma IA conduciendo fuera del editor.
- Una respuesta atrasada nunca sale sobre otro diseño.
- Sin ninguna IA, el panel es el de siempre.

---

## F20. Borradores y línea de meta en el editor

**Qué es:** se puede guardar un circuito a medio hacer y, si tiene cruces, elegir dónde va la meta.

- **Borradores.** Ctrl + S con problemas escribe el diseño en `tracks/borradores/`, con el nombre de su circuito. El fichero de `tracks/` no cambia, así que el juego nunca ve un circuito a medias.
- **Al abrir** un circuito con borrador se sigue por el borrador, y Ctrl + Z devuelve el circuito guardado. El panel dice «BORRADOR» y el menú «Editar circuito» también. Para jugar o aprender no salen.
- **Al guardar sin problemas** se escribe el circuito y se borra el borrador. Si no se puede borrar, se avisa: si no, la próxima vez se abriría.
- **El nombre queda cogido:** ni otro circuito ni `--new` pueden usar el de un borrador.
- **La meta** se arrastra y va por la carretera, al punto más cercano al ratón. Solo con cruces: sin ellos el fichero no la lleva y el juego la pone en el tramo más recto.
- **En un puente**, si la meta pasa de un lado a otro de una rama, se cambia también cuál se llama primera. La carretera de arriba sigue siendo la misma.
- **Si la meta queda en mal sitio** (en una curva, fuera de la carretera, cerca de un cruce o en una rampa), la carretera se sigue viendo y el panel dice «Arrastra la meta».

### Aceptación
- Un diseño con problemas nunca cambia el fichero de un circuito, tampoco con «guardar como».
- Lo que se guarda como borrador se vuelve a leer igual.
- Arrastrar la meta es un solo paso de Ctrl + Z y no mueve nada más.

---

## Rechazadas

- **Tu clon:** sin el usuario no se puede comprobar que se parezca a él; el teclado promediado y el derrape (que la IA no tiene) lo dejan en un mal conductor.
- **Cantera y Gran Premio:** las semillas difieren en fiabilidad más que en estilo; mucho código para repetir las carreras que ya hay.
- **Aprender con afinado desde la referencia:** sustituida por F1 desde cero, más simple y ya medida.
- **Caja negra completa:** ilegible en 320×180; queda solo su mapa (F6).
- **La red por dentro:** 64×64 neuronas parpadeando no explican nada; queda solo "qué mira" (F3).
- **Mapa de aprendizaje aparte:** absorbido por F1.
- **Repetición con cámaras de televisión:** la calidad de planos y cortes no se puede comprobar sin ojos.
- **GIF:** los vídeos 1080p de la fase 4 ya sirven para enseñarlo; queda la captura PNG.
- **Eco y motores de la IA:** lo más fácil de hacer mal sin poder oírlo. La música, que también se dejó fuera aquí, se hizo después (F16).
- **Medallas con piloto automático de reserva y circuito del día:** tiempos regalados y relleno.

## Para acabar

El resumen de la mañana incluye un recorrido de diez minutos: aprender `Nuevo circuito` (F1), correr contra su fantasma (F2), sabotear a la IA (F3) y soltar el enjambre (F5).
