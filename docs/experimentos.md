# Experimentos

Registro de los entrenamientos relevantes, el más reciente arriba. Cada entrada sigue esta plantilla:

```markdown
## AAAA-MM-DD · <nombre del run>

- **Commit:** `abc1234`
- **Run:** `runs/AAAA-MM-DD_<nombre>/`
- **Configuración:** `configs/<fichero>.yaml` y qué cambia respecto al anterior
- **Qué se probó:**
- **Resultados:** pasos, tiempo, pasos por segundo, recompensa media, vueltas completadas y % de circuitos de evaluación superados
- **Conclusiones:**
- **Siguiente paso:**
```

Los entrenamientos de noviembre de 2026 se hicieron con la versión en Python. Los scripts que nombran están en la etiqueta `python-final`.

## 2026-12-24 · receta corta para el duelo (4 pruebas)

- **Commit:** rama `feat/rival-que-aprende`, sin commit propio: se midió antes de guardar el código.
- **Run:** no se guardan. Se repiten con `drive --duel`.
- **Configuración:** `duel_recipe` en `crates/kartlab/src/play/pilots.rs`: semilla 0, 1M de pasos, 8 entornos, lote de 1.024, sin derrape y un solo circuito. El resto, lo de fábrica.
- **Qué se probó:** si una IA que empieza de cero llega a ser un rival en lo que se tarda en dar una vuelta, y si mejora de forma que se note de una vuelta a la siguiente.
- **Resultados:** 16 s de entrenamiento en Puerto, con 4 hilos; entre 18 y 23 s en los otros, medidos de dos en dos.

  | Circuito | Primera vuelta entera | Última generación | Mejor IA que ya había |
  | --- | --- | --- | --- |
  | Puerto | 42,7 s | 40,8 s | 39,0 s |
  | Cañón | 49,3 s | 44,5 s | 43,4 s |
  | Meseta | 57,0 s | 54,7 s | 52,5 s |
  | Un circuito propio | 71,0 s | 68,7 s | 64,9 s |

- **Conclusiones:**
  - Da la primera vuelta entera antes de que el jugador acabe la suya.
  - El salto de la generación 1 a la 2 es grande: pasa de no llegar a ser más rápida que el piloto automático (46,2 s en Puerto).
  - En el circuito propio, el mejor tiempo hecho a mano (67,1 s) queda entre la última generación y la mejor IA.
- **Siguiente paso:** jugarlo. Si la generación 2 resulta dura para quien empieza, guardar más a menudo entre 64k y 200k pasos.

## 2026-12-24 · la IA aprende a derrapar (unas 100 pruebas)

- **Commit:** `d7eb2a9`
- **Run:** `runs/2026-12-24_1242_random-tracks/`. Los de prueba no se guardan. Es la IA de serie: una copia con 8 versiones está en `assets/ia/de-serie/`.
- **Configuración:** `configs/random_tracks.yaml`. Respecto al anterior:
  - tercer número en la acción, el botón de derrape, y cuatro más en la observación (botón, lado, turbo ganado y turbo que queda): 22 en total;
  - 12M pasos, 32 entornos, tandas de 256 pasos, lotes de 2.048 y tasa de aprendizaje de 10⁻³ que baja a 0;
  - circuitos de 700-1.400 m, 8-15 m de ancho y curvatura entre 0,2 y 1;
  - la recompensa cambia (abajo).
- **Qué se probó:** que la IA use el derrape y el turbo como un buen jugador. La física no se toca. La IA de antes iba a fondo (24,0 m/s de media) y no podía ir más deprisa: solo el turbo puede mejorarla. Encadenar derrapes en una recta da como mucho 25,8 m/s, un 7 % más.
- **Lo que no funcionó:** con el botón y nada más, aprende a no pulsarlo nunca.
  - Un derrape corto no da nada, así que lo abandona antes de descubrir los largos.
  - Un buen derrape gana 2 o 3 metros. Salirse cuesta lo que se deja de ganar, unos 260. Mientras explora, no le compensa.
  - Tampoco bastan una red de 128 × 128, ver la curvatura de lo que viene ni un instructor que lleve el botón en parte de los intentos.
- **Lo que funcionó:**

  | Cambio | Por qué |
  | --- | --- |
  | `par_speed: 14` | Solo se premia lo que se avanza por encima de 14 m/s. La velocidad pesa más frente al riesgo |
  | `log_std_end: -2.3` | El temblor de la exploración baja durante el entrenamiento. Temblando no se conduce al límite |
  | `off_track_penalty: 10` | Con 20 solo derrapan 2 de 5 semillas; con 10, las ocho probadas |
  | `stuck_penalty: 10` | Con `par_speed`, quedarse quieto salía más barato que arriesgarse: 3 de 8 no aprendían a moverse |
  | `start_drifting: 0.4` | Un 40 % de las salidas son en pleno derrape: aprende pronto a llevarlo y a soltarlo |
  | `turbo_value: 10` | El turbo se apunta mientras se gana y se descuenta al gastarlo. Al final no suma nada, así que no hay truco que lo explote |
  | `mirror: true` | La mitad de los intentos se ven en un espejo. Sin esto no derrapaba en las curvas a la derecha |
  | `lap_bonus: 0` | El premio por vuelta era ruido para el crítico |
  | `track_curviness` hasta 1 | Sin horquillas cerradas al entrenar se salía en Puerto y en Cañón |

- **Recetas comparadas** en 44 circuitos que no se usan para entrenar ni para la evaluación final (los tres de exhibición, 40 al azar y uno propio). Cada fila va de la peor semilla a la mejor:

  | Receta | Semillas | Circuitos | Velocidad media | Derrapando |
  | --- | --- | --- | --- | --- |
  | La de antes (referencia de noviembre) | 1 | 43 | 24,0 m/s | 0 % |
  | Salidas derrapando, turbo y espejo | 6 | 42-44 | 24,0-24,8 | 0-54 % |
  | Más `par_speed` y menos ruido, castigo 5, 4M | 4 | 33-41 | 24,9-25,4 | 57-93 % |
  | Castigo 20, 12M | 4 | 42-44 | 24,2-25,1 | 16-93 % |
  | Castigo 5 y desde la mitad 20, 8M | 4 | 41-43 | 25,2-25,5 | 89-92 % |
  | Castigo 10, 8M | 4 | 43-44 | 25,0-25,3 | 83-93 % |
  | **La definitiva:** castigo 10, 12M y el mejor modelo elegido en 33 circuitos | 4 | 43-44 | 25,2-25,4 | 85-90 % |

- **Resultados:** 12M pasos en 2 min 43 s (4 hilos). La semilla 0, la de la configuración, pasa los 44 circuitos, y no hizo falta elegir otra.
  - En los 20 de evaluación: 100 %, con el 90 % del tiempo derrapando. Las otras tres semillas: 100, 100 y 95 %.
  - Vuelta media en ellos: 36,2 s. La referencia de noviembre, 37,9 s.
  - Puerto 39,2 s, Cañón 43,3, Meseta 52,6 y el propio 65,6. Antes: 41,5, 46,1, 55,0 y no lo terminaba.
  - El derrape aparece entre los 300k pasos (9 % del tiempo) y el millón (73 %).
- **Conclusiones:**
  - No era cuestión de entrenar más, sino de que compensara arriesgarse: importa cuánto cuesta un error frente a lo que gana un acierto.
  - Derrapar o no es cosa de dos estados: o se queda en un 5-25 % o sube al 80-90 %. Hay que probar cada receta con varias semillas; con una sola se saca la conclusión equivocada.
  - La última versión puede ser peor que la mejor. Al acabar, la mejor se guarda entre las demás, y es la primera que enseña el visor.
- **Dificultad en las carreras:** el limitador de velocidad sacaba a esta IA de lo que sabe hacer. En Fácil se salía hasta 20 veces por carrera en un circuito difícil. Ahora su kart va a cámara lenta (73, 80 y 89 % del ritmo) y, en 16 carreras (cuatro niveles, cuatro circuitos), solo se reinició dos veces, tras unos 700 topetazos.

### «Aprender un circuito» con derrape

- **Commit:** `34c2d75`. La receta está en `play/pilots.rs`, y es también la de `fixed_track.yaml` y `demo_live.yaml`.
- **Qué se probó:** que el especialista también derrape y gane a la IA general en su circuito. Con un solo circuito no aprende (1-28 % en todas las variantes).

  | Receta, 5M pasos | Derrapando | Resultado |
  | --- | --- | --- |
  | 80 % de práctica en otros circuitos, siempre | 60-91 % | No llega a afinar el suyo: más lento que la general |
  | Práctica, y a los 2-3M se concentra | 22-64 % | Limpio y constante, pero si aún no derrapaba ya no aprende |
  | Lo mismo, con todo práctica hasta los 2M | 11-87 % | Depende de la semilla |
  | Lo mismo, sin bajar el ruido hasta los 2M | 17-84 % | Lo descubren 9 de 12 semillas antes de los 2M |
  | **La definitiva:** además, empieza por esas nueve semillas | 87-92 % | Gana a la general |

- **Resultados:** 68 s de entrenamiento. Mejor vuelta lanzada: 64,9 s en el circuito propio (la general, 65,6; el especialista de antes, unos 69) y 50,0 en Bahía del Faro (50,9; antes 52,4).
- **Conclusiones:** mientras solo practica, el entrenamiento es idéntico para cualquier circuito, así que una semilla comprobada vale para todos. En otro procesador los decimales pueden cambiar y con ellos el resultado; entonces queda la probabilidad de siempre, tres de cada cuatro, y «Repetir» prueba otra semilla.
- **Siguiente paso:** que lo descubra con cualquier semilla.

## 2026-12-24 · «Aprender un circuito» (9 circuitos, 3 semillas)

- **Commit:** `dcb92c7`.
- **Run:** no se guardan. En el juego, cada especialista queda en `pilots/<circuito>/`.
- **Configuración:** la receta de `play/pilots.rs`: un solo circuito, 1M pasos, 8 entornos, tandas de 512 pasos, lotes de 1.024, 10 épocas y tasa de aprendizaje fija de 3·10⁻⁴. Se guarda el mejor modelo de las evaluaciones de cada 100k pasos.
- **Qué se probó:** si aprende siempre el circuito, sea cual sea, y si gana al modelo de referencia, que conduce en cualquiera. Los nueve: Puerto, Cañón, Meseta, Bahía del Faro y cinco al azar (semillas 1001 a 1005).
- **Resultados:** los 27 entrenamientos acaban con un modelo que da tres vueltas sin salirse, en 14 s de media (13-16) en el portátil de siempre, sin nada más en marcha.
  - Primera vuelta durante el entrenamiento: entre los 31k y los 71k pasos.
  - Primera evaluación con tres vueltas limpias: 21 a los 100k pasos, 5 a los 200k y 1 a los 300k.
  - Mejor vuelta del especialista (la mejor y la peor de las tres semillas) frente a la del modelo de referencia:

  | Circuito | Especialista | Referencia |
  | --- | --- | --- |
  | Puerto | 41,0-42,3 s | 41,5 s |
  | Cañón | 44,5-44,9 s | 46,1 s |
  | Meseta | 54,3-54,8 s | 55,0 s |
  | Bahía del Faro | 52,4-52,5 s | 52,7 s |
  | Semilla 1001 | 39,0-39,2 s | 38,2 s |
  | Semilla 1002 | 37,1 s | 37,2 s |
  | Semilla 1003 | 37,1-37,7 s | 37,3 s |
  | Semilla 1004 | 36,7-36,8 s | 37,3 s |
  | Semilla 1005 | 37,1-37,3 s | 37,2 s |

- **Conclusiones:** la receta es fiable. Con un millón de pasos, el especialista va parejo con el modelo de referencia: gana claramente en Cañón, Meseta y la semilla 1004, y pierde un segundo en la 1001. Donde de verdad hace falta es en los circuitos propios que la referencia no sabe terminar.
- **Siguiente paso:** si se quiere un rival más rápido, probar más pasos o premiar el tiempo de vuelta. Es una decisión sobre la recompensa, así que queda para el usuario.

## 2026-12-23 · random-tracks en Rust frente a Python (29 semillas)

- **Commit:** `d570694` (entrenamiento en Rust). Los de Python, con su código de entrenamiento de siempre, que esta rama no cambia.
- **Run:** no se guardan. Se repiten con `cargo run --release -- train configs/random_tracks.yaml --seed N`.
- **Configuración:** `configs/random_tracks.yaml` sin cambios de aprendizaje, solo la semilla. 20 semillas en Rust (0 a 19) y 9 en Python (0 a 8; la 0 es el modelo de referencia de noviembre).
- **Qué se probó:** si el PPO propio aprende igual que el de Stable-Baselines3. Todos los modelos se miden con el evaluador de Rust, los de Python convertidos.
- **Resultados:** medias, con el mínimo y el máximo entre paréntesis.

  | | Rust | Python |
  | --- | --- | --- |
  | Mejor modelo, 20 circuitos de evaluación | 96,0 % (90-100) | 95,6 % (90-100) |
  | Modelo final, 20 circuitos de evaluación | 95,0 % (85-100) | 95,0 % (90-100) |
  | Mejor modelo, 200 circuitos al azar | 98,0 % (92-100) | 97,2 % (90-100) |
  | Modelo final, 200 circuitos al azar | 97,3 % (88-100) | 97,7 % (90-100) |
  | Mejor modelo, circuitos de exhibición (de 3) | 2,3 | 2,0 |
  | Vuelta media del mejor modelo | 38,0 s | 38,0 s |
  | Tiempo de 1,5M pasos | unos 20 s | de 8 a 19 min |

  - Las curvas de recompensa se superponen desde el principio hasta el final (348 ± 20 y 347 ± 20 en el último punto).
  - Aparte de esto, con los datos de 40 tandas grabadas en Python (163.840 pasos), Rust da los mismos episodios, las mismas recompensas y, tras 1.600 pasos de gradiente, los mismos pesos con una diferencia de 3·10⁻⁴.
- **Conclusiones:**
  - Las dos versiones aprenden igual: ninguna diferencia de la tabla se distingue del azar (test de permutación, p entre 0,4 y 1).
  - La semilla importa más de lo que parecía. Con las tres primeras de Python (100 % en los 200 circuitos) parecía que Rust era peor, y era suerte.
  - **El modelo de referencia salió de una semilla buena.** De los otros 8 runs de Python, 2 tienen un mejor modelo que supera los 20 circuitos, y ninguno de esos 2 supera además los tres de exhibición. En Rust lo consiguen 6 de 20.
  - `eval:14` (la horquilla al final de la recta más larga) sigue siendo el caso límite: es el circuito que más falla en las dos versiones.
- **Siguiente paso:** ahora que un entrenamiento cuesta 20 segundos, se puede entrenar con varias semillas y quedarse con la mejor, o probar entrenamientos más largos.

## 2026-11-05 · modelo de referencia en el circuito en 8 (solo medición)

- **Commit:** `2c9f302` y `266e1ee` (cruces en simulación y vista), más el commit de la corrección del progreso en los saltos de rama de la misma rama `feat/circuito-ocho`. La medición se repitió con esa corrección.
- **Run:** `runs/2026-11-04_2159_random-tracks/` (modelo de referencia, `best_model`). No se reentrena y no se escribe nada en la carpeta del run.
- **Configuración:** `uv run python scripts/evaluate.py --run runs/2026-11-04_2159_random-tracks --checkpoint best --track-file tracks/ocho.json --laps 3`.
- **Qué se probó:** si un modelo entrenado solo con circuitos aleatorios sin cruces (rayos que ven solo los bordes de la propia rama) sabe cruzar «Lazo del Molino», un 8 con cruce a nivel a 90° (1.277 m, 13 m de ancho).
- **Resultados:** 3 vueltas completas sin salirse (éxito 100 %), con vueltas de 53,7, 52,5 y 52,5 s. Cada vuelta pasa dos veces por el cruce. El piloto automático de referencia en el mismo circuito tarda 57,4, 56,3 y 56,3 s: el modelo es algo más rápido.
- **Conclusiones:**
  - Los «muros falsos» del cruce (los rayos de una rama ven su propio borde dentro de la carretera de la otra) no bastan para sacarlo de la pista: completa tres vueltas sin salirse (cada una con dos pasos por el cruce). Con recta y 90° es el caso fácil; un cruce más oblicuo o con curvas pegadas podría comportarse distinto, no se ha medido.
  - Es una medición en una sola salida (la meta, sin salida aleatoria) y con un único circuito: no es un resultado de generalización.
  - El 8 queda como circuito de exhibición. Entrenar con cruces (más de 30 min) requiere el permiso del usuario y no se ha hecho.

## 2026-11-04 · demo-live (demo en directo)

- **Commit:** `4a5d3f6`
- **Run:** `runs/2026-11-04_2222_demo-live/`
- **Configuración:** `configs/demo_live.yaml`. Desde cero en Meseta, con checkpoints cada 10k pasos y prioridad baja.
- **Qué se probó:** cuánto tarda en empezar a completar vueltas, para enseñarlo en directo con `scripts/live.py`.
- **Resultados:** 401k pasos en 4 min 53 s.
  - **Primera vuelta completada:** a los 40k pasos, **32 s** después de arrancar.
  - **3 vueltas sin salirse en la evaluación:** a los 50k pasos (44 s), con vueltas de 60 s. Después, siempre el 100 %.
  - **Media de 1 vuelta por episodio:** a los 164k pasos (1 min 42 s).
  - **Media de 1,9 vueltas** (casi el máximo que permite el límite de 150 s): a los 270k pasos (3 min 42 s).
- **Conclusiones:**
  - Para una charla: en menos de un minuto el kart empieza a dar vueltas y en unos 4 minutos conduce limpio.
  - El visor recibe una versión nueva cada 10k pasos, unos 7 s.

## 2026-11-04 · random-tracks con tasa de aprendizaje lineal (modelo de referencia)

- **Commit:** `4a5d3f6`
- **Run:** `runs/2026-11-04_2159_random-tracks/`
- **Configuración:** `configs/random_tracks.yaml`. Respecto al anterior:
  - `start_heading: 0.6`: salidas con un desvío de hasta ±34°;
  - `lr_schedule: linear`: la tasa de aprendizaje baja de 3·10⁻⁴ a 0.
- **Qué se probó:** si la tasa de aprendizaje decreciente estabiliza el final y si las salidas con más desvío enseñan a recuperarse.
- **Resultados:** 1,5M pasos en 19 min 7 s.
  - **Primera vuelta:** a los 43k pasos (45 s).
  - **Evaluación periódica:** 100 % a los 200k pasos, una bajada al 60-90 % entre los 300k y los 700k, y **100 % de forma estable desde los 800k hasta el final**.
  - **Mejor modelo** (a los 1,3M pasos, desempatado por tiempo de vuelta):
    - **20/20 circuitos de evaluación (100 %)**, con vueltas medias de 37,9 s;
    - **los tres escaparate**: Puerto 41,5 s, Cañón 46,1 s y Meseta 55,0 s.
  - **Modelo final:** 95 % (se sale en la horquilla de `eval:14`) y también los tres escaparate.
- **Conclusiones:**
  - La tasa de aprendizaje decreciente elimina la oscilación del final.
  - Con el mejor modelo se supera el criterio de éxito con margen (100 % ≥ 90 %).
  - `eval:14` sigue siendo el caso límite: una horquilla de 16 m al final de la recta más larga. El modelo final aún llega pasado de velocidad.
  - **Modelo de referencia para la fase 4:** `runs/2026-11-04_2159_random-tracks/best_model.zip`.
- **Siguiente paso:**
  - Fase 4 (render pseudo-3D).
  - Si hace falta más margen: entrenamientos más largos (más de 30 minutos, con permiso) o más horquillas al final de rectas largas en la distribución de entrenamiento.

## 2026-11-04 · random-tracks con la física corregida

- **Commit:** `cbb9126`
- **Run:** `runs/2026-11-04_2129_random-tracks/`
- **Configuración:** igual que el anterior, pero con el rozamiento sin zona muerta y el desempate del mejor modelo.
- **Qué se probó:** si quitar la zona muerta del acelerador arregla `eval:14`.
- **Resultados:** 1,5M pasos en 23 min 47 s.
  - El ritmo cayó a ratos a 600 pasos/s; algo ajeno al entrenamiento cargó el portátil.
  - **Primera vuelta:** a los 46k pasos.
  - **Evaluación periódica:** 90 % a los 100k pasos y 100 % a los 200k, pero luego oscila entre el 70 y el 100 %.
  - **Modelo final:** 90 % en los 20 de evaluación (falla `eval:2` y `eval:14`) y se sale en Puerto y Cañón.
  - **Modelo del run anterior evaluado con la física nueva:** sigue en 95 % y completa los tres escaparate. Sigue atascándose en `eval:14`.
- **Diagnóstico de `eval:14`:**
  - Llega a la horquilla (R 16 m tras una recta de radio > 900 m) a 23,6 m/s y todavía con gas, frena tarde y se para.
  - Se queda mirando 25° hacia el exterior de la curva, con el borde a 6 m delante. Ahí la política pide un poco de freno (−0,06 a −0,12) y no sale.
  - La zona muerta no era la causa principal: es un estado de recuperación que casi no ve al entrenar, porque las salidas aleatorias solo se desvían ±14°.
- **Conclusiones:**
  - El criterio de éxito se cumple (90 %), pero entre entrenamientos hay bastante variabilidad.
  - La oscilación de la evaluación al final apunta a una tasa de aprendizaje demasiado alta para afinar.
- **Siguiente paso:**
  - Salidas con un desvío de hasta ±34° (`start_heading: 0.6`), para aprender a recuperarse.
  - Tasa de aprendizaje que baja linealmente hasta 0 (`lr_schedule: linear`).

## 2026-11-04 · random-tracks (circuitos aleatorios)

- **Commit:** `6fe963e`
- **Run:** `runs/2026-11-04_2108_random-tracks/`
- **Configuración:** `configs/random_tracks.yaml` con `--steps 1500000`. Respecto al anterior:
  - un circuito aleatorio nuevo en cada episodio, de 700-1.200 m, 10-14 m de ancho y curvatura entre 0,2 y 0,8;
  - el resto, igual. Sin currículo.
- **Qué se probó:** el segundo paso de la fase 3, generalizar a circuitos que nunca ha visto.
- **Resultados:** 1,5M pasos en 15 min 9 s, unos 1.650 pasos/s de media.
  - **Primera vuelta completada** a los 45k pasos (23 s).
  - **Evaluación periódica** (10 circuitos reservados, 3 vueltas): 50 % a los 100k pasos, 90 % a los 200k y 100 % desde los 800k, con vueltas medias de 38 s.
  - **Modelo final, 20 circuitos de evaluación:** 95 % de éxito (19/20). Vueltas de 37-40 s; el piloto automático de referencia tarda unos 41 s.
  - **Escaparate** (no vistos nunca): completa Puerto, Cañón y Meseta, con vueltas de 41,3 s, 47,9 s y 54,6 s.
  - **«Mejor» modelo** (el primero con 100 %, a los 300k pasos): también 95 %, pero se sale en Puerto y Cañón.
- **Diagnóstico del fallo** (`eval:14`):
  - Llega a 20 m/s a una curva de 16 m de radio al final de una recta muy larga y frena hasta pararse en plena curva.
  - Parado, la política pide un 6 % de acelerador. El rozamiento constante de 2 m/s² anulaba cualquier acelerador por debajo del 14 %, así que el kart no se movía y acababa en «atasco».
- **Conclusiones:**
  - Con circuitos aleatorios generaliza muy bien, sin currículo, y se cumple el criterio de éxito (95 % ≥ 90 %).
  - Ver circuitos variados también le enseña a frenar para las horquillas, que no aprendía en el circuito fijo.
  - El fallo restante viene de un defecto de la física (zona muerta del acelerador) más que del aprendizaje.
  - Con empate al 100 %, el criterio del mejor modelo se quedaba con el primero, que es peor.
- **Siguiente paso:**
  - Rozamiento de 0,5 m/s² más 0,065 por m/s, que mantiene la velocidad de crucero de 24 m/s y quita la zona muerta (`5e62911`).
  - Desempate del mejor modelo por el tiempo de vuelta (`cbb9126`).
  - Volver a entrenar con la misma configuración.

## 2026-11-04 · fixed-track (circuito fijo)

- **Commit:** `6bba42b`
- **Run:** `runs/2026-11-04_2101_fixed-track/`
- **Configuración:** `configs/fixed_track.yaml`.
  - Meseta: 1.334 m, 15 m de ancho, radio mínimo de 24 m.
  - PPO con 8 × 512 pasos por rollout, lote de 1024 y 10 épocas.
  - SubprocVecEnv ×8 con 1 hilo de PyTorch.
  - 18 observaciones (con volante y derrape) y recompensa por defecto.
- **Qué se probó:** el primer paso de la fase 3, completar vueltas en un circuito fijo y sencillo.
- **Resultados:** 504k pasos en 4 min 54 s, unos 1.700 pasos/s de media.
  - **Primera vuelta completada** a los 41k pasos (40 s de entrenamiento).
  - **Recompensa:** de −3 a 368. Desde unos 300k pasos completa 2 vueltas por episodio, el máximo que da el límite de 150 s desde una salida aleatoria.
  - **En Meseta:** 3 vueltas sin salirse, con vueltas de 54,6-56,7 s (el piloto automático de referencia tarda 60 s).
  - **En los 20 circuitos de evaluación:**

    | Modelo | Éxito |
    | --- | --- |
    | Final | 35 % |
    | Mejor de la evaluación periódica (a los 100k pasos) | 55 % |

  - **En Puerto y Cañón** se sale en la primera horquilla.
- **Conclusiones:**
  - La recompensa y las observaciones bastan para aprender a completar vueltas. En el circuito de entrenamiento aprende muy rápido (menos de 1 minuto hasta la primera vuelta).
  - Se especializa: Meseta no tiene curvas de menos de 24 m, así que no aprende a frenar para las cerradas.
  - Al seguir entrenando, la generalización empeora (55 % → 35 %), una señal de sobreajuste al único circuito.
  - Para la demo en directo (`configs/demo_live.yaml`, mismo circuito y mismos hiperparámetros) se espera que empiece a completar vueltas en menos de un minuto.
- **Siguiente paso:** entrenar con circuitos aleatorios (`configs/random_tracks.yaml`).
