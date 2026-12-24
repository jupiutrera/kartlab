# Plan: acabar la migración a Rust y añadir funciones nuevas

Escrito la noche del 23 de diciembre de 2026. El usuario pidió hacerlo todo sin preguntas: terminar la migración y añadir funciones nuevas. Cada punto se marca cuando está hecho **y comprobado**, no antes. Si algo se queda fuera, se dice aquí con el motivo.

## Reglas durante todo el plan

- Nada de GPU. La IA nunca ve píxeles. Todo original.
- Python es la referencia mientras exista: cada pieza del dibujo se compara píxel a píxel con imágenes grabadas de Python.
- No se regraba una referencia ni se afloja una tolerancia para que pase un test.
- Un commit por paso que funciona. Se fusiona en `main` solo con todos los tests y la CI en verde y con una comprobación hecha por alguien distinto de quien programó.
- Nada de entrenamientos de más de 30 minutos.
- No se tocan los ficheros del usuario: `runs/`, `records/`, `settings.json`, `SONIDO.md`, `galeria.png`, `sens.npz` ni `tracks/nuevo-circuito.json`.

## A. Base del dibujo (`crates/kart-render`)

- [x] A1. Superficie de 320×180 con las primitivas que se usan de pygame: rellenar, copiar, copiar con color transparente, suma de luz, línea, líneas, polígono, círculo y elipse. Idénticas píxel a píxel.
- [x] A2. Paleta, tablas de niebla y variantes de luz.
- [x] A3. Letra de píxel, piezas de interfaz y letras grandes.
- [x] A4. Cámaras y proyección.

## B. Fase 3: el juego

- [x] B1. Mundo: suelo, textura, cielo, sprites, chispas y escena.
- [x] B2. Puente y túnel.
- [x] B3. Vista cenital.
- [x] B4. HUD, vista del juego, paneles, gráfica de recompensa, vista cerebro, HUD de carrera y pantalla de título.
- [x] B5. Ventana sin GPU, teclado, ratón, escala entera, pantalla completa y modo sin ventana para capturas y tests.
- [x] B6. Contrarreloj con los récords guardados de Python, ajustes, conductores, versiones, reglas de carrera y lanzamiento de entrenamientos.
- [x] B7. Conducir a mano, con derrape, fantasma y vista cenital.
- [x] B8. Menú principal y todas sus pantallas.
- [x] B9. Visor: título, ver a la IA, carrera de versiones, progresión y carrera contra la IA.
- [x] B10. Entrenamiento en directo.
- [x] B11. Galería de circuitos y medida de tiempos del render.
- [x] B12. Tests de Python de todo lo anterior pasados a Rust, CI, documentación, PR y fusión.

## C. Fase 4: editor, vídeos y retirada de Python

- [x] C1. Editor de circuitos, con cruces y puentes.
- [x] C2. Vídeos de 1080p a 60 fps.
- [x] C3. Tests de Python que queden, pasados a Rust. Tabla de qué test de Python cubre qué test de Rust.
- [x] C4. Etiqueta `python-final` en el último commit con Python y retirada de `src/`, `scripts/`, `tests/`, `pyproject.toml` y `uv.lock`.
- [x] C5. `Jugar.bat`, los dos README, `CLAUDE.md` y `docs/assets.md` al día. PR y fusión.

## D. Funciones nuevas

Pasaron por tres agentes: uno propuso, otro criticó y otro decidió. La especificación de cada una, con sus textos, límites y criterios de aceptación, está en `docs/funciones-nuevas.md`.

- [x] D0. Debate cerrado y lista escrita aquí.
- [x] D1. La IA aprende tu circuito.
- [x] D2. Rival: fantasma de la IA y medallas en la contrarreloj.
- [x] D3. Sabotear a la IA y ver qué mira.
- [x] D4. Sonido, solo efectos.
- [x] D5. Enjambre de 200 karts.
- [x] D6. Mapa de dónde pierdes contra la IA.
- [x] D7. Captura con F12.

## E. Acabado

- [x] E1. Repaso de cada pantalla con capturas: textos, alineación, colores y coherencia.
- [x] E2. Rendimiento medido: milisegundos por fotograma y tiempo de arranque, comparados con Python. En el portátil de siempre (i5-1135G7), sin nada más en marcha:

  | | Python | Rust |
  | --- | --- | --- |
  | Arrancar y pintar el primer fotograma del menú | 1.574 ms | 62 ms |
  | Dibujar un fotograma y ampliarlo a 1280×720 | 2,2-2,9 ms | 0,5 ms |
  | Dibujar un fotograma y ampliarlo a 1920×1080 | 2,7-3,4 ms | 0,7 ms |
  | Simulación, un entorno | 6.300 pasos/s | 508.000 pasos/s |
  | Entrenar 1,5M pasos | 8-19 min | unos 20 s |
- [x] E3. Revisión independiente del código completo y arreglo de lo que salga.
- [x] E4. Prueba del juego compilado desde un clon recién bajado (93 s de compilación): las órdenes del README desde cero y, con una copia de la carpeta del usuario, sus runs, sus circuitos y sus récords.
- [x] E5. Memoria y resumen para la mañana: qué hay, cómo probarlo y qué ha quedado fuera.
