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
- [ ] B5. Ventana sin GPU, teclado, ratón, escala entera, pantalla completa y modo sin ventana para capturas y tests.
- [x] B6. Contrarreloj con los récords guardados de Python, ajustes, conductores, versiones, reglas de carrera y lanzamiento de entrenamientos.
- [ ] B7. Conducir a mano, con derrape, fantasma y vista cenital.
- [ ] B8. Menú principal y todas sus pantallas.
- [ ] B9. Visor: título, ver a la IA, carrera de versiones, progresión y carrera contra la IA.
- [ ] B10. Entrenamiento en directo.
- [ ] B11. Galería de circuitos y medida de tiempos del render.
- [ ] B12. Tests de Python de todo lo anterior pasados a Rust, CI, documentación, PR y fusión.

## C. Fase 4: editor, vídeos y retirada de Python

- [ ] C1. Editor de circuitos, con cruces y puentes.
- [ ] C2. Vídeos de 1080p a 60 fps.
- [ ] C3. Tests de Python que queden, pasados a Rust. Tabla de qué test de Python cubre qué test de Rust.
- [ ] C4. Etiqueta `python-final` en el último commit con Python y retirada de `src/`, `scripts/`, `tests/`, `pyproject.toml` y `uv.lock`.
- [ ] C5. `Jugar.bat`, los dos README, `CLAUDE.md` y `docs/assets.md` al día. PR y fusión.

## D. Funciones nuevas

Pasaron por tres agentes: uno propuso, otro criticó y otro decidió. La especificación de cada una, con sus textos, límites y criterios de aceptación, está en `docs/funciones-nuevas.md`.

- [x] D0. Debate cerrado y lista escrita aquí.
- [ ] D1. La IA aprende tu circuito.
- [ ] D2. Rival: fantasma de la IA y medallas en la contrarreloj.
- [ ] D3. Sabotear a la IA y ver qué mira.
- [ ] D4. Sonido, solo efectos.
- [ ] D5. Enjambre de 200 karts.
- [ ] D6. Mapa de dónde pierdes contra la IA.
- [ ] D7. Captura con F12.

## E. Acabado

- [ ] E1. Repaso de cada pantalla con capturas: textos, alineación, colores y coherencia.
- [ ] E2. Rendimiento medido: milisegundos por fotograma y tiempo de arranque, comparados con Python.
- [ ] E3. Revisión independiente del código completo y arreglo de lo que salga.
- [ ] E4. Prueba del juego compilado en la carpeta del usuario, con sus runs y sus récords.
- [ ] E5. Memoria y resumen para la mañana: qué hay, cómo probarlo y qué ha quedado fuera.
