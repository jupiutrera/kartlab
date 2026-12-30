# KART LAB

A kart game where the AI learns to drive by itself, by trial and error. Train it, watch it improve, race against it and teach it the tracks you draw. All with the look of a 16-bit console, and no graphics card needed. The game itself is in Spanish.

[Versión en español](README.es.md)

![Main menu](docs/img/menu.png)

## Getting started

It runs on Windows and Linux, with nothing to install. Download the package for your system from the [latest release](https://github.com/jupiutrera/kartlab/releases/latest), unpack it in a folder you can write to and open `kartlab`. The first time, Windows warns that it does not know the program, because it is not signed: "More info" → "Run anyway". On Linux you need a distribution from 2024 or later.

### From the code

You need [Rust](https://rustup.rs/): on Windows its installer also asks for the Visual Studio Build Tools (C++); on Debian or Ubuntu, install `libasound2-dev`.

```sh
git clone https://github.com/jupiutrera/kartlab.git
cd kartlab
cargo run --release
```

The first time it takes a minute or two to compile. On Windows you can also open `Jugar.bat`.

The commands on this page are for the code. With the downloaded game, open a terminal in its folder and write `./kartlab` where it says `cargo run --release --`, as in `./kartlab drive --track canyon`.

### Your first game

Everything works right away: the game comes with an AI already trained, «IA de serie». To train your own, in the menu, «La IA» → «Entrenar a la IA» → «Aprender todos los circuitos»; it takes about three minutes. At the end it takes an exam: three laps on each of 20 tracks it has never seen. If it completes at least 18 without leaving the road, yours races; if not, the one that comes with the game still does. In Opciones → «IA» you choose which one to use, whether it passed or not.

The first time you drive, the game tells you what to press to accelerate, drift and get the turbo. Each tip stops showing up once you have done it.

![A tip during the first drift: let go at magenta for more turbo](docs/img/consejos.png)

The menu is short. «Jugar» (play) and «La IA» (the AI) open a submenu; «Circuitos» is the track editor. From the second time on, the first line is «Seguir», which starts your last game again with one Enter.

## Duel: the AI learns while you race

![The duel: on the first lap, the karts that cannot drive yet leave the road at the corner](docs/img/duelo.png)

```sh
cargo run --release -- drive --duel --track harbor
```

The AI starts to learn the track from scratch when you start to race. Nothing is recorded: it is a real training that runs in the background for about twenty seconds.

- **First lap.** You race among karts with minutes of practice. They leave the road at the corners and an X marks the spot. Finishing the lap is enough to beat them.
- **The next ones.** On each lap a faster generation is waiting, with its time and how much it has practised: the first one that completes a lap of Puerto has been at the wheel for 2.8 hours. Beat it and the next one comes.
- **Three lives.** Each lap lost costs one, and the same generation comes again. A tie is yours.
- **The last one** is the best AI you have for that track. If you have not trained any, the one that comes with the game.

On the same track the generations are always the same, so your mark, how many you have beaten, can be compared. It is kept in `pilots/`. Tracks with crossings and the evaluation ones are not allowed.

## A ten-minute tour

1. **Teach it a track.** «La IA» → «Entrenar a la IA» → «Aprender un circuito». The map shows how far each attempt gets, until it completes the lap, with its drifts in orange. It takes a little over a minute.
2. **Race against its ghost.** «Jugar» → «Contrarreloj» on that same track: its best lap sets the gold medal.
3. **Mess with its senses.** «La IA» → «Ver a la IA», open the brain panel with B and press 4: it goes blind on the left.
4. **Let the swarm loose.** «La IA» → «Progresión» and J: 200 karts of four versions leave at once.

## Principles

- **The AI does not see the screen.** It gets 22 numbers: 11 distances to the edges of the track, its speed, its heading, how the drift is going and little else. The drawing is a separate layer that only reads the state of the simulation, and it does not run while training.
- **CPU only.** No CUDA, OpenGL or shaders. It is meant for a modest laptop.
- **All original.** Graphics, lettering, tracks and sound come out of the code. The only outside piece is the colour palette, listed in [docs/assets.md](docs/assets.md) (in Spanish).

## Driving

```sh
cargo run --release -- drive                                    # free driving in Puerto
cargo run --release -- drive --track canyon --variant night     # harbor, canyon, plateau, eval:1-20 or a seed
cargo run --release -- drive --time-trial --track-file tracks/ejemplo.json
```

![Chase view in the Canyon](docs/img/conducir.png)

| Key | Action |
| --- | --- |
| Arrows or WASD* | Steer, accelerate and brake (reverse when stopped) |
| Space or Shift* | Drift: hold it while steering |
| Esc or P | Pause: go on, restart, options, another circuit or leave |
| R | Back to the start line |
| K | Turn the time trial on or off |
| F, I | Ghost of the record and ghost of the AI |
| Tab | Reference autopilot |
| 1, 2, 3 | Fixed tracks: Puerto, Cañón and Meseta |
| E, N | Next evaluation track; random track |
| C, V | Camera; day, sunset or night |
| T, G | View from above; rays the AI sees |
| L | Light mode (30 fps) |
| F3, F9, F11, F12 | Diagnostics; all the sound; full screen; screenshot in `capturas/` |
| H | Help, which stops the game too |

\* WASD and Shift can be changed in **Opciones** → «Teclas». The arrows and Space always work.

In time trials, duels and races, the keys to try things out (Tab, 1, 2, 3, E and N) do nothing: they are right next to the ones that drive. If the window loses the focus, the game pauses by itself. At the end, the buttons under the results race again, go on to the next circuit or go back to the menu.

![The pause menu in a race](docs/img/pausa.png)

**What to look at on the road:**

- The **panels with arrows** stand on the outside of the corners that cannot be taken flat out, and point the way they go.
- On the **map** you are the arrow, and the others are the squares.
- In a race, the **standings** say how many seconds away from you each one is.
- After more than a second going backwards, «Dirección contraria» (wrong way) shows up.

The **Opciones** come in sections: game, screen, sound, keys and AI. «Velocidad» sets the pace of everything: Normal, Rápida (the default, 25% faster) or Muy rápida (50% faster). It is the same simulation with more steps per second, so the game's clock speeds up along with the karts, and records and the AI are valid at all three. «Vibración de cámara» turns off the shake of a blow. «Consejos» (tips) puts them all away or brings them back. Effects («Efectos») and music («Música») each have their own volume.

The **music** is two original tunes, one for the menus and one for racing, which speeds up on the last lap. The game itself plays them: there are no audio files.

### Time trial and medals

![The ghost of the AI ahead, in the time trial](docs/img/contrarreloj-ia.png)

Three laps with a countdown. Your best lap on each track is saved in `records/` and comes back as a blue ghost, with the live gap under the clock, green if you are ahead and orange if you are behind. Only whole laps driven by hand count. If the track or the physics of the kart change, the record is ignored with a notice.

If the AI knows the track, its ghost races beside you, lap against lap: on the first one it starts from a standstill, as you do, and on the other two it drives the best laps it can. The fastest sets the **gold**. Silver is within 5% and bronze within 12%. At the end, «Comparar» (or M) opens a map with the stretches where you win and where you lose.

![Practising the worst stretch, with your own lap and the AI ahead](docs/img/peor-tramo.png)

**Practise your worst stretch.** On that map, Enter takes you to the place where you lose most time, and 2 and 3 to the next two. You go over it again and again: you start already moving, about 3 s before it, against your own lap and the AI, and see the time of each attempt. Two yellow lines mark where it starts and ends. R repeats the attempt and Esc pauses it; from there, «Salir» goes back to the map. The record is never touched.

![Choosing a track: your record, the goals and the time of the AI](docs/img/circuitos.png)

When you choose a track you can see what you already have on each one: your record, the medal, the goals and whether the AI knows it, with its best lap.

**Three goals per track.** Win the gold, drive a lap without touching the grass and get three yellow or magenta turbos in the same lap. Those of the start do not count. They are shown at the end and on the card of the track, and kept apart from the record, in `records/objetivos/`.

### Drift and turbo

![Drift with sparks](docs/img/derrape.png)

Above 36 km/h, steering and off the grass, hold **Shift** or **Space**: the kart slides and turns tighter. Steer in to close the drift and counter-steer to open it. Letting go gives a turbo in proportion to the time drifted, up to 2.4 s. The sparks tell how much you have:

| Sparks | Drifting for | Turbo |
|---|---|---|
| Cyan dots | 0.2 s | short |
| Yellow crosses | 1.2 s | medium |
| Magenta stars | 2.4 s | the longest: it grows no more |

A ring and a tick, higher each time, announce every level. The flame, the trail and the km/h keep the colour while the push lasts. Touching the grass loses it all, in grey smoke.

**Turbo at the start.** In time trials, duels and races, step on the throttle just before «¡YA!» (go) and you leave with a turbo. The closer, the better: cyan in the last 0.8 s, yellow in the last 0.45 and magenta in the last 0.2. The colour shows on the wheels as soon as you press. Too soon, you win and lose nothing, and you can let go and try again.

![A start with the biggest turbo](docs/img/turbo-de-salida.png)

The AI has the same drift button and learns to use it on its own: long drifts in the corners and short ones, one after another, on the straights.

## The AI

### Teach it a track

![The AI learning Bahía del Faro](docs/img/aprender.png)

```sh
cargo run --release -- learn tracks/ejemplo.json
```

It learns from scratch, in a little over a minute. First it practises on random tracks, because an AI that only sees one never learns to drift, and then it concentrates on yours. Each attempt on your track is drawn as it is saved: red at first, white at the end, and an X where it left the road. The best lap shows its drifts in orange. It is also in the menu and in the editor (F6). What it learns is kept in `pilots/`. In the time trial your rival is the faster of this specialist and the usual AI; in the races, the specialist comes in when the usual one does not know the track. Tracks with crossings and the evaluation ones are not allowed.

### Train it for any track

```sh
cargo run --release -- train configs/random_tracks.yaml   # a new random track in every attempt
cargo run --release -- live                               # watch it while it trains, in another terminal
cargo run --release -- evaluate                           # 3 laps on the 20 evaluation tracks
```

It is 12 million steps: 2 minutes and 45 seconds on a laptop with an i5-1135G7. The resulting model completes three laps without leaving the road on all 20 evaluation tracks, which it never sees while training, and spends 90% of the time drifting. Three other seeds got 20, 20 and 19 out of 20. A lap takes it 36.2 s; the previous AI, which did not drift, took 37.9 s. The data are in [docs/experimentos.md](docs/experimentos.md) (in Spanish).

Each training creates `runs/<date>_<name>/` with the configuration, the commit, the versions saved along the way, the metrics as CSV and the best model. It runs at low priority, so you can play meanwhile.

The algorithm is PPO, written in this project (`crates/kart-train`):

- **What it gets:** 11 distance rays in a 180° fan, speed, angle to the track, its last action, the actual position of the wheel, the sideways speed and the state of the drift and the turbo.
- **What it decides:** steering, throttle or brake and the drift button, about 15 times per second.
- **What it is rewarded for:** the metres driven along the track (going back takes them away), less those it would drive in that time at 50 km/h: going slowly does not pay. It loses a little for jerky steering and more for leaving the road, which ends the attempt.

### Watch it drive

```sh
cargo run --release -- viewer                             # title and every mode
cargo run --release -- viewer --mode race --track canyon  # straight to a race of versions
```

| Mode | What it shows |
| --- | --- |
| Ver a la IA (watch) | One version at the wheel, with its reward curve and a bar to change version |
| Carrera de versiones (race) | Up to seven versions at once, from the one that knows nothing to the last one |
| Progresión (progression) | From untrained to the last version, one after another. With J, the swarm |
| Carrera contra la IA (vsai) | You against up to three AI karts; choose difficulty, laps and collisions |

![Race against three AI karts](docs/img/carrera-vs-ia.png)

![Race of versions](docs/img/carrera.png)

| Key | Action |
| --- | --- |
| M | Change mode |
| ← →, Page Up, Page Down, Home, End, wheel | Change version, or kart in the race |
| B | Brain panel |
| 4, 5, 6, 7 | With the panel open in watch mode: blind on the left, blind on the right, noise and slow reflexes |
| 0 | Remove the sabotage |
| J | Swarm (in the progression) |
| S | Slow motion |
| P or Space | Pause |
| R, 1, 2, 3, E, N, C, V, G, L, F3, F9, F11, F12, H | As when driving |
| Esc | Back |

The race against the AI is driven, drifted and paused with the same keys as everything else.

### Brain panel

![Brain panel with the AI blind on the left](docs/img/sabotaje.png)

It shows what the network gets and decides at each moment: the 11 rays, the wheel, the throttle, the brake and **V(s)**, the reward it expects from there on, over the last 10 seconds. The ray that moves the wheel the most is white, with the label «Mira» (looks at). At the bottom, DER is the turbo earned so far in the drift. When you sabotage it, the blinded rays turn grey and you can see V(s) fall.

### Swarm

![200 karts of four versions](docs/img/enjambre.png)

Four versions with 50 karts each. Those that cannot drive drop out along the way; an X marks where.

## Your own tracks

```sh
cargo run --release -- editor tracks/ejemplo.json   # edit one (--new to start from nothing)
cargo run --release -- track validate tracks/ejemplo.json
cargo run --release -- track export --showcase canyon --out tracks/my-canyon.json
```

![Track editor, with an X where the AI leaves the road](docs/img/editor.png)

You draw with the mouse and it is checked as you go. The panel says whether the track is valid and, if not, what fails and where; click the message to go there.

As soon as you let go of a corner, the AI tries the track. The panel gives its lap time or, if it does not finish, says that it leaves the road, and an X marks where.

A track with problems can be saved too, as a draft, in `tracks/borradores/`. The game goes on using the last one you saved without problems. When you open it again you go on from the draft, and Ctrl + Z takes you back to the saved track. Once it has no problems, save it again: it becomes the track and the draft is gone.

| Gesture or key | What it does |
| --- | --- |
| Drag a corner | Moves it (with Ctrl, in steps of 5 m) |
| Click an edge | Adds a corner |
| Right click or Delete | Removes the corner or the crossing |
| Wheel over a corner | Changes its radius: ±2 m (with Shift, ±10 m) |
| Wheel elsewhere, +, -, F | Zoom and fit |
| Middle button, or Space and drag | Moves the view |
| Arrows | Move the chosen corner 1 m (with Shift, 10 m) |
| Page Up, Page Down | Width ±1 m |
| D, Shift + D | Changes the scenery |
| C | Turns the point where the road cuts itself into a crossing |
| Click an X | Chooses a crossing |
| B, O | On the chosen crossing: level or bridge, and which road goes over |
| Drag the start line | Moves it, only if there are crossings; if not, it goes by itself on the straightest stretch |
| F2 | Changes the name |
| Ctrl + Z, Ctrl + Y | Undo and redo |
| Ctrl + S, Ctrl + Shift + S | Save and save as, in `tracks/`; with problems, as a draft |
| F5 or T | Drive the track |
| F6 | Have the AI learn it |
| H, Esc | Help; leave (twice if there are unsaved changes) |

The file is JSON with the corners in metres, in driving order: `[x, y, radius]`.

```json
{
  "format": 1,
  "name": "Bahía del Faro",
  "width": 12,
  "decoration_seed": 7,
  "corners": [[0, 0, 40], [320, -10, 30], [400, 100, 25], [330, 190, 16]]
}
```

The validator asks for a length between 400 and 2,500 m, a width between 8 and 20 m, bends of at least 14 m of radius and 8 m of grass between stretches that are not neighbours. The AI never gets a track that has not been validated.

### Crossings and bridges

![Editor with a bridge](docs/img/editor-cruces.png)

Format 2 adds `crossings`, the points where the road crosses itself, `start`, the start line, and `bridge` if one of the crossings is a bridge. There is an example of each: `tracks/ocho.json`, on the level, and `tracks/ocho_puente.json`, with a bridge. Turning at a crossing to skip half the track does not count: a lap has to go through the whole layout.

![Level crossing of Lazo del Molino](docs/img/circuito-ocho.png)

![A bridge in Lazo del Molino](docs/img/puente.png)

## Videos

```sh
cargo run --release -- video progression --out videos/progression.mp4   # from knowing nothing to the last version
cargo run --release -- video race --track canyon --laps 2
cargo run --release -- video demo --track eval:3
```

Always 1920×1080 at 60 fps, without sound. You need [ffmpeg](https://ffmpeg.org/) in the PATH. The same training and the same track always give the same video.

## Inside

| Folder | Contents |
| --- | --- |
| `crates/kart-core` | The simulation: physics, tracks, rays, records and learning environment. It draws nothing |
| `crates/kart-train` | PPO, trainings, models and evaluation |
| `crates/kart-render` | The drawing at 320×180: ground, sky, karts, interface and lettering |
| `crates/kartlab` | The program: window, menu, screens, editor, sound and videos |
| `configs/`, `tracks/` | Training configurations and tracks |
| `docs/` | Experiments, origin of the assets and specifications (in Spanish) |

Physics runs in fixed steps of 1/60 s. The world is drawn with a palette of 64 colours and enlarged by a whole number, without smoothing.

```sh
cargo test                                    # tests
cargo clippy --all-targets -- -D warnings     # lints
cargo run --release -- bench                  # simulation steps per second
cargo run --release -- render-bench           # milliseconds of each part of a frame
```

The reference pictures of the tests are in `crates/*/tests/golden/`. If a change in the drawing is on purpose, `KARTLAB_RECORD=1 cargo test` records them again; look at them first and note it in [docs/tests-python-a-rust.md](docs/tests-python-a-rust.md). To check every commit before making it, install [pre-commit](https://pre-commit.com/) and run `pre-commit install`.

### The Python version

The project began in Python, with PyTorch and pygame. That version is in the tag [`python-final`](https://github.com/jupiutrera/kartlab/tree/python-final). Today's tests compare physics, observations, learning and drawing with data recorded with it.

On a laptop with an i5-1135G7:

| | Python | Rust |
| --- | --- | --- |
| Starting up | 1.6 s | 0.06 s |
| Drawing a frame at 1080p | 3 ms | 0.7 ms |
| Simulating, one kart | 6,300 steps/s | 508,000 steps/s |
| Training 1.5 million steps | 8-19 min | 20 s |

Records and settings from then still work. Models (`.zip`) have to be converted once with `scripts/convert_models.py` from that tag.

## License

Code under the [MIT](LICENSE) license. The origin of each asset is in [docs/assets.md](docs/assets.md).
