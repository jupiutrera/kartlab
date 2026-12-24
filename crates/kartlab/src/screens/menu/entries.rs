//! The lines of the menu and the pages each one goes through before it starts.

use std::sync::Arc;

use kart_core::track::Track;
use kart_train::run::RunPaths;

/// A page between the menu and what an entry starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Kart,
    Track,
    /// The circuit to edit, or a new one.
    EditTrack,
    /// Difficulty, rivals, laps and bumps.
    Race,
    Options,
    Train,
    /// The circuit the AI has to learn.
    LearnTrack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Duel,
    Versus,
    TimeTrial,
    FreeDrive,
    Watch,
    Race,
    Progression,
    Editor,
    Learn,
    Quit,
}

#[derive(Debug)]
pub struct Entry {
    /// What `--open` takes.
    pub key: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// The block of the list it belongs to; `None`: the closing lines.
    pub group: Option<&'static str>,
    pub steps: &'static [Step],
    /// `None`: the last step is the place to be in.
    pub launch: Option<Launch>,
    /// Needs a run with a saved version.
    pub needs_run: bool,
    /// The circuit page leaves out the circuits with level crossings.
    pub no_crossings: bool,
}

const fn entry(
    key: &'static str,
    label: &'static str,
    description: &'static str,
    group: Option<&'static str>,
    steps: &'static [Step],
    launch: Option<Launch>,
) -> Entry {
    Entry {
        key,
        label,
        description,
        group,
        steps,
        launch,
        needs_run: false,
        no_crossings: false,
    }
}

const fn of_the_ai(entry: Entry) -> Entry {
    Entry {
        needs_run: true,
        ..entry
    }
}

const PLAY: Option<&str> = Some("JUGAR");
const WATCH: Option<&str> = Some("VER A LA IA");
const CREATE: Option<&str> = Some("CREAR");

pub const ENTRIES: [Entry; 11] = [
    entry(
        "duelo",
        "Duelo: la IA aprende",
        "Empieza sin saber y mejora en cada vuelta",
        PLAY,
        &[Step::Kart, Step::LearnTrack],
        Some(Launch::Duel),
    ),
    Entry {
        needs_run: true,
        no_crossings: true,
        ..entry(
            "carrera",
            "Carrera contra la IA",
            "Corre contra karts de la IA",
            PLAY,
            &[Step::Kart, Step::Track, Step::Race],
            Some(Launch::Versus),
        )
    },
    entry(
        "contrarreloj",
        "Contrarreloj",
        "3 vueltas contra tu fantasma",
        PLAY,
        &[Step::Kart, Step::Track],
        Some(Launch::TimeTrial),
    ),
    entry(
        "conduccion",
        "Conducción libre",
        "Da vueltas sin cuenta atrás",
        PLAY,
        &[Step::Kart, Step::Track],
        Some(Launch::FreeDrive),
    ),
    of_the_ai(entry(
        "ver",
        "Ver a la IA",
        "Mira conducir a una versión de la IA",
        WATCH,
        &[Step::Track],
        Some(Launch::Watch),
    )),
    of_the_ai(entry(
        "carrera-versiones",
        "Carrera de versiones",
        "Las versiones corren juntas",
        WATCH,
        &[Step::Track],
        Some(Launch::Race),
    )),
    of_the_ai(entry(
        "progresion",
        "Progresión",
        "Desde sin entrenar hasta la última",
        WATCH,
        &[Step::Track],
        Some(Launch::Progression),
    )),
    entry(
        "entrenar",
        "Entrenar a la IA",
        "Lanza y mira un entrenamiento",
        CREATE,
        &[Step::Train, Step::LearnTrack],
        Some(Launch::Learn),
    ),
    entry(
        "editor",
        "Editor de circuitos",
        "Dibuja circuitos con el ratón",
        CREATE,
        &[Step::EditTrack],
        Some(Launch::Editor),
    ),
    entry(
        "opciones",
        "Opciones",
        "Ventana, luz, cámara e IA",
        None,
        &[Step::Options],
        None,
    ),
    entry(
        "salir",
        "Salir",
        "Cierra KART LAB",
        None,
        &[],
        Some(Launch::Quit),
    ),
];

/// Not in the list: the race that another screen offers, with its own circuit and rival.
pub static AGAINST: Entry = Entry {
    needs_run: true,
    no_crossings: true,
    ..entry(
        "carrera",
        "Carrera contra la IA",
        "",
        PLAY,
        &[Step::Race],
        Some(Launch::Versus),
    )
};

/// Where the player is inside the steps of an entry, and what they have chosen.
#[derive(Clone, Debug)]
pub struct Flow {
    pub entry: &'static Entry,
    pub index: usize,
    pub kart: usize,
    /// The circuit to play, or the file to edit.
    pub track: String,
    /// The rival and the circuit, when they are not the player's to choose.
    pub against: Option<(RunPaths, Arc<Track>)>,
}

impl Flow {
    pub fn new(entry: &'static Entry) -> Self {
        Self {
            entry,
            index: 0,
            kart: 0,
            track: String::new(),
            against: None,
        }
    }
}
