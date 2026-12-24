//! What the menu can open and the pages each thing goes through before it starts.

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

/// The submenus of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Play,
    Ai,
}

impl Group {
    pub const ALL: [Self; 2] = [Self::Play, Self::Ai];

    pub fn key(self) -> &'static str {
        match self {
            Self::Play => "jugar",
            Self::Ai => "ia",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Play => "Jugar",
            Self::Ai => "La IA",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Play => "Duelo, carrera, contrarreloj o libre",
            Self::Ai => "Mírala conducir o entrénala",
        }
    }
}

#[derive(Debug)]
pub struct Entry {
    /// What `--open` takes.
    pub key: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// The submenu it is in; `None`: the main list.
    pub group: Option<Group>,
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
    group: Option<Group>,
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

impl Entry {
    /// The name without what comes after the colon: "Duelo".
    pub fn short(&self) -> &'static str {
        self.label.split(':').next().unwrap_or(self.label)
    }
}

const PLAY: Option<Group> = Some(Group::Play);
const AI: Option<Group> = Some(Group::Ai);

pub const ENTRIES: [Entry; 12] = [
    entry(
        "duelo",
        "Duelo: la IA aprende",
        "Empieza sin saber y mejora en cada vuelta",
        PLAY,
        &[Step::LearnTrack],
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
            &[Step::Track, Step::Race],
            Some(Launch::Versus),
        )
    },
    entry(
        "contrarreloj",
        "Contrarreloj",
        "3 vueltas contra tu fantasma",
        PLAY,
        &[Step::Track],
        Some(Launch::TimeTrial),
    ),
    entry(
        "conduccion",
        "Conducción libre",
        "Da vueltas sin cuenta atrás",
        PLAY,
        &[Step::Track],
        Some(Launch::FreeDrive),
    ),
    entry(
        "kart",
        "Kart",
        "El color de tu kart",
        PLAY,
        &[Step::Kart],
        None,
    ),
    of_the_ai(entry(
        "ver",
        "Ver a la IA",
        "Mira conducir a una versión de la IA",
        AI,
        &[Step::Track],
        Some(Launch::Watch),
    )),
    of_the_ai(entry(
        "carrera-versiones",
        "Carrera de versiones",
        "Las versiones corren juntas",
        AI,
        &[Step::Track],
        Some(Launch::Race),
    )),
    of_the_ai(entry(
        "progresion",
        "Progresión",
        "Desde sin entrenar hasta la última",
        AI,
        &[Step::Track],
        Some(Launch::Progression),
    )),
    entry(
        "entrenar",
        "Entrenar a la IA",
        "Lanza y mira un entrenamiento",
        AI,
        &[Step::Train, Step::LearnTrack],
        Some(Launch::Learn),
    ),
    entry(
        "editor",
        "Circuitos",
        "Dibuja circuitos con el ratón",
        None,
        &[Step::EditTrack],
        Some(Launch::Editor),
    ),
    entry(
        "opciones",
        "Opciones",
        "Juego, pantalla, sonido, teclas e IA",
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
            track: String::new(),
            against: None,
        }
    }
}
