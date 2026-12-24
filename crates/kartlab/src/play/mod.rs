//! What happens in the game, without any drawing: settings, policies at the wheel, race rules
//! and trainings started from the menu.

pub mod choices;
pub mod drivers;
pub mod pilots;
pub mod rival;
pub mod runs;
pub mod sabotage;
pub mod session;
pub mod settings;
pub mod standings;
pub mod swarm;
pub mod training;
pub mod versions;

/// The big message across the screen during a race or a time trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Banner {
    LastLap,
    Finish,
}

impl Banner {
    pub fn text(self) -> &'static str {
        match self {
            Self::LastLap => "ÚLTIMA VUELTA",
            Self::Finish => "¡META!",
        }
    }
}
