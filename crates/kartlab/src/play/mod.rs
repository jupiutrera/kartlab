//! What happens in the game, without any drawing: settings, policies at the wheel, race rules
//! and trainings started from the menu.

pub mod aitimes;
pub mod choices;
pub mod drivers;
pub mod duel;
pub mod ghosts;
pub mod goals;
pub mod keys;
pub mod launch;
pub mod pilots;
pub mod practice;
pub mod rival;
pub mod runs;
pub mod sabotage;
pub mod session;
pub mod settings;
pub mod standings;
pub mod swarm;
pub mod tips;
pub mod training;
pub mod versions;
pub mod wrongway;

/// The big message across the screen during a race or a time trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Banner {
    LastLap,
    Finish,
    /// In a duel: a generation beaten, a lap lost, and the two ways it ends.
    Beaten,
    Lost,
    Won,
    Over,
}

impl Banner {
    pub fn text(self) -> &'static str {
        match self {
            Self::LastLap => "ÚLTIMA VUELTA",
            Self::Finish => "¡META!",
            Self::Beaten => "¡SUPERADA!",
            Self::Lost => "GANA LA IA",
            Self::Won => "¡HAS GANADO!",
            Self::Over => "TE HA SUPERADO",
        }
    }

    /// Good news for the player.
    pub fn is_good(self) -> bool {
        matches!(self, Self::Finish | Self::Beaten | Self::Won)
    }
}
