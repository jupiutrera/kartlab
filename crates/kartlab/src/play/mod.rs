//! What happens in the game, without any drawing: settings, policies at the wheel, race rules
//! and trainings started from the menu.

pub mod choices;
pub mod drivers;
pub mod runs;
pub mod session;
pub mod settings;
pub mod standings;
pub mod training;
pub mod versions;

/// A lap time as `1:23,45` (Spanish decimal comma); `-:--,--` when there is none.
pub fn format_time(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else {
        return "-:--,--".into();
    };
    let minutes = (seconds / 60.0).floor();
    format!("{minutes}:{:05.2}", seconds - 60.0 * minutes).replace('.', ",")
}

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
