//! What the player is doing on the track. A mode has all that only makes sense while it goes on,
//! so that nothing of it is left when the player changes to another.

use super::clock::Clock;
use super::duel::DuelRace;
use crate::panels::choices::Choices;
use crate::play::practice::Practice;
use crate::play::session::{State, TrialSession};

pub(super) enum Mode {
    /// Driving around, with nothing at stake.
    Free,
    Clock(Box<Clock>),
    /// Against an AI that learns the circuit at the same time.
    Duel(Box<DuelRace>),
    /// One stretch of the circuit again and again.
    Practice(Box<Practice>),
}

impl Mode {
    /// As the panels call it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Free => "Conducción libre",
            Self::Clock(_) => "Contrarreloj",
            Self::Duel(_) => "Duelo",
            Self::Practice(_) => "Entrenar un tramo",
        }
    }

    /// A record, the lives of a duel or the time of an attempt depend on what the player does.
    pub fn at_stake(&self) -> bool {
        !matches!(self, Self::Free)
    }

    pub fn clock(&self) -> Option<&Clock> {
        match self {
            Self::Clock(clock) => Some(clock),
            _ => None,
        }
    }

    pub fn duel(&self) -> Option<&DuelRace> {
        match self {
            Self::Duel(race) => Some(race),
            _ => None,
        }
    }

    pub fn practice(&self) -> Option<&Practice> {
        match self {
            Self::Practice(practice) => Some(practice),
            _ => None,
        }
    }

    pub fn round(&self) -> Option<&Round> {
        match self {
            Self::Clock(clock) => clock.round.as_ref(),
            Self::Duel(race) => Some(&race.round),
            Self::Free | Self::Practice(_) => None,
        }
    }

    pub fn round_mut(&mut self) -> Option<&mut Round> {
        match self {
            Self::Clock(clock) => clock.round.as_mut(),
            Self::Duel(race) => Some(&mut race.round),
            Self::Free | Self::Practice(_) => None,
        }
    }

    /// The last lap is over, and there is nothing left to drive.
    pub fn finished(&self) -> bool {
        self.round().is_some_and(Round::finished)
    }
}

/// A countdown, the laps and the results.
pub(super) struct Round {
    pub session: TrialSession,
    /// The buttons under the results, once they are up.
    pub ending: Option<Choices>,
}

impl Round {
    pub fn new(laps: u32) -> Self {
        Self {
            session: TrialSession::new(laps),
            ending: None,
        }
    }

    pub fn finished(&self) -> bool {
        self.session.state() == State::Finished
    }
}
