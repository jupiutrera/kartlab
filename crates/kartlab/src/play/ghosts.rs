//! A race between versions of an AI, for the viewer and the videos: all of them on the same
//! grid and each one a ghost to the others. Laps and places are those of a race of the player:
//! from line to line, whatever the slot each one started from.

use kart_core::kart::DT;

use super::drivers::{Event, PolicyDriver};
use super::standings::{Entrant, classify, grid_slot};

#[derive(Default)]
pub struct GhostRace {
    pub drivers: Vec<PolicyDriver>,
    /// How the race goes for each driver.
    entrants: Vec<Entrant>,
    /// Steps since the start.
    steps: u32,
}

impl GhostRace {
    /// Put the drivers on the grid: the last one on pole and the first one, which is the best,
    /// at the back, so that it has to overtake the rest.
    pub fn new(mut drivers: Vec<PolicyDriver>, laps: u32) -> Self {
        for (slot, driver) in drivers.iter_mut().rev().enumerate() {
            let (s, lateral) = grid_slot(slot);
            driver.place(s, lateral);
        }
        let enter = |driver: &PolicyDriver| {
            let length = driver.racer().track.length;
            let mut entrant =
                Entrant::new(driver.version.label(), driver.ramp, false, length, laps);
            entrant.distance = driver.race_distance();
            entrant
        };
        Self {
            entrants: drivers.iter().map(enter).collect(),
            drivers,
            steps: 0,
        }
    }

    /// Race time (s).
    pub fn time(&self) -> f64 {
        f64::from(self.steps) * DT
    }

    /// Advance everybody one physics step.
    pub fn step(&mut self) {
        self.steps += 1;
        let t = self.time();
        for (driver, entrant) in self.drivers.iter_mut().zip(&mut self.entrants) {
            if driver.step() == Some(Event::Restart) {
                // Stuck, it is back at the line: it starts again the lap it was on.
                driver.origin = -entrant.length * f64::from(entrant.laps_done());
            }
            entrant.update(driver.race_distance(), t);
        }
    }

    pub fn entrant(&self, index: usize) -> &Entrant {
        &self.entrants[index]
    }

    /// Whether the winner is already known.
    pub fn is_won(&self) -> bool {
        self.entrants.iter().any(Entrant::finished)
    }

    /// The drivers from the first to the last.
    pub fn order(&self) -> Vec<usize> {
        classify(&self.entrants)
    }

    /// The lap a driver is on, from 1, up to the last one.
    pub fn lap(&self, index: usize) -> u32 {
        let entrant = &self.entrants[index];
        (entrant.laps_done() + 1).min(entrant.laps)
    }
}
