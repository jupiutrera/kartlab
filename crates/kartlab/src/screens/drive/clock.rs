//! Against the clock: the record and its ghost, the medals that the laps of the AI set and the
//! goals of the circuit.

use std::sync::Arc;

use kart_core::drift::DriftState;
use kart_core::kart::DT;
use kart_core::race::Racer;
use kart_core::timetrial::{LapEvent, Record, RecordStore, TimeTrial};
use kart_core::track::Track;
use kart_render::hud::{Goal, TrialHud, format_delta};
use kart_render::ui::{self, fmt_clock};

use super::mode::Round;
use crate::panels::widgets::medal_ink;
use crate::paths::Paths;
use crate::play::Banner;
use crate::play::goals::{self, Goals};
use crate::play::practice::BestLap;
use crate::play::rival::{self, Medal, RIVAL_LAPS, RivalLaps, Stretch, compare, losses};
use crate::play::session::{Row, State, TRIAL_LAPS};
use crate::sound::Cue;

/// The laps of the AI are of the track, not of this: whoever asks something that depends on them
/// brings them, or `None` if it cannot drive it.
pub(super) struct Clock {
    pub trial: TimeTrial,
    /// What there is to do on this circuit besides a fast lap.
    goals: Option<Goals>,
    /// `None` if the laps never end.
    pub round: Option<Round>,
    /// The laps since the start: the last one, and the best of them.
    last: Option<Record>,
    best: Option<BestLap>,
    /// The medal just won, and the step it was won on.
    medal: Option<(Medal, u64)>,
}

/// The medal of a lap time.
fn medal_of(lap: Option<f64>, ai: Option<&RivalLaps>) -> Option<Medal> {
    Medal::of(lap?, ai?.best().lap_time)
}

/// The AI does the turbos of the goal on this circuit, so the player can too.
fn offers_turbos(ai: Option<&RivalLaps>) -> bool {
    ai.is_some_and(|laps| laps.turbos >= goals::TURBOS)
}

impl Clock {
    /// Without `paths` there are no goals either.
    pub fn new(track: &Arc<Track>, store: &RecordStore, paths: Option<&Paths>) -> Self {
        Self {
            trial: TimeTrial::new(track.clone(), store.clone()),
            goals: paths.map(|paths| Goals::new(paths, track)),
            round: None,
            last: None,
            best: None,
            medal: None,
        }
    }

    /// The kart is back at the start. With `race_format` there is a countdown and an end.
    pub fn restart(&mut self, racer: &Racer, by_hand: bool, race_format: bool) {
        self.trial.begin(racer, by_hand);
        if let Some(goals) = &mut self.goals {
            goals.begin();
        }
        self.round = race_format.then(|| Round::new(TRIAL_LAPS));
        (self.last, self.best, self.medal) = (None, None, None);
    }

    /// The time of the record (s).
    fn record(&self) -> Option<f64> {
        self.trial.record.as_ref().map(|record| record.lap_time)
    }

    /// What to say when it starts. `asked` is whether an AI has been looked for.
    pub fn greeting(&self, ai: Option<&RivalLaps>, asked: bool) -> String {
        match (&self.trial.problem, self.record()) {
            (Some(problem), _) => problem.clone(),
            _ if asked && ai.is_none() => "La IA aún no sabe este circuito".to_owned(),
            (None, None) => "Sin récord en este circuito".to_owned(),
            (None, record) => format!("Récord {}", fmt_clock(record)),
        }
    }

    /// Account for one step, with the lap that the recorder has if it ends one. What to say and
    /// to play then.
    pub fn follow(
        &mut self,
        racer: &Racer,
        by_hand: bool,
        lap: Option<Record>,
        steps: u64,
        ai: Option<&RivalLaps>,
    ) -> Option<(String, Cue)> {
        let event = self.trial.update(racer, by_hand)?;
        let before = std::mem::replace(&mut self.last, lap.clone());
        let best = self.best.as_ref().map(|best| best.lap.lap_time);
        if event.valid
            && best.is_none_or(|best| event.lap_time < best)
            && let Some(lap) = lap
        {
            self.best = Some(BestLap { lap, before });
        }
        let medal = medal_of(event.record.then_some(event.lap_time), ai);
        let won = medal.filter(|_| medal > medal_of(event.previous, ai));
        self.medal = won.map(|medal| (medal, steps));
        let goals = self.goals.as_mut();
        let clean = goals.is_some_and(|goals| goals.on_lap(event.valid));
        let mut text = announcement(&event);
        if clean {
            text.push_str(", sin hierba");
        }
        let mut cue = if event.record || clean {
            Cue::Record
        } else {
            Cue::Lap
        };
        if let Some(round) = &mut self.round {
            let session = &mut round.session;
            session.on_lap(event.lap_time, event.record, event.valid);
            cue = match session.banner {
                _ if won.is_some() || clean => Cue::Record,
                Some((Banner::Finish, _)) if session.state() == State::Finished => Cue::Finish,
                Some((Banner::LastLap, _)) => Cue::LastLap,
                _ => cue,
            };
        }
        Some((text, cue))
    }

    /// Follow what a step driven by hand does for the goals of the circuit. What to say about it,
    /// and what to play if one has just been done.
    pub fn follow_goals(
        &mut self,
        racer: &Racer,
        before: &DriftState,
        after: &DriftState,
        ai: Option<&RivalLaps>,
    ) -> Option<(String, Option<Cue>)> {
        let goals = self.goals.as_mut()?;
        let open = !goals.done.turbos;
        let count = goals.follow(racer, before, after)?;
        // Said while there is something to do, and where it can be done.
        if open && goals.done.turbos {
            let text = "Objetivo: tres turbos en una vuelta".to_owned();
            Some((text, Some(Cue::Record)))
        } else if open && offers_turbos(ai) {
            Some((
                format!("Turbos amarillos: {count} de {}", goals::TURBOS),
                None,
            ))
        } else {
            None
        }
    }

    /// The goals of the circuit, with the gold that comes with the record.
    pub fn goals(&self, ai: Option<&RivalLaps>) -> Vec<goals::Goal> {
        let Some(goals) = &self.goals else {
            return Vec::new();
        };
        let gold = ai.map(|_| medal_of(self.record(), ai) == Some(Medal::Gold));
        goals.done.list(gold, offers_turbos(ai))
    }

    /// The medal just won, and how long ago (s).
    pub fn medal(&self, steps: u64) -> Option<(Medal, f64)> {
        let (medal, won) = self.medal?;
        Some((medal, (steps - won) as f64 * DT))
    }

    /// What the panel of the lap says.
    pub fn hud(&self, ai: Option<&RivalLaps>) -> TrialHud {
        let record = self.record();
        let goal = ai.map(|laps| {
            let ai = laps.best().lap_time;
            Medal::next(record, ai).map_or(
                Goal {
                    name: "ORO CONSEGUIDO",
                    time: None,
                    ink: medal_ink(Medal::Gold),
                },
                |medal| Goal {
                    name: medal.name(),
                    time: Some(medal.target(ai)),
                    ink: medal_ink(medal),
                },
            )
        });
        TrialHud {
            laps: self.round.as_ref().map(|round| round.session.laps.into()),
            record,
            delta: self.trial.delta,
            goal,
        }
    }

    /// The best lap and the one of the AI to compare it with: the first lap of both starts from
    /// standstill.
    pub fn matching_laps<'a>(
        &'a self,
        ai: Option<&'a RivalLaps>,
    ) -> Option<(&'a BestLap, &'a Record)> {
        let best = self.best.as_ref()?;
        let laps = best.before.as_ref().map_or(0, |_| RIVAL_LAPS);
        Some((best, ai?.after(laps)))
    }

    /// Where the best lap loses time, the worst first.
    fn losses(&self, ai: Option<&RivalLaps>) -> Vec<Stretch> {
        self.matching_laps(ai).map_or(Vec::new(), |(best, ai)| {
            losses(&compare(&best.lap, ai, self.trial.track.length))
        })
    }

    /// The rows of the results with their colours. `asked` as in [`Self::greeting`].
    pub fn result_rows(&self, ai: Option<&RivalLaps>, asked: bool) -> Vec<(String, u8)> {
        let Some(round) = &self.round else {
            return Vec::new();
        };
        let record = self.record();
        let mut rows: Vec<(String, u8)> = round
            .session
            .result_lines(record)
            .into_iter()
            .map(|(text, row)| {
                let ink = match row {
                    Row::Best | Row::Record => ui::YELLOW,
                    Row::Dim => ui::STONE_LIGHT,
                    Row::Lap | Row::Total => ui::TEXT,
                };
                (text, ink)
            })
            .collect();
        if let Some(laps) = ai {
            // With the other times, before what is said about them.
            let times = [
                ("Total IA", laps.total()),
                ("Mejor IA", laps.best().lap_time),
            ];
            let at = rows.len() - 1;
            rows.splice(
                at..at,
                times.map(|(name, time)| {
                    let time = fmt_clock(Some(time));
                    (format!("{name}  {time}"), ui::TEXT)
                }),
            );
            match medal_of(record, ai) {
                Some(Medal::Gold) => {} // it is among the goals
                Some(medal) => {
                    rows.push((format!("Medalla: {}", medal.name()), medal_ink(medal)));
                }
                None => rows.push(("Sin medalla".to_owned(), ui::STONE_LIGHT)),
            }
            if let Some(worst) = self.losses(ai).first() {
                let lost = ui::fmt_decimal(worst.lost, 2);
                let text = format!("La IA te saca {lost} s en tu peor tramo");
                rows.push((text, ui::TEXT));
            }
        } else if asked && let Some(advice) = rival::advice(&self.trial.track) {
            rows.push((advice.to_owned(), ui::STONE_LIGHT));
        }
        rows
    }
}

/// What to say when a lap ends.
fn announcement(event: &LapEvent) -> String {
    let lap = fmt_clock(Some(event.lap_time));
    let gap = event.previous.map_or(String::new(), |previous| {
        format!(" ({})", format_delta(event.lap_time - previous))
    });
    if event.record {
        let mut text = match event.previous {
            None => format!("Primer récord {lap}"),
            Some(_) => format!("Nuevo récord {lap}{gap}"),
        };
        if !event.saved {
            text.push_str(", sin guardar");
        }
        text
    } else if !event.valid {
        format!("Vuelta {lap} (no cuenta)")
    } else {
        format!("Vuelta {lap}{gap}")
    }
}
