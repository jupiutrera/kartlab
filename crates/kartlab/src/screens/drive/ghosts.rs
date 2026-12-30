//! The other laps on the track: the record of the player, those of the AI and the karts of a
//! duel.

use kart_core::kart::KartState;
use kart_core::timetrial::GHOST_HOLD;
use kart_core::track::Track;
use kart_render::visual::KartVisual;

use super::DriveScreen;
use super::mode::Mode;
use crate::play::practice::Moment;

/// The record's ghost is blue, or orange if the player picked blue.
const GHOST_RAMP: usize = 1;
/// The ghost of the AI is teal, or pink if the player picked teal.
const RIVAL_RAMPS: [usize; 2] = [3, 4];
/// No tag on a ghost closer than this to the player (m).
const LABEL_MIN_GAP: f64 = 5.0;

/// The ghost of a recorded lap.
#[derive(Default)]
pub(super) struct Ghost {
    /// Where on the centerline it was: the road goes over itself on a bridge.
    hint: Option<usize>,
    /// As the last frame drew it.
    pub visual: Option<KartVisual>,
}

/// What there is around the ghosts.
pub(super) struct Around<'a> {
    pub track: &'a Track,
    pub player: &'a KartState,
    /// How long after the last step the frame is (s).
    pub ahead: f64,
}

impl Ghost {
    /// Put it where that lap was then: nowhere before its start, nor a while after its end.
    pub fn follow(&mut self, around: &Around, moment: Option<Moment>, name: &str, ramp: usize) {
        let state = moment.and_then(|(lap, time)| {
            let time = time + around.ahead;
            let on_track = (0.0..=lap.lap_time + GHOST_HOLD).contains(&time);
            on_track.then(|| {
                let (x, y, heading) = lap.pose_at(time);
                KartState::at(x, y, heading)
            })
        });
        self.visual = state.map(|state| {
            let player = around.player;
            // On top of the player the tag only gets in the way.
            let near = (state.x - player.x).hypot(state.y - player.y) < LABEL_MIN_GAP;
            KartVisual {
                kart: state,
                ramp,
                label: (!near).then(|| name.to_owned()),
                ghost: true,
                ground: ground(around.track, &state, &mut self.hint),
                ..KartVisual::default()
            }
        });
    }
}

/// Height of the road under a ghost: on a bridge it follows its own branch.
fn ground(track: &Track, ghost: &KartState, hint: &mut Option<usize>) -> f64 {
    if track.levels.is_none() {
        return 0.0;
    }
    let position = track.locate_following(ghost.x, ghost.y, *hint);
    *hint = Some(position.index);
    if position.lateral.abs() > track.half_width {
        return 0.0; // on the grass beside a ramp
    }
    track.height_at(position.s)
}

impl DriveScreen {
    /// Put each ghost where it is at this moment.
    pub(super) fn update_ghosts(&mut self) {
        let around = Around {
            track: &self.options.track,
            player: &self.racer.kart,
            ahead: self.ahead,
        };
        let mine = self.options.kart_ramp;
        let time = self.racer.lap_time();
        // The lap of the player, and that of the AI.
        let (name, lap, ai) = match &mut self.mode {
            Mode::Free => ("", None, None),
            Mode::Clock(clock) => {
                let record = clock.trial.record.as_ref();
                // Lap against lap: its first one starts from standstill too.
                let ai = self
                    .rival
                    .as_ref()
                    .map(|laps| laps.after(self.racer.laps()));
                (
                    "Fantasma",
                    record.map(|lap| (lap, time)),
                    ai.map(|lap| (lap, time)),
                )
            }
            Mode::Practice(practice) => (
                "Tu vuelta",
                Some(practice.my_ghost()),
                Some(practice.ai_ghost()),
            ),
            Mode::Duel(race) => {
                race.place(&around, &self.racer, mine, &mut self.rival_ghost);
                if let Some(game) = &mut self.game {
                    race.mark_wrecks(game, &self.racer, mine);
                }
                return;
            }
        };
        let ramp = if mine == GHOST_RAMP { 0 } else { GHOST_RAMP };
        let lap = lap.filter(|_| self.show_ghost);
        self.ghost.follow(&around, lap, name, ramp);
        let ramp = RIVAL_RAMPS[usize::from(mine == RIVAL_RAMPS[0])];
        let ai = ai.filter(|_| self.show_rival);
        self.rival_ghost.follow(&around, ai, "IA", ramp);
    }
}
