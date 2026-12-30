//! What a game driven by hand starts with.

use std::sync::Arc;

use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kart_train::run::RunPaths;

use crate::play::keys::Keys;
use crate::play::settings::Settings;
use crate::play::tips::Learned;

/// The keys of the game change some of them while it goes on: the view, the camera, the light,
/// the autopilot and the circuit.
#[derive(Clone, Debug)]
pub struct DriveOptions {
    pub track: Arc<Track>,
    /// Arc position and lateral offset where every restart puts the kart, on this track only.
    pub start: (f64, f64),
    pub kart_ramp: usize,
    /// Against the clock from the start: the record, its ghost and laps that count.
    pub time_trial: bool,
    /// The time trial is a countdown and a fixed number of laps, not endless laps.
    pub race_format: bool,
    pub autopilot: bool,
    /// The view from above instead of the 3D one.
    pub from_above: bool,
    pub camera: CameraKind,
    pub variant: Variant,
    /// The run of the AI to beat against the clock; `None` is the best one there is.
    pub rival: Option<RunPaths>,
    /// How many times faster than the clock on the wall everything goes, for a player.
    pub tempo: f64,
    /// A blow shakes the camera.
    pub shakes: bool,
    /// What the player drives with, besides the arrows and Space.
    pub keys: Keys,
    /// What there is no need to tell the player.
    pub tips_done: Learned,
    /// The menu opened this, and can open it again on another circuit.
    pub from_menu: bool,
}

impl DriveOptions {
    pub fn new(track: Arc<Track>) -> Self {
        Self {
            track,
            start: (0.0, 0.0),
            kart_ramp: 0,
            time_trial: false,
            race_format: true,
            autopilot: false,
            from_above: false,
            camera: CameraKind::Chase,
            variant: Variant::Day,
            rival: None,
            tempo: 1.0,
            shakes: true,
            keys: Keys::default(),
            tips_done: Learned::ALL,
            from_menu: false,
        }
    }

    /// With all that the player has chosen in the settings.
    pub fn of_player(track: Arc<Track>, settings: &Settings) -> Self {
        Self {
            kart_ramp: settings.kart_ramp,
            camera: settings.camera_kind().unwrap_or(CameraKind::Chase),
            variant: settings.light,
            tempo: settings.tempo.factor(),
            shakes: settings.shake,
            keys: settings.keys,
            tips_done: settings.tips_done,
            ..Self::new(track)
        }
    }

    /// Take what the player has changed in the settings, and only that: the rest may come from
    /// the command line. The colour of the kart is for the next game.
    pub fn take_changes(&mut self, before: &Settings, now: &Settings) {
        if now.light != before.light {
            self.variant = now.light;
        }
        if now.camera != before.camera {
            self.camera = now.camera_kind().unwrap_or(CameraKind::Chase);
        }
        if now.tempo != before.tempo {
            self.tempo = now.tempo.factor();
        }
        if now.shake != before.shake {
            self.shakes = now.shake;
        }
        if now.keys != before.keys {
            self.keys = now.keys;
        }
        if now.tips_done != before.tips_done {
            self.tips_done = now.tips_done;
        }
    }
}

#[cfg(test)]
mod tests {
    use kart_core::tracksets::showcase_track;

    use super::*;
    use crate::app::Key;
    use crate::play::keys::Action;
    use crate::play::settings::Tempo;

    fn harbor() -> Arc<Track> {
        showcase_track("harbor").expect("it comes with the game")
    }

    /// Settings where nothing is what a game has without them.
    fn chosen() -> Settings {
        let mut settings = Settings {
            light: Variant::Night,
            camera: "broadcast".to_owned(),
            tempo: Tempo::Fastest,
            shake: false,
            kart_ramp: 5,
            ..Settings::default()
        };
        let free = settings.keys.assign(Action::Drift, Key::Char('z'));
        free.expect("nothing else uses that key");
        settings
    }

    #[test]
    fn a_game_takes_all_that_the_player_has_chosen() {
        let settings = chosen();
        let options = DriveOptions::of_player(harbor(), &settings);
        assert_eq!(options.variant, Variant::Night);
        assert_eq!(options.camera, CameraKind::Broadcast);
        assert_eq!(options.tempo, 1.5);
        assert!(!options.shakes);
        assert_eq!(options.kart_ramp, 5);
        assert_eq!(options.keys, settings.keys);
        assert_eq!(options.tips_done, Learned::default());
    }

    #[test]
    fn only_what_changes_in_the_settings_changes_in_the_game() {
        // The light and the camera of the command line are not those of the settings.
        let mut options = DriveOptions {
            variant: Variant::Sunset,
            camera: CameraKind::Top,
            ..DriveOptions::new(harbor())
        };
        let before = Settings::default();
        let still = Settings {
            shake: false,
            ..before.clone()
        };
        options.take_changes(&before, &still);
        assert!(!options.shakes);
        assert_eq!(
            (options.variant, options.camera),
            (Variant::Sunset, CameraKind::Top)
        );

        let now = chosen();
        options.take_changes(&before, &now);
        assert_eq!(
            (options.variant, options.camera),
            (Variant::Night, CameraKind::Broadcast)
        );
        assert_eq!((options.tempo, options.keys), (1.5, now.keys));
        assert_eq!(options.kart_ramp, 0, "that is for the next game");
    }
}
