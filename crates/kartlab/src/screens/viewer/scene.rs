//! What a mode of the viewer is, and what every mode can use.

use std::sync::Arc;

use kart_core::env::EnvConfig;
use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::surface::Surface;
use kart_render::view::GameView;
use kart_render::visual::KartVisual;

use crate::app::Key;
use crate::panels::brain::Side;
use crate::panels::chart::{MetricsReader, RewardChart};
use crate::panels::choices::Choices;
use crate::play::drivers::{PolicyDriver, Version, format_steps};
use crate::play::standings::{Controls, RaceOptions};
use crate::play::tips::Tips;
use crate::play::versions::{Pick, VersionLibrary};
use crate::sound::{self, Cue, Music, Ride};

/// What the app owns and the scenes work with.
pub(crate) struct Shared {
    pub game: GameView,
    pub library: VersionLibrary,
    /// The environment of the run, which its models drive in.
    pub config: EnvConfig,
    pub track: Arc<Track>,
    pub metrics: MetricsReader,
    pub chart: RewardChart,
    /// Seconds of interface time: it goes on while the game is paused.
    pub now: f64,
    /// Laps of the race of versions.
    pub laps: u32,
    pub versus: RaceOptions,
    /// What the player's hands say in this frame.
    pub controls: Controls,
    /// What the player is told while racing.
    pub tips: Tips,
    pub paused: bool,
    /// The game is paused or the help is open.
    pub interrupted: bool,
    /// The menu can open the race again on another circuit or with other options.
    pub from_menu: bool,
    /// The brain panel is open.
    pub brain: bool,
    /// What has to be heard after this frame.
    pub cues: Vec<Cue>,
}

impl Shared {
    pub fn notify(&mut self, text: impl Into<String>) {
        self.game.notify(text, self.now);
    }

    /// A kart at the start line driven by `version`; on failure it says so on screen.
    pub fn driver(&mut self, version: Version, ramp: usize) -> Option<PolicyDriver> {
        match PolicyDriver::new(version, self.track.clone(), &self.config) {
            Ok(mut driver) => {
                driver.ramp = ramp;
                Some(driver)
            }
            Err(error) => {
                self.notify(error);
                None
            }
        }
    }

    /// The best version of the run, saying so once if it cannot be loaded.
    pub fn best(&mut self, failed: &mut bool) -> Option<Version> {
        if *failed {
            return None;
        }
        let loaded = self.library.load(Pick::Best);
        if loaded.is_err() {
            *failed = true;
            self.notify("No se pudo cargar la IA");
        }
        loaded.ok()
    }
}

/// What the 3D view shows of a scene: the karts, the one the camera follows and the HUD.
pub(crate) struct Shot {
    pub karts: Vec<KartVisual>,
    pub focus: usize,
    pub info: HudInfo,
}

/// One mode of the viewer. It owns its karts and what is drawn over the view; it is advanced one
/// physics step at a time.
pub(crate) trait Scene {
    fn default_camera(&self, _shared: &Shared) -> CameraKind {
        CameraKind::Broadcast
    }

    /// Once per frame, before the physics. `true` asks for a fade, with [`Scene::faded`] at its
    /// darkest point.
    fn update(&mut self, _shared: &mut Shared) -> bool {
        false
    }

    /// One step of 1/60 s. `true` asks for a fade, as [`Scene::update`].
    fn step(&mut self, shared: &mut Shared) -> bool;

    fn faded(&mut self, _shared: &mut Shared) {}

    /// Start again: R, or the track has changed.
    fn restart(&mut self, shared: &mut Shared);

    /// `None` while there is nothing to drive.
    fn shot(&self, shared: &Shared) -> Option<Shot>;

    fn overlays(&mut self, _canvas: &mut Surface, _shared: &mut Shared) {}

    /// The buttons under the results, once they are up.
    fn ending(&mut self) -> Option<&mut Choices> {
        None
    }

    /// Whether the scene took the key.
    fn key(&mut self, _key: Key, _shared: &mut Shared) -> bool {
        false
    }

    /// Notches of the wheel, positive away from the player.
    fn wheel(&mut self, _notches: i32, _shared: &mut Shared) {}

    fn click(&mut self, _pos: (i32, i32), _shared: &mut Shared) {}

    /// Its AI karts and which of them the camera follows: the one the brain panel reads.
    fn drivers(&mut self) -> (&mut [PolicyDriver], usize);

    /// What the kart that the camera follows sounds like.
    fn ride(&mut self) -> Option<Ride> {
        let (drivers, focus) = self.drivers();
        let driver = drivers.get(focus)?;
        let (racer, throttle) = (driver.racer(), driver.throttle());
        Some(sound::ride_of(racer, throttle, driver.drift()))
    }

    /// The music that goes with it now.
    fn music(&self) -> Music {
        Music::Calm
    }

    /// The edge of the screen the brain panel sits against.
    fn brain_side(&self) -> Side {
        Side::Left
    }
}

/// A version in the little room of a bar or of a label over a kart.
pub(crate) fn short_label(steps: u64) -> String {
    if steps == 0 {
        "0".to_owned()
    } else {
        format_steps(steps)
    }
}
