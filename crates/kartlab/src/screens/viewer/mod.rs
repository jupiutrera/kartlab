//! The exhibition viewer: a title screen and the modes that show a run.

use std::sync::Arc;

use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kart_render::surface::Surface;
use kart_train::run::RunPaths;

use crate::app::{Activity, Context, Event, Key};
use crate::play::standings::RaceOptions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// One version drives.
    Watch,
    /// Several versions race each other.
    Race,
    /// The versions one after another, from untrained to the last.
    Progression,
    /// The player against AI karts.
    Versus,
}

#[derive(Clone, Debug)]
pub struct ViewerOptions {
    pub run: RunPaths,
    pub track: Arc<Track>,
    /// `None`: the title screen.
    pub mode: Option<Mode>,
    /// Opened by the menu: Esc goes back to it instead of to the title screen.
    pub embedded: bool,
    /// `None`: every mode chooses its own.
    pub camera: Option<CameraKind>,
    pub variant: Variant,
    /// Steps of the version to start with, in [`Mode::Watch`].
    pub version: Option<u64>,
    /// Laps of the race of versions.
    pub laps: u32,
    /// The race against the AI.
    pub versus: RaceOptions,
    pub rays: bool,
    pub brain: bool,
    pub diagnostics: bool,
}

pub struct ViewerScreen {
    _options: ViewerOptions,
}

impl ViewerScreen {
    /// An error is a run or a track that cannot be shown, in words for the player.
    pub fn new(options: ViewerOptions) -> Result<Self, String> {
        Ok(Self { _options: options })
    }
}

impl Activity for ViewerScreen {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if *event == Event::KeyDown(Key::Escape) {
            ctx.close();
        }
    }

    fn frame(&mut self, canvas: &mut Surface, _ctx: &mut Context) {
        canvas.fill(0);
    }
}
