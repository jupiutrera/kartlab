//! A training seen live: every new version drives as soon as it is saved.

use std::sync::Arc;

use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kart_render::surface::Surface;
use kart_train::run::RunPaths;

use crate::app::{Activity, Context, Event, Key};

#[derive(Clone, Debug)]
pub struct LiveOptions {
    pub run: RunPaths,
    /// `None`: the track of the training.
    pub track: Option<Arc<Track>>,
    /// Earlier versions that drive along.
    pub ghosts: usize,
    pub from_above: bool,
    pub camera: CameraKind,
    pub variant: Variant,
    pub rays: bool,
    pub brain: bool,
}

impl LiveOptions {
    pub fn new(run: RunPaths) -> Self {
        Self {
            run,
            track: None,
            ghosts: 2,
            from_above: false,
            camera: CameraKind::Broadcast,
            variant: Variant::Day,
            rays: false,
            brain: false,
        }
    }
}

pub struct LiveScreen {
    _options: LiveOptions,
}

impl LiveScreen {
    /// An error is a run that cannot be shown, in words for the player.
    pub fn new(options: LiveOptions) -> Result<Self, String> {
        Ok(Self { _options: options })
    }
}

impl Activity for LiveScreen {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if *event == Event::KeyDown(Key::Escape) {
            ctx.close();
        }
    }

    fn frame(&mut self, canvas: &mut Surface, _ctx: &mut Context) {
        canvas.fill(0);
    }
}
