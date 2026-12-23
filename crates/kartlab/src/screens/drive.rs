//! Driving by hand: free, or against the clock and a ghost.

use std::sync::Arc;

use kart_core::track::Track;
use kart_render::camera::CameraKind;
use kart_render::palette::Variant;
use kart_render::surface::Surface;

use crate::app::{Activity, Context, Event, Key};
use crate::paths::Paths;

#[derive(Clone, Debug)]
pub struct DriveOptions {
    pub track: Arc<Track>,
    /// Arc position and lateral offset where every restart puts the kart, on this track only.
    pub start: (f64, f64),
    pub kart_ramp: usize,
    /// Against the clock: the record, its ghost and laps that count.
    pub time_trial: bool,
    /// The time trial is a countdown and a fixed number of laps, not endless laps.
    pub race_format: bool,
    pub autopilot: bool,
    /// Start in the view from above instead of the 3D one.
    pub from_above: bool,
    pub camera: CameraKind,
    pub variant: Variant,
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
        }
    }
}

pub struct DriveScreen {
    options: DriveOptions,
}

impl DriveScreen {
    /// Records are read from and written to `paths.records()`.
    pub fn new(_paths: &Paths, options: DriveOptions) -> Self {
        Self { options }
    }

    pub fn options(&self) -> &DriveOptions {
        &self.options
    }
}

impl Activity for DriveScreen {
    fn event(&mut self, event: &Event, ctx: &mut Context) {
        if *event == Event::KeyDown(Key::Escape) {
            ctx.close();
        }
    }

    fn frame(&mut self, canvas: &mut Surface, _ctx: &mut Context) {
        canvas.fill(0);
    }
}
