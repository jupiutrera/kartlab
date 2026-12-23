//! Stand-in for the bridge and tunnel renderer: only the interface the world uses.

use std::sync::Arc;

use kart_core::track::Track;

use crate::camera::{CameraPose, Projection};
use crate::palette::Variant;
use crate::surface::Surface;

#[derive(Clone, Debug, Default)]
pub struct BridgePart {
    pub depth: f64,
    pub order: i32,
}

pub struct BridgeRenderer {
    pub camera_in_tunnel: bool,
    pub exit_depth: f64,
}

impl BridgeRenderer {
    pub fn new(_track: &Arc<Track>, _sun: (f64, f64)) -> Self {
        Self {
            camera_in_tunnel: false,
            exit_depth: 0.0,
        }
    }

    pub fn set_variant(&mut self, _variant: Variant) {}

    pub fn prepare(
        &mut self,
        _pose: &CameraPose,
        _projection: &Projection,
        parts: &mut Vec<BridgePart>,
    ) {
        parts.clear();
    }

    pub fn draw(&self, _part: &BridgePart, _target: &mut Surface) {}

    pub fn kart_bias(&self, _pose: &CameraPose) -> f64 {
        0.0
    }
}
