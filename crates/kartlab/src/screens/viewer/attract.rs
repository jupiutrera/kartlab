//! The best model driving behind the title screen.

use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;

use super::scene::{Scene, Shared, Shot};
use crate::play::drivers::PolicyDriver;

#[derive(Default)]
pub struct Attract {
    pub driver: Option<PolicyDriver>,
    failed: bool,
}

impl Scene for Attract {
    fn default_camera(&self, _shared: &Shared) -> CameraKind {
        CameraKind::Chase
    }

    fn update(&mut self, shared: &mut Shared) -> bool {
        if self.driver.is_none()
            && let Some(version) = shared.best(&mut self.failed)
        {
            self.driver = shared.driver(version, 0);
            self.failed = self.driver.is_none();
            shared.game.reset_cameras();
        }
        false
    }

    fn step(&mut self, _shared: &mut Shared) -> bool {
        if let Some(driver) = &mut self.driver {
            driver.step();
        }
        false
    }

    fn restart(&mut self, _shared: &mut Shared) {
        *self = Self::default();
    }

    fn shot(&self, _shared: &Shared) -> Option<Shot> {
        self.driver.as_ref().map(|driver| Shot {
            karts: vec![driver.visual()],
            focus: 0,
            info: HudInfo::default(),
        })
    }

    fn drivers(&mut self) -> (&mut [PolicyDriver], usize) {
        (self.driver.as_mut_slice(), 0)
    }
}
