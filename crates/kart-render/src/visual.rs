//! What the drawing needs to know about each kart.

use kart_core::drift::DriftState;
use kart_core::kart::KartState;

#[derive(Clone, Debug, Default)]
pub struct KartVisual {
    pub kart: KartState,
    /// Colour, an index of [`crate::palette::KART_RAMPS`].
    pub ramp: usize,
    pub label: Option<String>,
    /// Drawn with a halo: another version, or the kart of a record.
    pub ghost: bool,
    pub on_grass: bool,
    pub throttle: f64,
    /// The drift of the kart, if it can drift.
    pub drift: Option<DriftState>,
    /// Height over the road (m): the sprite rises, the shadow stays.
    pub lift: f64,
    /// Height of the road under the kart (m): a bridge, its ramps. The shadow is there too.
    pub ground: f64,
    /// Where it has been, newest first; a ghost shows it as dots.
    pub trail: Vec<(f64, f64)>,
}

impl KartVisual {
    /// The same kart `seconds` later, if it keeps going as it was: for what is drawn between two
    /// steps of the simulation.
    #[must_use]
    pub fn ahead(mut self, seconds: f64) -> Self {
        self.kart.x += self.kart.vx * seconds;
        self.kart.y += self.kart.vy * seconds;
        self
    }
}
