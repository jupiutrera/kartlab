//! The game palette (Resurrect 64 by Kerrie Lake) and everything derived from it.
//!
//! The world is drawn with palette indices. Day, sunset and night are index remaps computed
//! once: each colour goes to the palette entry closest to its tinted version, so every variant
//! stays inside the same 64 colours. Fog works the same way: one index-to-index table per fog
//! level, combined with the variant, so applying both costs a single lookup per pixel.

use std::sync::{LazyLock, OnceLock};

/// Index of a palette colour.
pub type Ink = u8;

pub const COLOURS: usize = 64;
pub const FOG_LEVELS: usize = 8;
/// Index meaning "no pixel" in the sprite and sky layers.
pub const TRANSPARENT: Ink = 255;

/// Palette indices by role.
pub mod ink {
    use super::Ink;

    pub const BLACK: Ink = 0;
    pub const ASPHALT_DARK: Ink = 0;
    pub const ASPHALT: Ink = 1;
    pub const ASPHALT_LIGHT: Ink = 2;
    pub const STONE: Ink = 6;
    pub const STONE_LIGHT: Ink = 7;
    pub const MIST: Ink = 8;
    pub const WHITE: Ink = 9;
    pub const RED_DARK: Ink = 10;
    pub const RED: Ink = 11;
    pub const KERB_RED: Ink = 15;
    pub const ORANGE: Ink = 16;
    pub const AMBER: Ink = 17;
    pub const YELLOW: Ink = 18;
    pub const BROWN_DARK: Ink = 24;
    pub const BROWN: Ink = 21;
    pub const GRASS_DARK: Ink = 29;
    pub const GRASS: Ink = 30;
    pub const GRASS_LIGHT: Ink = 31;
    pub const LEAF_LIGHT: Ink = 32;
    pub const MOSS: Ink = 36;
    pub const MOSS_DARK: Ink = 35;
    pub const NAVY: Ink = 44;
    pub const DUSK: Ink = 45;
    pub const SKY_TOP: Ink = 46;
    pub const SKY: Ink = 47;
    pub const SKY_LOW: Ink = 48;
    pub const PURPLE: Ink = 52;
    pub const PINK: Ink = 60;
}

/// Ray sensors by distance, near to far: red, orange, yellow, green, aqua, light blue. Both the
/// rays drawn in the world and the radar of the brain view use it.
pub const RAY_RAMP: [Ink; 6] = [
    ink::KERB_RED,
    ink::ORANGE,
    ink::YELLOW,
    ink::LEAF_LIGHT,
    42,
    48,
];

/// Kart body ramps (dark, main, light): one per agent version in a race (eight at most).
pub const KART_RAMPS: [[Ink; 3]; 8] = [
    [21, 16, 23], // orange
    [46, 47, 48], // blue
    [51, 52, 53], // purple
    [40, 41, 42], // teal
    [59, 60, 61], // pink
    [17, 18, 28], // yellow
    [6, 8, 9],    // white
    [14, 15, 61], // red
];

/// The main ink of a kart ramp (they repeat after the eighth).
pub fn kart_ink(ramp: usize) -> Ink {
    KART_RAMPS[ramp % KART_RAMPS.len()][1]
}

/// The light of the world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Variant {
    #[default]
    Day,
    Sunset,
    Night,
}

impl Variant {
    pub const ALL: [Self; 3] = [Self::Day, Self::Sunset, Self::Night];

    /// The name used in the settings file and on the command line.
    pub fn key(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Sunset => "sunset",
            Self::Night => "night",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|variant| variant.key() == key)
    }

    /// The name shown to the player, in lower case.
    pub fn name(self) -> &'static str {
        match self {
            Self::Day => "día",
            Self::Sunset => "atardecer",
            Self::Night => "noche",
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }

    /// Lighting of the world: multiplier, light colour and light amount. The light colour shifts
    /// hues too (greens turn mossy at sunset), which a plain multiplier cannot do with 64 colours.
    fn lighting(self) -> ([f64; 3], [f64; 3], f64) {
        match self {
            Self::Day => ([1.0; 3], [0.0; 3], 0.0),
            Self::Sunset => ([0.80, 0.70, 0.62], [250.0, 130.0, 70.0], 0.22),
            Self::Night => ([0.35, 0.40, 0.60], [50.0, 51.0, 83.0], 0.20),
        }
    }

    pub fn fog_colour(self) -> Ink {
        match self {
            Self::Day => ink::SKY_LOW,
            Self::Sunset => 62,
            Self::Night => ink::NAVY,
        }
    }

    /// Inks of the sky, from the top to the horizon.
    pub fn sky_gradient(self) -> &'static [Ink] {
        match self {
            Self::Day => &[ink::SKY_TOP, ink::SKY, ink::SKY_LOW],
            Self::Sunset => &[50, 56, 61, 62, 63],
            Self::Night => &[0, 49, ink::NAVY],
        }
    }
}

/// CIE L*a*b* (D65) of an sRGB colour in 0-255, for perceptual nearest-colour search.
fn lab(rgb: [f64; 3]) -> [f64; 3] {
    const TO_XYZ: [[f64; 3]; 3] = [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ];
    const WHITE: [f64; 3] = [0.95047, 1.0, 1.08883];
    const D: f64 = 6.0 / 29.0;
    let linear = rgb.map(|channel| {
        let c = channel / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    let mut f = [0.0; 3];
    for k in 0..3 {
        let row = TO_XYZ[k];
        let t = (row[0] * linear[0] + row[1] * linear[1] + row[2] * linear[2]) / WHITE[k];
        f[k] = if t > D * D * D {
            t.cbrt()
        } else {
            t / (3.0 * D * D) + 4.0 / 29.0
        };
    }
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

/// One index-to-index table of [`FOG_LEVELS`] x [`COLOURS`] entries.
pub type FogTable = [Ink; FOG_LEVELS * COLOURS];

pub struct Palette {
    /// The colours as `0x00RRGGBB`.
    pub rgb: [u32; COLOURS],
    lab: [[f64; 3]; COLOURS],
    quantizer: OnceLock<Vec<Ink>>,
}

static PALETTE: LazyLock<Palette> = LazyLock::new(|| {
    let file = include_str!("../../../assets/palettes/resurrect-64.hex");
    let mut rgb = [0; COLOURS];
    for (colour, line) in rgb.iter_mut().zip(file.split_whitespace()) {
        *colour =
            u32::from_str_radix(line, 16).expect("the palette file holds hexadecimal colours");
    }
    Palette {
        rgb,
        lab: rgb.map(|colour| lab(channels(colour))),
        quantizer: OnceLock::new(),
    }
});

/// Red, green and blue of a colour, 0 to 255.
pub fn channels(colour: u32) -> [f64; 3] {
    [16, 8, 0].map(|shift| f64::from((colour >> shift) & 255))
}

/// The game palette.
pub fn palette() -> &'static Palette {
    &PALETTE
}

/// The screen colour of an ink.
#[inline]
pub fn rgb(ink: Ink) -> u32 {
    PALETTE.rgb[usize::from(ink)]
}

impl Palette {
    /// The ink closest to a colour (CIELAB distance).
    pub fn nearest(&self, colour: [f64; 3]) -> Ink {
        let wanted = lab(colour);
        let mut best = (0, f64::INFINITY);
        for (index, own) in self.lab.iter().enumerate() {
            let distance: f64 = own
                .iter()
                .zip(&wanted)
                .map(|(a, b)| (b - a) * (b - a))
                .sum();
            if distance < best.1 {
                best = (index, distance);
            }
        }
        best.0 as Ink
    }

    /// The ink closest to a colour, from a table with 5 bits per channel: fast enough for a
    /// whole texture.
    pub fn quantize(&self, red: u8, green: u8, blue: u8) -> Ink {
        let table = self.quantizer.get_or_init(|| {
            let level = |k: usize| ((k << 3) + 4) as f64;
            (0..32 * 32 * 32)
                .map(|k| self.nearest([level(k >> 10), level((k >> 5) & 31), level(k & 31)]))
                .collect()
        });
        table[usize::from(red >> 3) << 10 | usize::from(green >> 3) << 5 | usize::from(blue >> 3)]
    }

    /// The palette colour closest to a `0x00RRGGBB` one, through [`Palette::quantize`].
    pub fn snap(&self, colour: u32) -> u32 {
        rgb(self.quantize((colour >> 16) as u8, (colour >> 8) as u8, colour as u8))
    }

    /// Ink to ink of the variant (day is the identity).
    pub fn remap(&self, variant: Variant) -> &'static [Ink; COLOURS] {
        static TABLES: [OnceLock<[Ink; COLOURS]>; 3] = [const { OnceLock::new() }; 3];
        TABLES[variant as usize].get_or_init(|| {
            let (multiplier, light, amount) = variant.lighting();
            std::array::from_fn(|index| {
                if variant == Variant::Day {
                    return index as Ink;
                }
                let base = channels(self.rgb[index]);
                self.nearest(std::array::from_fn(|k| {
                    (base[k] * multiplier[k] + light[k] * amount).clamp(0.0, 255.0)
                }))
            })
        })
    }

    /// Entry `level * 64 + index` is the final ink of a day-palette `index` in `variant` under
    /// fog `level` (0 clear, the last one all fog).
    pub fn fog_table(&self, variant: Variant) -> &'static FogTable {
        static TABLES: [OnceLock<FogTable>; 3] = [const { OnceLock::new() }; 3];
        TABLES[variant as usize].get_or_init(|| {
            let remap = self.remap(variant);
            let fog = channels(rgb(variant.fog_colour()));
            std::array::from_fn(|entry| {
                let (level, index) = (entry / COLOURS, entry % COLOURS);
                if level == 0 {
                    return remap[index];
                }
                if level == FOG_LEVELS - 1 {
                    return variant.fog_colour();
                }
                let alpha = level as f64 / (FOG_LEVELS - 1) as f64;
                let base = channels(rgb(remap[index]));
                self.nearest(std::array::from_fn(|k| {
                    base[k] * (1.0 - alpha) + fog[k] * alpha
                }))
            })
        })
    }
}
