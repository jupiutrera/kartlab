//! The pseudo-3D world at 320x180: sky, floor, scenery, karts and particles.
//!
//! [`WorldRenderer::render`] draws one frame on the canvas it is given and returns how long each
//! part took (for the diagnostics overlay). Floor and sky go into a buffer of palette indices;
//! sprites are then drawn far to near on the colours.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::Arc;
use std::time::Instant;

use kart_core::drift::DriftState;
use kart_core::kart::{KartParams, KartState};
use kart_core::math::modulo;
use kart_core::rng::Rng;
use kart_core::track::Track;

use crate::bridge::{BridgePart, BridgeRenderer};
use crate::camera::{CameraPose, Lens, Projection, View};
use crate::draw;
use crate::floor::FloorRenderer;
use crate::font;
use crate::palette::{
    COLOURS, FOG_LEVELS, Ink, KART_RAMPS, RAY_RAMP, Variant, channels, ink, palette, rgb,
};
use crate::rect::Rect;
use crate::sky::Sky;
use crate::sparks::{
    EMISSIVE, RING_SECONDS, Shape, emissive, flame_spec, glow_ink, level_age, level_ink, level_of,
    push_charge, shape_of, spark_ink, spark_spec, stochastic_count,
};
use crate::sprites::{PropKind, SpriteBank, VOXEL};
use crate::surface::Surface;
use crate::texture::{FloorTexture, SUN, hash_noise, paint_floor};
use crate::ui::Text;
use crate::visual::KartVisual;
use crate::{CANVAS_H, CANVAS_SIZE, CANVAS_W};

/// Nothing is drawn closer than this to the camera (m).
const NEAR: f64 = 0.8;
/// Lateral speed above which tyres leave marks (m/s).
const SKID_SPEED: f64 = 1.6;
const MAX_PARTICLES: usize = 220;
/// Clods a second that a kart throws up on the grass.
const DIRT_RATE: f64 = 70.0;
/// (m/s²)
const SPARK_GRAVITY: f64 = 9.0;
const BURST_GRAVITY: f64 = 4.0;
/// Puffs of smoke of a sweep that is lost.
const SMOKE: usize = 18;
/// Specks a second that each rear wheel leaves on the road during a push.
const TRAIL_RATE: f64 = 90.0;
/// The specks that fly off when a push begins, by the level it was won with.
const BURST: [usize; 4] = [0, 8, 14, 22];
/// A sweep that ends with the kart slower than this (m/s) was not lost: the kart is somewhere
/// else, back at the start.
const LOST_SPEED: f64 = 3.0;
/// The wheels flash for this long when the charge gets to a new level (s).
const FLASH_SECONDS: f64 = 0.08;
/// Above this height the shadow turns faint (m).
const LIFT_FAINT: f64 = 0.15;
/// The shadow has shrunk by a third at this height (m).
const LIFT_SHRINK: f64 = 0.5;
/// On a road higher than this (m) tyres leave no marks on the floor texture.
const MARKS_BELOW: f64 = 0.15;
/// In a tunnel, karts on a road higher than this are hidden by the deck (m).
const HIDDEN_ABOVE: f64 = 0.5;
/// Scenery smaller than this on the screen is not drawn (px).
const SMALLEST: f64 = 1.4;
/// Between the marker posts of each side (m).
const POST_EVERY: f64 = 12.0;
/// Between the gates, more or less (m), and the tightest bend they stand on (1/m).
const GATE_EVERY: f64 = 210.0;
const GATE_BEND: f64 = 1.0 / 70.0;
/// The beam of a gate: from here to here over the road, and the width of the posts (m).
const GATE_BEAM: (f64, f64) = (4.6, 5.8);
const GATE_POST: f64 = 0.45;
const GATE_BLOCKS: usize = 14;
/// The arrow panels of a corner, how far apart they stand and how far off the road (m).
const ARROWS: usize = 3;
const ARROW_GAP: (f64, f64) = (3.5, 8.0);
const ARROW_ASIDE: f64 = 4.6;
/// A corner begins where the road bends this share of its tightest point.
const CORNER_BEGINS: f64 = 0.4;
/// The woods reach this far beyond the track, with a tree in most squares of this size (m).
const WOODS_REACH: f64 = 320.0;
const WOODS_CELL: f64 = 30.0;
/// The air: a mote in some of the squares of this size (m), as far as this.
const AIR_CELL: f64 = 3.0;
const AIR_REACH: i32 = 9;
/// Below the first speed (m/s) nothing shows, and from the second on every mote does.
const AIR_FROM: f64 = 13.0;
const AIR_FULL: f64 = 32.0;
/// The middle of the picture that is left without air, as a share of its width.
const AIR_CLEAR: f64 = 0.4;
/// A streak is what a mote moves on the screen in this long (s).
const AIR_STREAK: f64 = 0.06;

/// An item of scenery standing beside the road.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prop {
    pub kind: PropKind,
    pub x: f64,
    pub y: f64,
    pub seed: u32,
}

/// A gate over the road: two posts and a beam to drive under.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    /// The feet of the posts.
    pub left: (f64, f64),
    pub right: (f64, f64),
    /// The one on the finish line is chequered.
    pub finish: bool,
}

impl Gate {
    fn centre(&self) -> (f64, f64) {
        (
            (self.left.0 + self.right.0) / 2.0,
            (self.left.1 + self.right.1) / 2.0,
        )
    }
}

/// Whether something can stand beside or over the road at `s` without getting in the way of a
/// bridge or of the other road of a crossing.
fn clear_of_crossings(track: &Track, s: f64) -> bool {
    let (x, y, _) = track.pose_at(s, 0.0);
    let reach = 2.5 * track.width + 10.0;
    track.height_at(s) == 0.0
        && track
            .crossings
            .iter()
            .all(|crossing| (x - crossing.x).hypot(y - crossing.y) > reach)
}

/// One gate on the finish line and the others spread along the straighter parts of the lap.
pub fn place_gates(track: &Track) -> Vec<Gate> {
    let count = (track.length / GATE_EVERY).round_ties_even().max(1.0) as usize;
    let aside = track.half_width + 1.2;
    (0..count)
        .filter_map(|k| {
            let s = track.length * k as f64 / count as f64;
            let bend = track.curvature[track.index_at(s)].abs();
            if !clear_of_crossings(track, s) || (k > 0 && bend > GATE_BEND) {
                return None;
            }
            let ((lx, ly, _), (rx, ry, _)) = (track.pose_at(s, aside), track.pose_at(s, -aside));
            Some(Gate {
                left: (lx, ly),
                right: (rx, ry),
                finish: k == 0,
            })
        })
        .collect()
}

/// The tightest samples of the corners of a lap: those that bend more than `least` (1/m).
fn apexes(track: &Track, least: f64) -> impl Iterator<Item = usize> {
    let n = track.len();
    let bend = move |i: usize| track.curvature[i % n].abs();
    (0..n)
        .filter(move |&i| bend(i) > least && (0..31).all(|k| bend(i + n * 15 + k - 15) <= bend(i)))
}

/// Panels on the outside of every corner that cannot be taken flat out, from where it begins to
/// its tightest point: at the end of a straight they are right ahead.
fn place_arrows(track: &Track, props: &mut Vec<Prop>) {
    let (n, hw) = (track.len(), track.half_width);
    let params = KartParams::default();
    for apex in apexes(track, params.max_path_curvature(params.cruise_speed())) {
        let bend = track.curvature[apex];
        let begins = (1..n / 4)
            .find(|k| track.curvature[(apex + n - k) % n] / bend < CORNER_BEGINS)
            .unwrap_or(n / 4);
        let length = modulo(
            track.s[apex] - track.s[(apex + n - begins) % n],
            track.length,
        );
        let gap = (length / (ARROWS - 1) as f64).clamp(ARROW_GAP.0, ARROW_GAP.1);
        let kind = if bend > 0.0 {
            PropKind::ArrowLeft
        } else {
            PropKind::ArrowRight
        };
        for k in 0..ARROWS {
            let s = track.s[apex] - gap * k as f64;
            let (x, y, _) = track.pose_at(s, -(hw + ARROW_ASIDE).copysign(bend));
            // Not beside another stretch of the road, where it would say something else.
            let clear = track.locate(x, y).lateral.abs() >= hw + 0.9 * ARROW_ASIDE;
            if clear && clear_of_crossings(track, s) {
                props.push(Prop {
                    kind,
                    x,
                    y,
                    seed: 0,
                });
            }
        }
    }
}

/// What goes by close to the road, and what stands far beyond it: the first tells the speed and
/// the second how far one can see.
fn place_surroundings(track: &Track, seed: u64, props: &mut Vec<Prop>) {
    let mut rng = Rng::from_seeds(&[seed, 2]);
    let hw = track.half_width;
    let mut add = |rng: &mut Rng, kind, x: f64, y: f64, clearance: f64| {
        if track.locate(x, y).lateral.abs() >= clearance {
            let seed = rng.integers(4);
            props.push(Prop { kind, x, y, seed });
        }
    };
    let posts = (track.length / POST_EVERY).round_ties_even().max(1.0) as usize;
    for k in 0..posts {
        let s = track.length * k as f64 / posts as f64;
        if !clear_of_crossings(track, s) {
            continue;
        }
        for side in [-1.0, 1.0] {
            let (x, y, _) = track.pose_at(s, side * (hw + 1.5));
            add(&mut rng, PropKind::Post, x, y, hw + 1.2);
            if rng.random() < 0.55 {
                let along = s + rng.uniform(0.0, POST_EVERY);
                let (x, y, _) = track.pose_at(along, side * (hw + rng.uniform(4.0, 8.0)));
                add(&mut rng, PropKind::Bush, x, y, hw + 3.0);
            }
        }
    }
    let [xmin, ymin, xmax, ymax] = track.bounds;
    let (wide, tall) = (
        xmax - xmin + 2.0 * WOODS_REACH,
        ymax - ymin + 2.0 * WOODS_REACH,
    );
    let columns = (wide / WOODS_CELL).ceil() as usize;
    for cell in 0..columns * (tall / WOODS_CELL).ceil() as usize {
        let (column, row) = ((cell % columns) as f64, (cell / columns) as f64);
        let x = xmin - WOODS_REACH + (column + rng.random()) * WOODS_CELL;
        let y = ymin - WOODS_REACH + (row + rng.random()) * WOODS_CELL;
        let kind = if rng.random() < 0.6 {
            PropKind::Pine
        } else {
            PropKind::Tree
        };
        if rng.random() < 0.7 {
            add(&mut rng, kind, x, y, hw + 26.0);
        }
    }
}

/// Scenery along the track, always the same for a track and seed.
pub fn place_props(track: &Track, seed: u64) -> Vec<Prop> {
    let mut rng = Rng::new(seed);
    let hw = track.half_width;
    let mut props = Vec::new();
    let mut add = |rng: &mut Rng, kind, s: f64, lateral: f64, clearance: f64| {
        let (x, y, _) = track.pose_at(s, lateral);
        // Without a hint this is the nearest part of the track, so with a level crossing it also
        // keeps the scenery off the other road.
        if track.locate(x, y).lateral.abs() >= clearance {
            props.push(Prop {
                kind,
                x,
                y,
                seed: rng.integers(4),
            });
        }
    };

    for k in 0..(track.length / 13.0).ceil() as usize {
        let s = k as f64 * 13.0;
        for side in [-1.0, 1.0] {
            if rng.random() < 0.6 {
                let kind = if rng.random() < 0.55 {
                    PropKind::Pine
                } else {
                    PropKind::Tree
                };
                let along = s + rng.uniform(-5.0, 5.0);
                let away = side * (hw + rng.uniform(9.0, 38.0));
                add(&mut rng, kind, along, away, hw + 7.0);
            }
        }
    }

    for i in apexes(track, 1.0 / 40.0) {
        let inside = 1.0f64.copysign(track.curvature[i]);
        let s = track.s[i];
        for k in [-4.0, 0.0, 4.0] {
            add(
                &mut rng,
                PropKind::Cone,
                s + k,
                inside * (hw + 1.8),
                hw + 1.2,
            );
            add(
                &mut rng,
                PropKind::Tyres,
                s + 1.3 * k,
                -inside * (hw + 3.2),
                hw + 2.5,
            );
        }
    }

    // The grandstand goes on the side of the straight with more room.
    let room = |side: f64| {
        let (x, y, _) = track.pose_at(25.0, side * (hw + 14.0));
        track.locate(x, y).lateral.abs()
    };
    // On a straight both sides have the same room: the rounding of a generated track must not
    // decide which one it is.
    let stand_side = if room(1.0) > room(-1.0) + 1e-6 {
        1.0
    } else {
        -1.0
    };
    add(
        &mut rng,
        PropKind::Grandstand,
        25.0,
        stand_side * (hw + 14.0),
        hw + 9.0,
    );
    for k in 0..9 {
        let s = modulo(-60.0 + 15.0 * f64::from(k), track.length);
        add(
            &mut rng,
            PropKind::Banner,
            s,
            -stand_side * (hw + 3.0),
            hw + 2.0,
        );
    }
    place_surroundings(track, seed, &mut props);
    place_arrows(track, &mut props);
    props
}

/// Paint the shadows of the scenery on the floor texture (lighting is part of the art).
pub fn bake_shadows(texture: &mut FloorTexture, props: &[Prop]) {
    for prop in props {
        let height = prop.kind.height();
        let reach = 0.35 * height;
        let radius = if prop.kind == PropKind::Grandstand {
            6.0
        } else {
            0.3 * height
        };
        texture.stamp(
            prop.x + SUN.0 * reach,
            prop.y + SUN.1 * reach,
            radius,
            ink::GRASS_DARK,
            0.6,
        );
    }
}

/// A speck of dust, smoke or fire in the world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Particle {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    /// Seconds left.
    pub life: f64,
    /// An ink, plus [`EMISSIVE`] if it glows.
    pub colour: u8,
    /// Edge (m).
    pub size: f64,
    /// (m/s²)
    pub gravity: f64,
    pub shape: Shape,
}

#[derive(Clone, Debug, Default)]
pub struct Particles {
    pub items: Vec<Particle>,
    /// Everything ever emitted, for the tests of the rules.
    #[cfg(test)]
    emitted: Vec<Particle>,
}

impl Particles {
    /// Dropped if there are already too many.
    pub fn emit(&mut self, particle: Particle) {
        #[cfg(test)]
        self.emitted.push(particle);
        if self.items.len() < MAX_PARTICLES {
            self.items.push(particle);
        }
    }

    pub fn update(&mut self, dt: f64) {
        self.items.retain_mut(|p| {
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.z = (p.z + p.vz * dt).max(0.0);
            p.vz -= p.gravity * dt;
            p.vx *= 0.92;
            p.vy *= 0.92;
            p.life -= dt;
            p.life > 0.0
        });
    }
}

/// The ray sensors of one kart, to show them in the world.
#[derive(Clone, Debug, PartialEq)]
pub struct Rays {
    /// Where the rays start and the heading their angles are relative to.
    pub x: f64,
    pub y: f64,
    pub heading: f64,
    pub angles: Vec<f64>,
    pub lengths: Vec<f64>,
    /// The distance (m) that gets the far end of the colour ramp.
    pub range: f64,
    /// Height of the road under the kart (m).
    pub ground: f64,
}

/// Milliseconds spent on each part of a frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderTimes {
    pub sky: f64,
    pub floor: f64,
    pub copy: f64,
    pub sprites: f64,
}

impl RenderTimes {
    /// With the names the diagnostics line shows.
    pub fn parts(&self) -> [(&'static str, f64); 4] {
        [
            ("cielo", self.sky),
            ("suelo", self.floor),
            ("copia", self.copy),
            ("sprites", self.sprites),
        ]
    }
}

/// Something to draw, sorted by depth.
#[derive(Clone, Copy, Debug)]
enum Item {
    Bridge(usize),
    Gate(usize),
    Prop {
        index: usize,
        x: f64,
        y: f64,
        height: f64,
    },
    Kart {
        index: usize,
        x: f64,
        y: f64,
        depth: f64,
    },
    Dot {
        ramp: usize,
        x: f64,
        y: f64,
    },
    Particle {
        x: f64,
        y: f64,
        size: i32,
        colour: u8,
        shape: Shape,
    },
}

#[derive(Clone, Copy, Debug)]
struct Drawable {
    depth: f64,
    /// Among equals: bridge and scenery, then dots and particles, then karts.
    order: i32,
    item: Item,
}

/// What the last frame showed of the drift of a kart, to notice what changes.
#[derive(Clone, Copy, Debug, Default)]
struct Seen {
    /// The last push that was flashed.
    push: Option<u32>,
    level: usize,
}

pub struct WorldRenderer {
    track: Arc<Track>,
    pub texture: FloorTexture,
    pub props: Vec<Prop>,
    pub gates: Vec<Gate>,
    pub sprites: SpriteBank,
    pub particles: Particles,
    /// The rays to show, if any.
    pub rays: Option<Rays>,
    variant: Variant,
    light_mode: bool,
    projection: Projection,
    floor: FloorRenderer,
    sky: Sky,
    buffer: Vec<Ink>,
    /// Particles and marks come out the same on every run.
    effects_rng: Rng,
    halos: HashMap<(usize, i32), Surface>,
    drifts_seen: HashMap<usize, Seen>,
    bridge: Option<BridgeRenderer>,
    bridge_parts: Vec<BridgePart>,
    drawables: Vec<Drawable>,
}

impl WorldRenderer {
    pub fn new(
        track: Arc<Track>,
        lens: Lens,
        variant: Variant,
        light_mode: bool,
        seed: u64,
    ) -> Self {
        let mut texture = paint_floor(&track, seed);
        let props = place_props(&track, seed);
        bake_shadows(&mut texture, &props);
        texture.build_mips();
        let bridge = track.levels.is_some().then(|| {
            let mut bridge = BridgeRenderer::new(&track, SUN);
            bridge.set_variant(variant);
            bridge
        });
        let projection = Projection::new(CANVAS_W, CANVAS_H, lens);
        let floor = FloorRenderer::new(projection, &texture, row_step(light_mode));
        let sky = Sky::new(&projection, variant, floor.first_row(), 0);
        Self {
            gates: place_gates(&track),
            track,
            texture,
            props,
            sprites: SpriteBank::new(variant),
            particles: Particles::default(),
            rays: None,
            variant,
            light_mode,
            projection,
            floor,
            sky,
            buffer: vec![0; (CANVAS_W * CANVAS_H) as usize],
            effects_rng: Rng::from_seeds(&[seed, 1]),
            halos: HashMap::new(),
            drifts_seen: HashMap::new(),
            bridge,
            bridge_parts: Vec::new(),
            drawables: Vec::new(),
        }
    }

    pub fn track(&self) -> &Arc<Track> {
        &self.track
    }

    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    pub fn lens(&self) -> Lens {
        self.projection.lens
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    pub fn light_mode(&self) -> bool {
        self.light_mode
    }

    fn configure(&mut self, lens: Lens) {
        self.projection = Projection::new(CANVAS_W, CANVAS_H, lens);
        self.floor = FloorRenderer::new(self.projection, &self.texture, row_step(self.light_mode));
        self.sky = Sky::new(&self.projection, self.variant, self.floor.first_row(), 0);
    }

    pub fn set_lens(&mut self, lens: Lens) {
        if lens != self.lens() {
            self.configure(lens);
        }
    }

    pub fn set_variant(&mut self, variant: Variant) {
        if variant != self.variant {
            self.variant = variant;
            self.sprites.set_variant(variant);
            self.halos.clear();
            if let Some(bridge) = &mut self.bridge {
                bridge.set_variant(variant);
            }
            self.configure(self.lens());
        }
    }

    pub fn set_light_mode(&mut self, on: bool) {
        if on != self.light_mode {
            self.light_mode = on;
            self.configure(self.lens());
        }
    }

    /// Skid marks and particles from what each kart is doing this frame.
    pub fn update_effects(&mut self, karts: &[KartVisual], dt: f64) {
        let rate = if self.light_mode { 0.5 } else { 1.0 };
        for (index, v) in karts.iter().enumerate() {
            let kart = &v.kart;
            let speed = kart.forward_speed();
            let (s, c) = kart.heading.sin_cos();
            let rear = rear_wheels(kart);
            // In the air a kart leaves no marks and raises no dust. On a bridge everything
            // happens higher, and the texture is the floor below: nothing to mark.
            let grounded = v.lift <= 0.0;
            let g = v.ground;
            if grounded
                && g <= MARKS_BELOW
                && kart.lateral_speed().abs() > SKID_SPEED
                && !v.on_grass
                && !v.ghost
            {
                for (x, y) in rear {
                    self.texture.stamp(x, y, 0.14, ink::ASPHALT_DARK, 1.0);
                }
            }
            let rng = &mut self.effects_rng;
            if grounded && v.on_grass && speed.abs() > 3.0 {
                // Clods of earth: they fly up behind the wheels and fall.
                for _ in 0..stochastic_count(DIRT_RATE * dt * rate, rng.random()) {
                    let (x, y) = rear[rng.integers(2) as usize];
                    let back = speed * rng.uniform(0.1, 0.35);
                    let side = rng.normal() * 1.2;
                    let vz = rng.uniform(1.4, 3.2);
                    let dark = rng.random() < 0.4;
                    self.particles.emit(Particle {
                        x,
                        y,
                        z: 0.1 + g,
                        vx: -c * back - s * side,
                        vy: -s * back + c * side,
                        vz,
                        life: 0.55,
                        colour: if dark { ink::BROWN_DARK } else { ink::BROWN },
                        size: rng.uniform(0.16, 0.36),
                        gravity: 6.0,
                        ..Particle::default()
                    });
                }
            }
            if grounded
                && v.throttle > 0.8
                && 0.5 < speed
                && speed < 9.0
                && rng.random() < 0.35 * rate
            {
                let (x, y) = rear[rng.integers(2) as usize];
                self.particles.emit(Particle {
                    x,
                    y,
                    z: 0.3 + g,
                    vx: rng.normal() * 0.4,
                    vy: rng.normal() * 0.4,
                    vz: 0.8,
                    life: 0.7,
                    colour: ink::MIST,
                    size: 0.35,
                    ..Particle::default()
                });
            }
            if let Some(drift) = &v.drift
                && !v.ghost
            {
                self.drift_effects(index, v, drift, rate, dt);
            }
        }
        self.particles.update(dt);
    }

    /// Skid marks and sparks of the level of the charge while drifting; a burst, a flame and a
    /// trail of the same colour after the release; grey smoke if the sweep is lost. Everything
    /// but the smoke glows, so the night does not dim it.
    fn drift_effects(
        &mut self,
        index: usize,
        v: &KartVisual,
        drift: &DriftState,
        rate: f64,
        dt: f64,
    ) {
        let kart = &v.kart;
        let g = v.ground;
        let (s, c) = kart.heading.sin_cos();
        let rear = rear_wheels(kart);
        let rng = &mut self.effects_rng;
        let charge = drift.charge();
        let level = level_of(charge);
        let seen = self.drifts_seen.entry(index).or_default();
        let before = std::mem::replace(&mut seen.level, level);
        let released = drift.pushing() && seen.push != Some(drift.push_id);
        if released {
            seen.push = Some(drift.push_id);
        }
        if drift.active && v.lift <= 0.0 {
            // A drift always leaves marks.
            if g <= MARKS_BELOW && kart.lateral_speed().abs() <= SKID_SPEED {
                for (x, y) in rear {
                    self.texture.stamp(x, y, 0.14, ink::ASPHALT_DARK, 1.0);
                }
            }
            let spec = spark_spec(charge);
            for _ in 0..stochastic_count(spec.rate * dt * rate, rng.random()) {
                let (x, y) = rear[rng.integers(2) as usize];
                let back = spec.reach * rng.uniform(0.6, 1.5);
                let side = drift.direction * rng.uniform(-1.0, 3.0);
                let spark = spark_ink(level, rng.random());
                let vz = spec.lift * rng.uniform(0.5, 1.3);
                let life = spec.life * rng.uniform(0.7, 1.3);
                self.particles.emit(Particle {
                    x,
                    y,
                    z: 0.15 + g,
                    vx: -c * back - s * side,
                    vy: -s * back + c * side,
                    vz,
                    life,
                    colour: emissive(spark),
                    size: spec.size * rng.uniform(0.8, 1.2),
                    gravity: SPARK_GRAVITY,
                    shape: shape_of(level),
                });
            }
        }
        // It ended by itself, on the grass or too slow, and what it had won is gone.
        let lost = before > 0 && !drift.active && !drift.armed;
        if lost && kart.forward_speed() > LOST_SPEED {
            for k in 0..SMOKE {
                let (x, y) = rear[k % 2];
                let vx = kart.vx * 0.5 + rng.normal() * 0.9;
                let vy = kart.vy * 0.5 + rng.normal() * 0.9;
                self.particles.emit(Particle {
                    x,
                    y,
                    z: 0.2 + g,
                    vx,
                    vy,
                    vz: rng.uniform(0.6, 1.8),
                    life: rng.uniform(0.4, 0.8),
                    colour: if k % 3 == 0 {
                        ink::STONE
                    } else {
                        ink::STONE_LIGHT
                    },
                    size: rng.uniform(0.14, 0.3),
                    shape: Shape::Puff,
                    ..Particle::default()
                });
            }
        }
        if !drift.pushing() {
            return;
        }
        let charge = push_charge(drift);
        let level = level_of(charge);
        if released {
            for k in 0..BURST[level] {
                let (x, y) = rear[k % 2];
                let vx = -c * rng.uniform(2.0, 8.0) + rng.normal() * 2.2;
                let vy = -s * rng.uniform(2.0, 8.0) + rng.normal() * 2.2;
                let vz = rng.uniform(0.5, 2.6);
                let spark = spark_ink(level, rng.random());
                self.particles.emit(Particle {
                    x,
                    y,
                    z: 0.2 + g,
                    vx,
                    vy,
                    vz,
                    life: 0.3,
                    colour: emissive(spark),
                    size: 0.13 + 0.03 * level as f64,
                    gravity: BURST_GRAVITY,
                    shape: shape_of(level),
                });
            }
        }
        let flame = flame_spec(drift.push_level(), charge);
        for _ in 0..stochastic_count(flame.rate * dt * rate, rng.random()) {
            let back = 1.35 + rng.uniform(0.0, 0.2); // behind the bumper, so it never hides it
            let x = kart.x - c * back + rng.normal() * 0.12;
            let y = kart.y - s * back + rng.normal() * 0.12;
            let life = flame.life * rng.uniform(0.7, 1.3);
            let spark = spark_ink(level, rng.random());
            self.particles.emit(Particle {
                x,
                y,
                z: 0.22 + g,
                vx: -c * flame.speed,
                vy: -s * flame.speed,
                vz: 0.2,
                life,
                colour: emissive(spark),
                size: flame.size * rng.uniform(0.7, 1.1),
                shape: Shape::Puff,
                ..Particle::default()
            });
        }
        // A line of light behind each wheel: specks that stay where they were left.
        if v.lift <= 0.0 {
            for (x, y) in rear {
                for _ in 0..stochastic_count(TRAIL_RATE * dt * rate, rng.random()) {
                    let along = rng.uniform(0.0, kart.forward_speed().max(0.0) * dt);
                    self.particles.emit(Particle {
                        x: x - c * along,
                        y: y - s * along,
                        z: 0.03 + g,
                        life: 0.08 + 0.17 * drift.push_level(),
                        colour: emissive(level_ink(level)),
                        size: 0.09,
                        ..Particle::default()
                    });
                }
            }
        }
    }

    /// Sparks at the point where a kart hits something, by how hard (0 to 1).
    pub fn strike(&mut self, (x, y, z): (f64, f64, f64), force: f64) {
        let force = force.clamp(0.0, 1.0);
        let rng = &mut self.effects_rng;
        for k in 0..8 + (10.0 * force) as usize {
            let speed = rng.uniform(1.5, 4.0 + 4.0 * force);
            let (s, c) = rng.uniform(0.0, TAU).sin_cos();
            let spark = if k % 3 == 0 { ink::WHITE } else { ink::AMBER };
            self.particles.emit(Particle {
                x,
                y,
                z: z + 0.35,
                vx: c * speed,
                vy: s * speed,
                vz: rng.uniform(1.0, 4.0),
                life: rng.uniform(0.2, 0.45),
                colour: emissive(spark),
                size: rng.uniform(0.08, 0.14 + 0.06 * force),
                gravity: SPARK_GRAVITY,
                ..Particle::default()
            });
        }
    }

    /// The karts are somewhere else, after a restart: nothing that they were doing goes on.
    pub fn forget_effects(&mut self) {
        self.particles.items.clear();
        self.drifts_seen.clear();
    }

    /// Draw a frame on a 320x180 canvas. `now` (s) moves the clouds.
    pub fn render(
        &mut self,
        canvas: &mut Surface,
        pose: &CameraPose,
        karts: &[KartVisual],
        now: f64,
    ) -> RenderTimes {
        assert_eq!(canvas.size(), CANVAS_SIZE, "the world fills the canvas");
        let milliseconds = |from: Instant, to: Instant| (to - from).as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        self.buffer.fill(self.variant.fog_colour());
        self.sky.render(&mut self.buffer, pose.heading, now);
        let t1 = Instant::now();
        self.floor.render(
            &mut self.buffer,
            &self.texture,
            pose,
            palette().fog_table(self.variant),
        );
        let t2 = Instant::now();
        let colours = &palette().rgb;
        for (pixel, &index) in canvas.pixels.iter_mut().zip(&self.buffer) {
            *pixel = colours[usize::from(index & 63)];
        }
        let t3 = Instant::now();
        self.draw_sprites(canvas, pose, karts);
        let t4 = Instant::now();
        RenderTimes {
            sky: milliseconds(t0, t1),
            floor: milliseconds(t1, t2),
            copy: milliseconds(t2, t3),
            sprites: milliseconds(t3, t4),
        }
    }

    /// How many levels of fog there are at a distance (m): the same as on the floor.
    fn fog_at(&self, depth: f64) -> usize {
        let lens = self.projection.lens;
        let haze = (depth - lens.fog_start) / (lens.fog_end - lens.fog_start);
        (haze.clamp(0.0, 1.0) * (FOG_LEVELS - 1) as f64) as usize
    }

    fn draw_sprites(&mut self, canvas: &mut Surface, pose: &CameraPose, karts: &[KartVisual]) {
        let projection = self.projection;
        let lens = projection.lens;
        let view = projection.from(pose);
        let focal = view.focal;
        let width = f64::from(projection.width);
        let mut drawables = std::mem::take(&mut self.drawables);
        drawables.clear();
        let mut in_tunnel = false;
        let mut exit_depth = 0.0;
        if let Some(bridge) = &mut self.bridge {
            bridge.prepare(pose, &projection, &mut self.bridge_parts);
            in_tunnel = bridge.camera_in_tunnel;
            exit_depth = bridge.exit_depth;
            drawables.extend(
                self.bridge_parts
                    .iter()
                    .enumerate()
                    .map(|(index, part)| Drawable {
                        depth: part.depth,
                        order: part.order,
                        item: Item::Bridge(index),
                    }),
            );
        }

        let far = lens.far * if self.light_mode { 0.6 } else { 1.0 };
        for (index, prop) in self.props.iter().enumerate() {
            let at = view.project(prop.x, prop.y, 0.0);
            if at.depth <= NEAR || at.depth >= far {
                continue;
            }
            let height = prop.kind.height() * focal / at.depth;
            // In a tunnel the scenery is only seen through the far mouth.
            if height >= SMALLEST
                && at.x > -height * 2.0
                && at.x < width + height * 2.0
                && at.y > -height
                && (!in_tunnel || at.depth > exit_depth)
            {
                drawables.push(Drawable {
                    depth: at.depth,
                    order: 0,
                    item: Item::Prop {
                        index,
                        x: at.x,
                        y: at.y,
                        height,
                    },
                });
            }
        }

        // Straight from above a gate would only hide the karts.
        let gates = if lens.pitch < 1.0 && !in_tunnel {
            self.gates.as_slice()
        } else {
            &[]
        };
        for (index, gate) in gates.iter().enumerate() {
            let (x, y) = gate.centre();
            let depth = view.depth(x, y, 0.0);
            // The camera looks down: the top of a gate gets behind it before the feet do.
            let ahead = |(x, y)| view.depth(x, y, 0.0).min(view.depth(x, y, GATE_BEAM.1)) > NEAR;
            if ahead(gate.left) && ahead(gate.right) && depth < far {
                drawables.push(Drawable {
                    depth,
                    order: 0,
                    item: Item::Gate(index),
                });
            }
        }

        for (index, v) in karts.iter().enumerate() {
            if in_tunnel && v.ground > HIDDEN_ABOVE {
                continue; // on the deck, above the roof the camera is under
            }
            let at = view.project(v.kart.x, v.kart.y, v.ground);
            if at.depth <= NEAR {
                continue;
            }
            // A kart on the bridge goes in front of its own section, behind the next one.
            let mut depth = at.depth;
            if v.ground > 0.05
                && let Some(bridge) = &self.bridge
            {
                depth -= bridge.kart_bias(pose);
            }
            drawables.push(Drawable {
                depth,
                order: 2,
                item: Item::Kart {
                    index,
                    x: at.x,
                    y: at.y,
                    depth: at.depth,
                },
            });
            if v.ghost {
                // Every other point of the trail shows.
                for &(x, y) in v.trail.iter().step_by(2) {
                    let dot = view.project(x, y, 0.25);
                    if dot.depth > NEAR {
                        drawables.push(Drawable {
                            depth: dot.depth,
                            order: 1,
                            item: Item::Dot {
                                ramp: v.ramp,
                                x: dot.x,
                                y: dot.y,
                            },
                        });
                    }
                }
            }
        }

        for p in &self.particles.items {
            let at = view.project(p.x, p.y, p.z);
            if at.depth > NEAR {
                drawables.push(Drawable {
                    depth: at.depth,
                    order: 1,
                    item: Item::Particle {
                        x: at.x,
                        y: at.y,
                        size: ((p.size * focal / at.depth) as i32).max(1),
                        colour: p.colour,
                        shape: p.shape,
                    },
                });
            }
        }

        // Far to near; the sort is stable.
        drawables.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));
        let mut labels = Vec::new();
        for drawable in &drawables {
            match drawable.item {
                Item::Bridge(index) => {
                    if let Some(bridge) = &self.bridge {
                        bridge.draw(&self.bridge_parts[index], canvas);
                    }
                }
                Item::Prop {
                    index,
                    x,
                    y,
                    height,
                } => {
                    let prop = self.props[index];
                    let fog = self.fog_at(drawable.depth);
                    let sprite = self.sprites.prop(prop.kind, height, prop.seed, fog);
                    blit_at(
                        canvas,
                        &sprite.image,
                        x - sprite.anchor.0,
                        y - sprite.anchor.1,
                    );
                }
                Item::Gate(index) => self.draw_gate(canvas, &view, &self.gates[index]),
                Item::Kart { index, x, y, depth } => {
                    self.draw_kart(canvas, pose, &karts[index], (x, y), depth, &mut labels);
                }
                Item::Dot { ramp, x, y } => {
                    let light = KART_RAMPS[ramp % KART_RAMPS.len()][2];
                    canvas.set(
                        draw::nearest(x),
                        draw::nearest(y),
                        rgb(palette().remap(self.variant)[usize::from(light)]),
                    );
                }
                Item::Particle {
                    x,
                    y,
                    size,
                    colour,
                    shape,
                } => self.draw_particle(canvas, (x, y), size, colour, shape),
            }
        }
        self.drawables = drawables;
        self.draw_air(canvas, pose, &view);
        if let Some(rays) = &self.rays {
            self.draw_rays(canvas, pose, rays);
        }
    }

    fn draw_gate(&self, canvas: &mut Surface, view: &View, gate: &Gate) {
        let (low, high) = GATE_BEAM;
        let across = (gate.right.0 - gate.left.0, gate.right.1 - gate.left.1);
        let wide = across.0.hypot(across.1);
        // A point of the gate, by the share of its width and the height.
        let at = |share: f64, z: f64| {
            let p = view.project(
                gate.left.0 + across.0 * share,
                gate.left.1 + across.1 * share,
                z,
            );
            (draw::steady(p.x), draw::steady(p.y))
        };
        let (x, y) = gate.centre();
        let fog = self.fog_at(view.depth(x, y, 0.0)) * COLOURS;
        let table = palette().fog_table(self.variant);
        let colour = |ink: Ink| rgb(table[fog + usize::from(ink)]);
        let post = GATE_POST / wide;
        let mut panel = |from: f64, to: f64, bottom: f64, top: f64, ink: Ink| {
            let corners = [at(from, bottom), at(from, top), at(to, top), at(to, bottom)];
            draw::polygon(canvas, colour(ink), &corners);
        };
        for (from, to) in [(0.0, post), (1.0 - post, 1.0)] {
            panel(from, to, 0.0, low, ink::STONE_LIGHT);
        }
        let (dark, light) = if gate.finish {
            (ink::BLACK, ink::WHITE)
        } else {
            (ink::KERB_RED, ink::WHITE)
        };
        let middle = (low + high) / 2.0;
        for block in 0..GATE_BLOCKS {
            let edge = |k: usize| k as f64 / GATE_BLOCKS as f64;
            let (from, to) = (edge(block), edge(block + 1));
            if gate.finish {
                let (above, below) = if block % 2 == 0 {
                    (dark, light)
                } else {
                    (light, dark)
                };
                panel(from, to, middle, high, above);
                panel(from, to, low, middle, below);
            } else {
                panel(
                    from,
                    to,
                    low,
                    high,
                    if block % 2 == 0 { dark } else { light },
                );
            }
        }
    }

    /// Motes that hang in the air and streak past the camera: the faster, the more and the
    /// longer. They stay put in the world, so they also tell where it is turning.
    fn draw_air(&self, canvas: &mut Surface, pose: &CameraPose, view: &View) {
        let (vx, vy) = pose.motion;
        let rush = (vx.hypot(vy) - AIR_FROM) / (AIR_FULL - AIR_FROM);
        if rush <= 0.0 || self.light_mode {
            return;
        }
        let rush = rush.min(1.0);
        let remap = palette().remap(self.variant);
        let (sin, cos) = pose.heading.sin_cos();
        let middle = f64::from(AIR_REACH) * AIR_CELL * 0.8;
        let cell = |v: f64| (v / AIR_CELL).floor() as i64;
        let (ci, cj) = (cell(pose.x + cos * middle), cell(pose.y + sin * middle));
        for i in ci - i64::from(AIR_REACH)..=ci + i64::from(AIR_REACH) {
            for j in cj - i64::from(AIR_REACH)..=cj + i64::from(AIR_REACH) {
                let noise = |k: u64| f64::from(hash_noise(i as u32, j as u32, k));
                if noise(1) > 0.04 + 0.30 * rush * rush {
                    continue;
                }
                let x = (i as f64 + noise(2)) * AIR_CELL;
                let y = (j as f64 + noise(3)) * AIR_CELL;
                let z = pose.z + 0.2 + 4.5 * noise(4);
                let now = view.project(x, y, z);
                let past = view.project(x + vx * AIR_STREAK, y + vy * AIR_STREAK, z);
                if now.depth <= NEAR || past.depth <= NEAR {
                    continue;
                }
                // Not over the kart nor over the road ahead: there it would only be in the way.
                let aside = |x: f64| ((x - view.centre.0) / view.centre.0).abs();
                if aside(now.x).min(aside(past.x)) < AIR_CLEAR {
                    continue;
                }
                let length = (now.x - past.x).hypot(now.y - past.y);
                if length < 2.0 {
                    continue;
                }
                let ink = if length > 9.0 { ink::WHITE } else { ink::MIST };
                draw::line(
                    canvas,
                    rgb(remap[usize::from(ink)]),
                    (past.x, past.y),
                    (now.x, now.y),
                    1,
                );
            }
        }
    }

    fn draw_kart(
        &mut self,
        canvas: &mut Surface,
        pose: &CameraPose,
        v: &KartVisual,
        (mut x, mut y): (f64, f64),
        depth: f64,
        labels: &mut Vec<Rect>,
    ) {
        let kart = &v.kart;
        let (focal, _) = self.projection.widened(pose.wide);
        let bearing = (kart.y - pose.y).atan2(kart.x - pose.x);
        let horizontal = (kart.x - pose.x).hypot(kart.y - pose.y);
        let elevation =
            (self.projection.lens.height + pose.z - v.ground).atan2(horizontal.max(1e-6));
        let scale = focal * VOXEL / depth;
        if v.ghost {
            let halo = self.halo(v.ramp, ((2.6 * focal / depth) as i32).max(4));
            let size = f64::from(halo.width());
            canvas.blit_add(
                halo,
                draw::nearest(x - size / 2.0),
                draw::nearest(y - size * 0.6),
            );
        }
        let shrink = 1.0 - (v.lift / LIFT_SHRINK).min(1.0) / 3.0;
        let shadow = self.sprites.shadow(
            ((1.4 * focal * shrink / depth) as i32).max(2),
            v.lift > LIFT_FAINT,
        );
        blit_at(
            canvas,
            shadow,
            x - f64::from(shadow.width()) / 2.0,
            y - f64::from(shadow.height()) / 2.0,
        );
        if v.lift > 0.0 {
            // The sprite rises on the screen; the shadow stays on the floor.
            let up = self
                .projection
                .from(pose)
                .project(kart.x, kart.y, v.ground + v.lift);
            (x, y) = (up.x, up.y);
        }
        let drift = v.drift.filter(|_| !v.ghost);
        if let Some((level, age)) = drift.as_ref().and_then(level_age)
            && age < RING_SECONDS
        {
            // On the ground, from under the kart outwards.
            let radius = (1.0 + 1.6 * age / RING_SECONDS) * focal / depth;
            let flat = elevation.sin().abs().max(0.2);
            let points: [draw::Point; 24] = std::array::from_fn(|k| {
                let (s, c) = (TAU * k as f64 / 24.0).sin_cos();
                let (px, py) = (x + c * radius, y + s * radius * flat);
                (draw::steady(px), draw::steady(py))
            });
            draw::lines(canvas, rgb(level_ink(level)), true, &points, 1);
        }
        let sprite = self
            .sprites
            .kart(v.ramp, kart.heading - bearing, elevation, scale);
        let top = draw::nearest(y - sprite.anchor.1);
        blit_at(
            canvas,
            &sprite.image,
            x - sprite.anchor.0,
            y - sprite.anchor.1,
        );
        if let Some(drift) = drift.filter(|drift| drift.active) {
            self.draw_glow(canvas, pose, v, &drift, depth);
        }
        if let Some(label) = v.label.as_deref().filter(|label| !label.is_empty()) {
            // The interface font with an outline, in the light ink of the kart.
            let (w, h) = (font::measure(label) + 2, font::GLYPH_H + 2);
            let mut area = Rect::new(draw::nearest(x) - w / 2, top - 1 - h, w, h);
            while labels.iter().any(|other| area.overlaps(other)) {
                area.y -= area.h; // karts side by side: stack
            }
            labels.push(area);
            Text::new(label)
                .ink(KART_RAMPS[v.ramp % KART_RAMPS.len()][2])
                .outline(ink::BLACK)
                .draw(canvas, area.x + 1, area.y + 1 + font::CAP_TOP);
        }
    }

    /// The rear wheels shine with the level of the charge, and flash when there is a new one.
    fn draw_glow(
        &self,
        canvas: &mut Surface,
        pose: &CameraPose,
        v: &KartVisual,
        drift: &DriftState,
        depth: f64,
    ) {
        let Some((level, age)) = level_age(drift) else {
            return;
        };
        let view = self.projection.from(pose);
        let flash = age < FLASH_SECONDS;
        let ink = if flash {
            ink::WHITE
        } else {
            glow_ink(level, drift.time)
        };
        for (x, y) in rear_wheels(&v.kart) {
            let at = view.project(x, y, v.ground + v.lift);
            if at.depth <= NEAR || at.depth >= depth {
                continue; // seen from the front, the kart itself hides them
            }
            let scale = view.focal / at.depth;
            let size = |metres: f64| ((metres * scale) as i32).max(1);
            let (w, h) = (size(0.3), size(0.2));
            let middle = (draw::nearest(at.x), draw::nearest(at.y) - (h + 1) / 2);
            let mut bar = |w, h| canvas.fill_rect(Rect::centered(middle, w, h), rgb(ink));
            bar(w, h);
            if flash {
                // A twinkle: the same light with four points.
                bar(size(0.8), size(0.05));
                bar(size(0.05), size(0.6));
            }
        }
    }

    fn draw_particle(
        &self,
        canvas: &mut Surface,
        (x, y): (f64, f64),
        size: i32,
        colour: u8,
        shape: Shape,
    ) {
        let index = if colour >= EMISSIVE {
            colour - EMISSIVE
        } else {
            palette().remap(self.variant)[usize::from(colour)]
        };
        let colour = rgb(index);
        // Too small to have a shape: a dot.
        let size = match shape {
            Shape::Cross if size >= 3 => size | 1,
            Shape::Star if size >= 3 => size.max(5) | 1,
            _ => size,
        };
        let edge = f64::from(size);
        let area = Rect::new(
            draw::steady(x - edge / 2.0 + 0.5) as i32,
            draw::steady(y - edge + 0.5) as i32,
            size,
            size,
        );
        // One across and one down, both in the middle.
        let mut bars = |long: i32, thick: i32| {
            let (off, side) = ((size - long) / 2, (size - thick) / 2);
            canvas.fill_rect(Rect::new(area.x + off, area.y + side, long, thick), colour);
            canvas.fill_rect(Rect::new(area.x + side, area.y + off, thick, long), colour);
        };
        match shape {
            Shape::Cross if size >= 3 => bars(size, (size / 3) | 1),
            Shape::Star if size >= 3 => {
                // Four thin points around a body.
                bars(size, (size / 8) | 1);
                bars((size / 2) | 1, (size / 2) | 1);
            }
            Shape::Puff if size >= 3 => bars(size, size - 2 * (size / 4).max(1)),
            _ => canvas.fill_rect(area, colour),
        }
    }

    fn draw_rays(&self, canvas: &mut Surface, pose: &CameraPose, rays: &Rays) {
        let view = self.projection.from(pose);
        let mut points = Vec::with_capacity(12);
        for (&angle, &length) in rays.angles.iter().zip(&rays.lengths) {
            let near = (length / rays.range).clamp(0.0, 1.0);
            let step = (near * (RAY_RAMP.len() - 1) as f64).round_ties_even() as usize;
            let ex = rays.x + (rays.heading + angle).cos() * length;
            let ey = rays.y + (rays.heading + angle).sin() * length;
            points.clear();
            points.extend((0..12).filter_map(|k| {
                let t = if k == 11 {
                    1.0
                } else {
                    f64::from(k) * (1.0 / 11.0)
                };
                let at = view.project(
                    rays.x + (ex - rays.x) * t,
                    rays.y + (ey - rays.y) * t,
                    0.05 + rays.ground,
                );
                (at.depth > NEAR).then_some((at.x, at.y))
            }));
            if points.len() > 1 {
                draw::lines(canvas, rgb(RAY_RAMP[step]), false, &points, 1);
            }
        }
    }

    /// The soft glow of a ghost, to be added to what is behind it.
    fn halo(&mut self, ramp: usize, size: i32) -> &Surface {
        let size = size.clamp(4, 96);
        let ramp = ramp % KART_RAMPS.len();
        let variant = self.variant;
        self.halos.entry((ramp, size)).or_insert_with(|| {
            let main = palette().remap(variant)[usize::from(KART_RAMPS[ramp][1])];
            let colour = channels(rgb(main));
            let mut halo = Surface::new(size, size);
            let half = f64::from(size) / 2.0;
            for y in 0..size {
                for x in 0..size {
                    let r = (f64::from(x) + 0.5 - half).hypot(f64::from(y) + 0.5 - half) / half;
                    if r < 1.0 {
                        let glow = (-3.0 * r * r).exp();
                        let [red, green, blue] = colour.map(|c| (glow * c * 0.55) as u8);
                        halo.set(x, y, u32::from_be_bytes([0, red, green, blue]));
                    }
                }
            }
            halo
        })
    }
}

fn row_step(light_mode: bool) -> usize {
    if light_mode { 2 } else { 1 }
}

/// Where the two rear wheels touch the ground.
fn rear_wheels(kart: &KartState) -> [(f64, f64); 2] {
    let (s, c) = kart.heading.sin_cos();
    [-1.0, 1.0].map(|side| {
        (
            kart.x - c * 0.7 + side * -s * 0.5,
            kart.y - s * 0.7 + side * c * 0.5,
        )
    })
}

/// Copy with the corner at a point given in fractions of pixel.
fn blit_at(canvas: &mut Surface, picture: &Surface, x: f64, y: f64) {
    canvas.blit(picture, draw::nearest(x), draw::nearest(y));
}

#[cfg(test)]
mod tests {
    use kart_core::kart::DT;
    use kart_core::tracksets::{resolve_track, showcase_track};

    use super::*;
    use crate::camera::{CHASE, Camera, CameraKind};
    use crate::palette::kart_ink;
    use crate::sparks::{DULL, LEVEL_INKS, LEVELS};

    fn harbor() -> Arc<Track> {
        showcase_track("harbor").unwrap()
    }

    fn world() -> WorldRenderer {
        WorldRenderer::new(harbor(), CHASE, Variant::Day, false, 0)
    }

    fn kart_at(track: &Track, s: f64) -> KartState {
        let (x, y, heading) = track.pose_at(s, 0.0);
        KartState::at(x, y, heading)
    }

    fn pose_of(x: f64, y: f64, heading: f64) -> CameraPose {
        CameraPose {
            x,
            y,
            heading,
            ..CameraPose::default()
        }
    }

    fn frame(world: &mut WorldRenderer, pose: &CameraPose, karts: &[KartVisual]) -> Surface {
        let mut canvas = Surface::new(CANVAS_W, CANVAS_H);
        world.render(&mut canvas, pose, karts, 0.0);
        canvas
    }

    /// The chase camera settled behind a kart that stands still.
    fn settled(track: &Track, kart: &KartState) -> CameraPose {
        let mut camera = Camera::new(CameraKind::Chase);
        let mut pose = camera.update(kart, DT, track);
        for _ in 0..59 {
            pose = camera.update(kart, DT, track);
        }
        pose
    }

    // -- the floor texture and the scenery -------------------------------------------------

    #[test]
    fn the_texture_paints_the_road_the_grass_the_start_line_and_the_kerbs() {
        let track = harbor();
        let texture = crate::texture::build_floor_texture(&track, 0);
        let at = |s: f64, lateral: f64| {
            let (x, y, _) = track.pose_at(s, lateral);
            texture.sample(x, y)
        };
        let hw = track.half_width;
        let road = [ink::ASPHALT, ink::ASPHALT_LIGHT, ink::ASPHALT_DARK];
        assert!(road.contains(&at(300.0, 1.0)));
        let grass = [
            ink::GRASS,
            ink::GRASS_LIGHT,
            ink::GRASS_DARK,
            ink::LEAF_LIGHT,
        ];
        assert!(grass.contains(&at(300.0, hw + 30.0)));
        let line: Vec<Ink> = (0..9)
            .map(|k| at(0.2, -hw + 0.5 + f64::from(k) * (2.0 * hw - 1.0) / 8.0))
            .collect();
        assert!(line.contains(&ink::BLACK) && line.contains(&ink::WHITE));
        let corner = (0..track.len())
            .max_by(|&a, &b| {
                track.curvature[a]
                    .abs()
                    .total_cmp(&track.curvature[b].abs())
            })
            .unwrap();
        let outside = -1.0f64.copysign(track.curvature[corner]);
        let kerb = at(track.s[corner], outside * (hw + 0.4));
        assert!([ink::KERB_RED, ink::WHITE, ink::RED, ink::MIST].contains(&kerb));
    }

    #[test]
    fn mipmaps_halve_and_stay_in_the_palette_and_a_stamp_paints_a_disc() {
        let track = harbor();
        let mut texture = crate::texture::build_floor_texture(&track, 0);
        assert!(texture.levels.len() > 4);
        for pair in texture.levels.windows(2) {
            assert_eq!(pair[1].width, pair[0].width / 2);
            assert_eq!(pair[1].height, pair[0].height / 2);
        }
        assert!(
            texture
                .levels
                .iter()
                .all(|m| m.texels.iter().all(|&t| t < 64))
        );
        let (x, y, _) = track.pose_at(100.0, 0.0);
        texture.stamp(x, y, 0.5, ink::PINK, 1.0);
        assert_eq!(texture.sample(x, y), ink::PINK);
    }

    #[test]
    fn scenery_stays_off_the_road() {
        let track = harbor();
        let props = place_props(&track, 0);
        assert!(props.len() > 50);
        for prop in props {
            assert!(track.locate(prop.x, prop.y).lateral.abs() > track.half_width);
        }
    }

    // -- the whole frame ---------------------------------------------------------------------

    #[test]
    fn a_frame_shows_the_kart_over_the_floor() {
        let mut world = world();
        let kart = kart_at(world.track(), 100.0);
        let pose = settled(world.track(), &kart);
        let shown = frame(
            &mut world,
            &pose,
            &[KartVisual {
                kart,
                ..KartVisual::default()
            }],
        );
        let orange = rgb(kart_ink(0));
        assert!((120..170).any(|y| (120..200).any(|x| shown.get(x, y) == orange)));
    }

    #[test]
    fn sunset_and_night_change_the_colours_of_the_same_frame() {
        let mut world = world();
        let (x, y, heading) = world.track().pose_at(50.0, 0.0);
        let pose = pose_of(x, y, heading);
        let day = frame(&mut world, &pose, &[]);
        for variant in [Variant::Sunset, Variant::Night] {
            world.set_variant(variant);
            let other = frame(&mut world, &pose, &[]);
            let changed = day
                .pixels
                .iter()
                .zip(&other.pixels)
                .filter(|(a, b)| a != b)
                .count();
            assert!(changed > day.pixels.len() / 2, "{variant:?}");
            assert_ne!(day.get(0, 0), other.get(0, 0));
        }
    }

    // -- skid marks and the air --------------------------------------------------------------

    /// Whether one frame of sliding sideways changes the floor around the rear wheels.
    fn marks_after_a_skid(lift: f64) -> bool {
        let mut world = world();
        let mut kart = kart_at(world.track(), 400.0);
        let (s, c) = kart.heading.sin_cos();
        (kart.vx, kart.vy) = (-s * 5.0, c * 5.0);
        let before = world.texture.base().texels.clone();
        world.update_effects(
            &[KartVisual {
                kart,
                lift,
                ..KartVisual::default()
            }],
            DT,
        );
        let after = &world.texture.base().texels;
        let changed: Vec<Ink> = before
            .iter()
            .zip(after)
            .filter(|(a, b)| a != b)
            .map(|(_, &b)| b)
            .collect();
        assert!(changed.iter().all(|&t| t == ink::ASPHALT_DARK));
        !changed.is_empty()
    }

    #[test]
    fn skidding_leaves_marks_on_the_asphalt_but_not_from_the_air() {
        assert!(marks_after_a_skid(0.0));
        assert!(!marks_after_a_skid(0.3));
    }

    #[test]
    fn on_a_bridge_a_drift_sparks_at_deck_height_and_marks_nothing_below() {
        let mut world = world();
        let deck = 3.0;
        let mut kart = kart_at(world.track(), 400.0);
        let (s, c) = kart.heading.sin_cos();
        // Fast ahead and sliding sideways.
        (kart.vx, kart.vy) = (c * 20.0 - s * 5.0, s * 20.0 + c * 5.0);
        let drift = DriftState {
            active: true,
            direction: 1.0,
            time: 1.5,
            ..DriftState::default()
        };
        let before = world.texture.base().texels.clone();
        for _ in 0..40 {
            world.update_effects(
                &[KartVisual {
                    kart,
                    drift: Some(drift),
                    ground: deck,
                    ..KartVisual::default()
                }],
                DT,
            );
        }
        assert!(!world.particles.items.is_empty());
        assert!(world.particles.items.iter().all(|p| p.z >= deck - 0.01));
        assert!(world.texture.base().texels == before);
    }

    #[test]
    fn a_lifted_kart_rises_and_its_shadow_stays_fainter_on_the_floor() {
        let mut world = world();
        let kart = kart_at(world.track(), 100.0);
        let pose = settled(world.track(), &kart);
        let visual = |lift| KartVisual {
            kart,
            lift,
            ..KartVisual::default()
        };
        // Rows with the orange of the body, in the middle of the screen (cones are orange too).
        let body = |shown: &Surface| {
            let rows: Vec<i32> = (90..CANVAS_H)
                .filter(|&y| shown.row(y)[120..200].contains(&rgb(kart_ink(0))))
                .collect();
            (rows[0], rows[rows.len() - 1])
        };
        let ground = body(&frame(&mut world, &pose, &[visual(0.0)]));
        let air_frame = frame(&mut world, &pose, &[visual(0.5)]);
        let air = body(&air_frame);
        assert!(air.0 < ground.0 - 2 && air.1 < ground.1 - 2);
        // There is still a shadow where the kart would stand.
        let sy = world
            .projection()
            .from(&pose)
            .project(kart.x, kart.y, 0.0)
            .y as i32;
        let bare = frame(&mut world, &pose, &[]);
        let black = rgb(ink::BLACK);
        let dark = |shown: &Surface| {
            (sy - 1..=sy + 1)
                .map(|y| shown.row(y).iter().filter(|&&p| p == black).count())
                .sum::<usize>()
        };
        assert!(dark(&air_frame) > dark(&bare));
    }

    // -- particles ---------------------------------------------------------------------------

    #[test]
    fn particles_are_limited_fall_and_die() {
        let mut particles = Particles::default();
        for _ in 0..MAX_PARTICLES + 30 {
            particles.emit(Particle {
                z: 0.1,
                vx: 1.0,
                life: 0.1,
                gravity: 9.0,
                ..Particle::default()
            });
        }
        assert_eq!(particles.items.len(), 220);
        particles.update(0.05);
        assert!(particles.items[0].x > 0.0 && particles.items[0].vz < 0.0);
        particles.update(0.01);
        assert!(particles.items.iter().all(|p| p.z >= 0.0));
        particles.update(0.05);
        assert!(particles.items.is_empty());
    }

    // -- drift sparks and flame ----------------------------------------------------------------

    /// A drift in the middle of a sweep with about this charge.
    fn sweeping(charge: f64) -> DriftState {
        let mut drift = DriftState {
            active: true,
            direction: 1.0,
            ..DriftState::default()
        };
        let cfg = drift.params;
        drift.time = cfg.charge_delay + charge * (cfg.full_time - cfg.charge_delay);
        drift
    }

    /// A drift in the push after a release, `level` of it left.
    fn pushing(level: f64) -> DriftState {
        let mut drift = DriftState::default();
        drift.push_total = drift.params.boost_time;
        drift.push_left = drift.push_total * level;
        drift.push_speed = drift.params.boost_speed;
        drift
    }

    struct Rig {
        world: WorldRenderer,
        kart: KartState,
    }

    impl Rig {
        fn new(variant: Variant) -> Self {
            let world = WorldRenderer::new(harbor(), CHASE, variant, false, 0);
            let mut kart = kart_at(world.track(), 100.0);
            (kart.vx, kart.vy) = (kart.heading.cos() * 16.0, kart.heading.sin() * 16.0);
            Self { world, kart }
        }

        fn visual(&self, drift: DriftState, lift: f64) -> KartVisual {
            KartVisual {
                kart: self.kart,
                drift: Some(drift),
                lift,
                ..KartVisual::default()
            }
        }

        fn run(&mut self, drift: DriftState, frames: usize, lift: f64) {
            let visual = self.visual(drift, lift);
            for _ in 0..frames {
                self.world.update_effects(std::slice::from_ref(&visual), DT);
            }
        }

        /// The push of these tests has already had its burst.
        fn flashed(&mut self) {
            let seen = Seen {
                push: Some(0),
                level: 0,
            };
            self.world.drifts_seen.insert(0, seen);
        }

        /// The glowing particles emitted so far.
        fn sparks(&self) -> Vec<Particle> {
            let emitted = self.world.particles.emitted.iter();
            emitted.filter(|p| p.colour >= EMISSIVE).copied().collect()
        }
    }

    fn mean(values: impl Iterator<Item = f64>) -> f64 {
        let all: Vec<f64> = values.collect();
        all.iter().sum::<f64>() / all.len() as f64
    }

    #[test]
    fn sparks_get_more_and_bigger_and_change_with_the_level() {
        let runs: Vec<Vec<Particle>> = [0.1, 0.4, 0.7, 1.0]
            .into_iter()
            .map(|charge| {
                let mut rig = Rig::new(Variant::Day);
                rig.run(sweeping(charge), 240, 0.0);
                rig.sparks()
            })
            .collect();
        for pair in runs.windows(2) {
            assert!(pair[0].len() <= pair[1].len());
            assert!(mean(pair[0].iter().map(|p| p.size)) <= mean(pair[1].iter().map(|p| p.size)));
        }
        assert!(runs[3].len() > 3 * runs[0].len());
        assert!(mean(runs[3].iter().map(|p| p.size)) > 1.5 * mean(runs[0].iter().map(|p| p.size)));
        // The colour and the shape are those of the level.
        for (run, level) in runs.iter().zip([1, 1, 2, LEVELS]) {
            assert!(run.iter().all(|p| p.shape == shape_of(level)));
            let inks = LEVEL_INKS[level - 1].map(emissive);
            assert!(run.iter().all(|p| inks.contains(&p.colour)));
        }
    }

    #[test]
    fn the_dead_zone_has_hardly_any_sparks_and_dull_ones() {
        let mut weak = Rig::new(Variant::Day);
        let drift = DriftState {
            time: 0.05,
            ..sweeping(0.0)
        };
        assert_eq!(drift.charge(), 0.0);
        weak.run(drift, 240, 0.0);
        let mut full = Rig::new(Variant::Day);
        full.run(sweeping(1.0), 240, 0.0);
        assert!((weak.sparks().len() as f64) < 0.15 * full.sparks().len() as f64);
        assert!(
            weak.sparks()
                .iter()
                .all(|p| p.colour == emissive(DULL) && p.shape == Shape::Dot)
        );
    }

    #[test]
    fn the_spark_rate_does_not_depend_on_the_frame_rate() {
        let (mut slow, mut fast) = (Rig::new(Variant::Day), Rig::new(Variant::Day));
        let visual = slow.visual(sweeping(0.8), 0.0);
        for _ in 0..120 {
            slow.world
                .update_effects(std::slice::from_ref(&visual), 1.0 / 30.0);
        }
        fast.run(sweeping(0.8), 240, 0.0);
        let ratio = slow.sparks().len() as f64 / fast.sparks().len() as f64;
        assert!((ratio - 1.0).abs() < 0.2, "{ratio}");
    }

    #[test]
    fn there_are_no_sparks_in_the_air() {
        let mut rig = Rig::new(Variant::Day);
        rig.run(sweeping(1.0), 60, 0.3);
        assert!(rig.sparks().is_empty());
        rig.run(sweeping(1.0), 60, 0.0);
        assert!(!rig.sparks().is_empty());
    }

    #[test]
    fn the_flame_follows_the_push_left_and_dies_with_it() {
        let runs: Vec<Vec<Particle>> = [0.25, 0.5, 1.0]
            .into_iter()
            .map(|level| {
                let mut rig = Rig::new(Variant::Day);
                rig.flashed(); // without the burst of the release
                rig.run(pushing(level), 240, 0.0);
                rig.sparks().into_iter().filter(|p| p.vz == 0.2).collect()
            })
            .collect();
        let count: Vec<f64> = runs.iter().map(|r| r.len() as f64).collect();
        assert!(count[0] > 0.0 && count[2] > 2.0 * count[0]);
        assert!((count[1] / count[2] - 0.5).abs() < 0.25);
        assert!((count[0] / count[2] - 0.25).abs() < 0.2);
        for pair in runs.windows(2) {
            assert!(mean(pair[0].iter().map(|p| p.size)) <= mean(pair[1].iter().map(|p| p.size)));
        }
        let mut over = Rig::new(Variant::Day);
        over.run(pushing(0.0), 120, 0.0);
        assert!(over.sparks().is_empty());
    }

    #[test]
    fn a_release_bursts_once_and_the_flame_starts_behind_the_bumper() {
        let mut rig = Rig::new(Variant::Day);
        rig.run(pushing(1.0), 120, 0.0);
        let burst = |p: &&Particle| p.gravity == BURST_GRAVITY;
        assert_eq!(rig.sparks().iter().filter(burst).count(), BURST[LEVELS]);
        let (s, c) = rig.kart.heading.sin_cos();
        for p in rig.sparks().iter().filter(|p| p.vz == 0.2) {
            assert!((p.x - rig.kart.x) * c + (p.y - rig.kart.y) * s < -0.9);
        }
    }

    #[test]
    fn what_follows_a_release_has_the_colour_that_was_won() {
        for (charge, level) in [(0.2, 1), (0.6, 2), (1.0, LEVELS)] {
            let mut rig = Rig::new(Variant::Day);
            let mut drift = pushing(1.0);
            drift.push_speed *= charge;
            rig.run(drift, 30, 0.0);
            let inks = LEVEL_INKS[level - 1].map(emissive);
            assert!(rig.sparks().len() > 30);
            assert!(rig.sparks().iter().all(|p| inks.contains(&p.colour)));
        }
    }

    #[test]
    fn a_lost_sweep_leaves_grey_smoke_and_a_released_one_does_not() {
        let after = |drift: DriftState| {
            let mut rig = Rig::new(Variant::Day);
            rig.kart.vx *= 0.4;
            rig.kart.vy *= 0.4;
            rig.run(sweeping(0.5), 1, 0.0);
            rig.world.particles.emitted.clear();
            rig.run(drift, 30, 0.0);
            let grey = |p: &&Particle| [ink::STONE, ink::STONE_LIGHT].contains(&p.colour);
            rig.world.particles.emitted.iter().filter(grey).count()
        };
        let lost = DriftState {
            armed: false,
            ..DriftState::default()
        };
        assert_eq!(after(lost), SMOKE);
        assert_eq!(after(pushing(0.5)), 0);
        // Let go before there was anything to win or lose.
        assert_eq!(after(DriftState::default()), 0);
    }

    /// Pixels of these inks around the kart.
    fn shine(world: &mut WorldRenderer, visual: &KartVisual, inks: &[Ink]) -> usize {
        let pose = settled(world.track(), &visual.kart);
        let shown = frame(world, &pose, std::slice::from_ref(visual));
        let area = (110..CANVAS_H).flat_map(|y| (110..210).map(move |x| (x, y)));
        area.filter(|&(x, y)| inks.iter().any(|&ink| shown.get(x, y) == rgb(ink)))
            .count()
    }

    #[test]
    fn a_new_level_opens_a_ring_and_then_the_wheels_keep_shining() {
        let mut rig = Rig::new(Variant::Night);
        for (charge, level) in [(1e-3, 1), (0.46, 2), (1.0, LEVELS)] {
            let inks = LEVEL_INKS[level - 1];
            let start = rig.visual(sweeping(charge), 0.0);
            let mut later = sweeping(charge);
            later.time += 0.5;
            let later = rig.visual(later, 0.0);
            let (ring, wheels) = (
                shine(&mut rig.world, &start, &inks[..1]),
                shine(&mut rig.world, &later, &inks),
            );
            assert!(wheels > 20, "level {level}: {wheels} pixels of light");
            assert!(ring > 40, "level {level}: {ring} pixels of ring");
        }
        let none = rig.visual(DriftState::default(), 0.0);
        assert_eq!(shine(&mut rig.world, &none, &[43, 53]), 0);
    }

    #[test]
    fn a_blow_throws_sparks_from_where_it_was() {
        let mut rig = Rig::new(Variant::Day);
        rig.world.strike((3.0, 4.0, 1.0), 0.2);
        let soft = rig.sparks().len();
        assert!(
            rig.sparks()
                .iter()
                .all(|p| (p.x, p.y) == (3.0, 4.0) && p.z > 1.0)
        );
        rig.world.strike((3.0, 4.0, 1.0), 1.0);
        assert!(rig.sparks().len() > 2 * soft);
        rig.world.forget_effects();
        assert!(rig.world.particles.items.is_empty());
    }

    #[test]
    fn frames_with_sparks_and_flame_keep_to_the_palette() {
        for variant in Variant::ALL {
            let mut rig = Rig::new(variant);
            let pose = pose_of(rig.kart.x - 6.0, rig.kart.y, rig.kart.heading);
            for drift in [sweeping(1.0), pushing(1.0)] {
                for _ in 0..40 {
                    rig.kart.x += rig.kart.vx * DT;
                    rig.kart.y += rig.kart.vy * DT;
                    rig.run(drift, 1, 0.0);
                }
                let visual = rig.visual(drift, 0.0);
                let shown = frame(&mut rig.world, &pose, std::slice::from_ref(&visual));
                assert!(shown.pixels.iter().all(|p| palette().rgb.contains(p)));
            }
            assert!(!rig.sparks().is_empty());
        }
    }

    #[test]
    fn sparks_glow_at_dusk_and_at_night() {
        for variant in [Variant::Sunset, Variant::Night] {
            let world = WorldRenderer::new(harbor(), CHASE, variant, false, 0);
            let spark = ink::YELLOW;
            let mut canvas = Surface::new(CANVAS_W, CANVAS_H);
            world.draw_particle(&mut canvas, (10.0, 10.0), 3, emissive(spark), Shape::Dot);
            assert_eq!(canvas.get(10, 9), rgb(spark));
            world.draw_particle(&mut canvas, (10.0, 10.0), 3, spark, Shape::Dot);
            assert_ne!(canvas.get(10, 9), rgb(spark));
        }
    }

    // -- a level crossing --------------------------------------------------------------------

    fn eight() -> Arc<Track> {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tracks/ocho.json");
        resolve_track(file).unwrap()
    }

    /// Distance to the nearest part of the whole centerline (both roads).
    fn distance_to_track(track: &Track, x: f64, y: f64) -> f64 {
        (0..track.len())
            .map(|i| {
                let ([ax, ay], [dx, dy]) = (track.points[i], track.segment_dirs[i]);
                let along = ((x - ax) * dx + (y - ay) * dy).clamp(0.0, track.segment_lengths[i]);
                (x - ax - dx * along).hypot(y - ay - dy * along)
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Both roads around the crossing are one surface in the texture, with the lines and the
    /// kerbs on the outline of the two. Without its bridge, which covers one of them.
    #[test]
    fn a_flat_crossing_is_plain_asphalt_with_lines_on_the_outline_of_both_roads() {
        let mut track = (*eight()).clone();
        track.levels = None;
        let texture = crate::texture::build_floor_texture(&track, track.decoration_seed);
        let crossing = track.crossings[0];
        let hw = track.half_width;
        let road = [ink::ASPHALT, ink::ASPHALT_LIGHT, ink::ASPHALT_DARK];
        // The line along the middle stops before the other road.
        let dash = |x: f64, y: f64, d: f64| {
            d < 0.5 && (x - crossing.x).hypot(y - crossing.y) > track.width
        };
        let (mut inside, mut lines) = (0, 0);
        for i in -90..90 {
            for j in -90..90 {
                let x = crossing.x + f64::from(i) * 0.5;
                let y = crossing.y + f64::from(j) * 0.5;
                let (d, texel) = (distance_to_track(&track, x, y), texture.sample(x, y));
                if texel == ink::MIST && dash(x, y, d) {
                    continue;
                }
                if d < hw - 1.0 {
                    inside += 1;
                    assert!(road.contains(&texel), "{texel} on the road at {x}, {y}");
                }
                if texel == ink::WHITE && d < hw {
                    lines += 1;
                    assert!(d > hw - 0.7, "a line in the middle of the road at {x}, {y}");
                }
                if [ink::KERB_RED, ink::RED, ink::MIST].contains(&texel) {
                    // The blocks of the edge start right at it: within a texel.
                    let edge = hw - 1.0 / texture.tpm;
                    assert!(d > edge, "a kerb on the road at {x}, {y}: {d}");
                }
                if d > hw + 4.0 {
                    assert!(texel != ink::ASPHALT && texel != ink::WHITE);
                }
            }
        }
        assert!(inside > 700 && lines > 100, "{inside} {lines}");
    }

    #[test]
    fn scenery_stays_off_both_roads_of_a_crossing() {
        let track = eight();
        let props = place_props(&track, track.decoration_seed);
        assert!(props.len() > 50);
        for prop in props {
            assert!(distance_to_track(&track, prop.x, prop.y) > track.half_width + 1.0);
        }
    }
}
