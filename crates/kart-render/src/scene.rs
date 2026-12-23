//! The pseudo-3D world at 320x180: sky, floor, scenery, karts and particles.
//!
//! [`WorldRenderer::render`] draws one frame on the canvas it is given and returns how long each
//! part took (for the diagnostics overlay). Floor and sky go into a buffer of palette indices;
//! sprites are then drawn far to near on the colours.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use kart_core::drift::DriftState;
use kart_core::kart::KartState;
use kart_core::math::modulo;
use kart_core::rng::Rng;
use kart_core::track::Track;

use crate::bridge::{BridgePart, BridgeRenderer};
use crate::camera::{CameraPose, Lens, Projection};
use crate::draw;
use crate::floor::FloorRenderer;
use crate::font;
use crate::palette::{Ink, KART_RAMPS, RAY_RAMP, Variant, channels, ink, palette, rgb};
use crate::rect::Rect;
use crate::sky::Sky;
use crate::sparks::{
    EMISSIVE, blink_ink, emissive, flame_spec, heat_ink, spark_spec, stochastic_count,
};
use crate::sprites::{PropKind, SpriteBank, VOXEL};
use crate::surface::Surface;
use crate::texture::{FloorTexture, SUN, paint_floor};
use crate::ui::Text;
use crate::visual::KartVisual;
use crate::{CANVAS_H, CANVAS_SIZE, CANVAS_W};

/// Nothing is drawn closer than this to the camera (m).
const NEAR: f64 = 0.8;
/// Lateral speed above which tyres leave marks (m/s).
const SKID_SPEED: f64 = 1.6;
const MAX_PARTICLES: usize = 220;
/// (m/s²)
const SPARK_GRAVITY: f64 = 9.0;
/// Above this height the shadow turns faint (m).
const LIFT_FAINT: f64 = 0.15;
/// The shadow has shrunk by a third at this height (m).
const LIFT_SHRINK: f64 = 0.5;
/// On a road higher than this (m) tyres leave no marks on the floor texture.
const MARKS_BELOW: f64 = 0.15;
/// In a tunnel, karts on a road higher than this are hidden by the deck (m).
const HIDDEN_ABOVE: f64 = 0.5;

/// An item of scenery standing beside the road.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prop {
    pub kind: PropKind,
    pub x: f64,
    pub y: f64,
    pub seed: u32,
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

    let n = track.len();
    let bend = |i: usize| track.curvature[i].abs();
    for i in 0..n {
        if bend(i) <= 1.0 / 40.0 || (0..31).any(|k| bend((i + n * 15 + k - 15) % n) > bend(i)) {
            continue; // not the apex of a corner
        }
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
    },
}

#[derive(Clone, Copy, Debug)]
struct Drawable {
    depth: f64,
    /// Among equals: bridge and scenery, then dots and particles, then karts.
    order: i32,
    item: Item,
}

pub struct WorldRenderer {
    track: Arc<Track>,
    pub texture: FloorTexture,
    pub props: Vec<Prop>,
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
    /// The last push of each kart that was already flashed.
    pushes_seen: HashMap<usize, u32>,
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
            pushes_seen: HashMap::new(),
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
            if grounded && v.on_grass && speed.abs() > 3.0 && rng.random() < 0.6 * rate {
                let (x, y) = rear[rng.integers(2) as usize];
                self.particles.emit(Particle {
                    x,
                    y,
                    z: 0.1 + g,
                    vx: -c * speed * 0.2,
                    vy: -s * speed * 0.2,
                    vz: 1.2,
                    life: 0.6,
                    colour: ink::BROWN,
                    size: 0.35,
                    gravity: 0.0,
                });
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
                    gravity: 0.0,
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

    /// Skid marks and sparks that heat up with the charge while drifting; a short flash and an
    /// exhaust flame that cools with the push after the release. Everything glows, so the night
    /// does not dim it.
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
        if drift.active && v.lift <= 0.0 {
            // A drift always leaves marks.
            if g <= MARKS_BELOW && kart.lateral_speed().abs() <= SKID_SPEED {
                for (x, y) in rear {
                    self.texture.stamp(x, y, 0.14, ink::ASPHALT_DARK, 1.0);
                }
            }
            let charge = drift.charge();
            let spec = spark_spec(charge);
            for _ in 0..stochastic_count(spec.rate * dt * rate, rng.random()) {
                let (x, y) = rear[rng.integers(2) as usize];
                let back = spec.reach * rng.uniform(0.6, 1.5);
                let side = drift.direction * rng.uniform(-1.0, 3.0);
                let spark = blink_ink(charge, drift.time, rng.random());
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
                });
            }
        }
        if !drift.pushing() {
            return;
        }
        let heat = (drift.push_speed / drift.params.boost_speed.max(1e-9)).min(1.0);
        if self.pushes_seen.get(&index) != Some(&drift.push_id) {
            // The first frame of this push.
            self.pushes_seen.insert(index, drift.push_id);
            for (x, y) in rear {
                for _ in 0..3 {
                    let vx = -c * rng.uniform(2.0, 7.0) + rng.normal() * 1.5;
                    let vy = -s * rng.uniform(2.0, 7.0) + rng.normal() * 1.5;
                    let vz = rng.uniform(0.5, 2.0);
                    let spark = heat_ink(0.5 + 0.5 * heat, rng.random());
                    self.particles.emit(Particle {
                        x,
                        y,
                        z: 0.2 + g,
                        vx,
                        vy,
                        vz,
                        life: 0.3,
                        colour: emissive(spark),
                        size: 0.15,
                        gravity: 4.0,
                    });
                }
            }
        }
        let flame = flame_spec(drift.push_level(), heat);
        for _ in 0..stochastic_count(flame.rate * dt * rate, rng.random()) {
            let back = 1.35 + rng.uniform(0.0, 0.2); // behind the bumper, so it never hides it
            let x = kart.x - c * back + rng.normal() * 0.12;
            let y = kart.y - s * back + rng.normal() * 0.12;
            let life = flame.life * rng.uniform(0.7, 1.3);
            let spark = heat_ink(flame.heat, rng.random());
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
                gravity: 0.0,
            });
        }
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

    fn draw_sprites(&mut self, canvas: &mut Surface, pose: &CameraPose, karts: &[KartVisual]) {
        let projection = self.projection;
        let (lens, focal) = (projection.lens, projection.focal);
        let view = projection.from(pose);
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
            if height >= 2.0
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
                    let sprite = self.sprites.prop(prop.kind, height, prop.seed);
                    blit_at(
                        canvas,
                        &sprite.image,
                        x - sprite.anchor.0,
                        y - sprite.anchor.1,
                    );
                }
                Item::Kart { index, x, y, depth } => {
                    self.draw_kart(canvas, pose, &karts[index], (x, y), depth, &mut labels);
                }
                Item::Dot { ramp, x, y } => {
                    let light = KART_RAMPS[ramp % KART_RAMPS.len()][2];
                    canvas.set(
                        x.round_ties_even() as i32,
                        y.round_ties_even() as i32,
                        rgb(palette().remap(self.variant)[usize::from(light)]),
                    );
                }
                Item::Particle { x, y, size, colour } => {
                    self.draw_particle(canvas, (x, y), size, colour);
                }
            }
        }
        self.drawables = drawables;
        if let Some(rays) = &self.rays {
            self.draw_rays(canvas, pose, rays);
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
        let focal = self.projection.focal;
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
                (x - size / 2.0).round_ties_even() as i32,
                (y - size * 0.6).round_ties_even() as i32,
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
        let sprite = self
            .sprites
            .kart(v.ramp, kart.heading - bearing, elevation, scale);
        let top = (y - sprite.anchor.1).round_ties_even() as i32;
        blit_at(
            canvas,
            &sprite.image,
            x - sprite.anchor.0,
            y - sprite.anchor.1,
        );
        if let Some(label) = v.label.as_deref().filter(|label| !label.is_empty()) {
            // The interface font with an outline, in the light ink of the kart.
            let (w, h) = (font::measure(label) + 2, font::GLYPH_H + 2);
            let mut area = Rect::new(x.round_ties_even() as i32 - w / 2, top - 1 - h, w, h);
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

    fn draw_particle(&self, canvas: &mut Surface, (x, y): (f64, f64), size: i32, colour: u8) {
        let index = if colour >= EMISSIVE {
            colour - EMISSIVE
        } else {
            palette().remap(self.variant)[usize::from(colour)]
        };
        let edge = f64::from(size);
        let area = Rect::new(
            (x - edge / 2.0 + 0.5) as i32,
            (y - edge + 0.5) as i32,
            size,
            size,
        );
        canvas.fill_rect(area, rgb(index));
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
    canvas.blit(
        picture,
        x.round_ties_even() as i32,
        y.round_ties_even() as i32,
    );
}
