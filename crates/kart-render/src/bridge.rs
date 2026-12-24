//! The bridge and the tunnel of a track with levels, drawn as flat polygons.
//!
//! The geometry is built once: a ring of world points every [`SECTION`] metres of the raised
//! stretch, the portals of the tunnel and the inside of the tunnel. Each frame decides which
//! strips can be seen and hands out [`BridgePart`]s, far and near halves of every section, which
//! the scene mixes with its sprites by depth: a kart on the deck, one in the tunnel and one on
//! the grass all end up in front of or behind the right sections.
//!
//! Cross section of the raised road, left to right (lateral offset, height):
//!
//! ```text
//!         cap       cap
//!        ┌──┐       ┌──┐      parapets, PARAPET high on the deck, 1.3 m thick
//!     ┌──┘  └───────┘  └──┐   deck: asphalt between the inner faces of the parapets
//!     │                    │  smooth sides of the ramps and the embankment, down to the ground
//!     columns 0 1  2     3 4 5  6 7
//! ```
//!
//! The walls of the simulation (`kart_core::levels`) stand where the parapets and the tunnel
//! walls are drawn: [`WALL_INSET`] inside the asphalt edge.

use std::sync::Arc;

use kart_core::levels::{Levels, WALL_INSET};
use kart_core::track::Track;

use crate::camera::{CameraPose, Projection, View};
use crate::draw::{self, Point};
use crate::palette::{self, Ink, Variant, ink, palette};
use crate::surface::Surface;

/// Nothing is drawn closer than this to the camera (m).
const NEAR: f64 = 0.8;
/// Length of a section of the raised road (m).
const SECTION: f64 = 4.0;
/// Height of the parapets over the deck (m).
const PARAPET: f64 = 0.9;
/// The parapet is full height from this deck height up (m).
const PARAPET_FULL: f64 = 0.8;
/// Edge lines: this far inside the inner face of the parapet (m).
const MARK_OUT: f64 = 0.45;
const MARK_WIDTH: f64 = 0.25;
/// Centre dash of every other section, from-to along it (m).
const DASH: (f64, f64) = (1.0, 3.0);
const DASH_HALF_WIDTH: f64 = 0.12;
/// Height of the lintel over a tunnel mouth (m).
const LINTEL: f64 = 0.5;
/// How far the lintel and the jambs stand out beside the opening (m).
const JAMB: f64 = 0.35;
/// Polygons reaching farther than this off screen are cut to it (px).
const FIT_MARGIN: f64 = 200.0;
/// Farther than this, pairs of sections are drawn as one of 8 m (m).
const LOD_DEPTH: f64 = 110.0;
/// The painted lines of the deck and the joints are drawn up to this depth (m).
const LINES_UNTIL: f64 = 55.0;
/// A lamp strip on the roof of the tunnel every this many segments.
const LAMP_EVERY: usize = 3;
/// Thickness of the deck, seen as a cornice that sticks out of the face (m).
const SLAB: f64 = 0.5;
/// How far the cornice sticks out (m).
const OVERHANG: f64 = 0.7;
/// Heights of the joints between courses of stone (m).
const COURSES: [f64; 3] = [1.0, 2.0, 3.0];

const LINTEL_INK: Ink = ink::STONE_LIGHT;
const WALL_INKS: [Ink; 2] = [ink::ASPHALT_DARK, ink::ASPHALT];
const ROOF_INK: Ink = ink::ASPHALT_DARK;
const LAMP_INK: Ink = ink::ASPHALT_LIGHT;

/// The ink of each part of the bridge, per light. The palette is remapped at sunset and at night
/// (an ink goes to the nearest colour of its tinted version), and the sandstone of the day falls
/// on the asphalt's colour at night: the night set uses the stones that stay lighter.
struct Inks {
    /// Two blocks that alternate every section (lit side).
    face: [Ink; 2],
    face_shade: [Ink; 2],
    joint: Ink,
    joint_shade: Ink,
    /// The underside of the cornice, in shade.
    under: Ink,
    front: Ink,
    front_shade: Ink,
    ledge: Ink,
    /// The outer face of the parapet.
    up: Ink,
    up_shade: Ink,
    cap: Ink,
    inner: Ink,
    inner_shade: Ink,
    /// Painted lines of the deck.
    line: Ink,
}

/// Blocks of sandstone; the road is dark and purple, and white where it is painted.
const DAY_INKS: Inks = Inks {
    face: [4, 3],
    face_shade: [3, 5],
    joint: 5,
    joint_shade: ink::ASPHALT_DARK,
    under: ink::ASPHALT,
    front: 4,
    front_shade: 3,
    ledge: 4,
    up: 4,
    up_shade: 3,
    cap: 4,
    inner: 3,
    inner_shade: 5,
    line: ink::MIST,
};
const NIGHT_INKS: Inks = Inks {
    face: [7, 4],
    face_shade: [4, 2],
    joint: ink::ASPHALT_DARK,
    joint_shade: ink::ASPHALT_DARK,
    under: ink::ASPHALT_DARK,
    front: 7,
    front_shade: 4,
    ledge: 9,
    up: 7,
    up_shade: 4,
    cap: 9,
    inner: 7,
    inner_shade: 2,
    line: ink::WHITE,
};

fn inks_of(variant: Variant) -> &'static Inks {
    if variant == Variant::Night {
        &NIGHT_INKS
    } else {
        &DAY_INKS
    }
}

/// Points of a ring, one every section boundary.
///
/// 0-9 the outline, left to right (ground, top of the face, caps, deck), 10-13 the two edge
/// lines, 14-19 the cornice (on the face under it, underside edge, front top; left then right)
/// and 20-25 the joints between courses of stone, left then right.
const RING: usize = 26;
type Ring = [[f64; 3]; RING];

/// The strips between two rings: the pair of ring points each one spans.
const STRIPS: [(usize, usize); 17] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (10, 11),
    (12, 13),
    // The cornice of the deck, on each side: its underside, its front and its top.
    (14, 15),
    (15, 16),
    (16, 1),
    (17, 18),
    (18, 19),
    (19, 8),
];

// Indices into `STRIPS`.
const LOW_L: usize = 0;
const UP_L: usize = 1;
const CAP_L: usize = 2;
const INNER_L: usize = 3;
const DECK_STRIP: usize = 4;
const INNER_R: usize = 5;
const CAP_R: usize = 6;
const UP_R: usize = 7;
const LOW_R: usize = 8;
const LINE_L: usize = 9;
const LINE_R: usize = 10;
const UNDER_L: usize = 11;
const FRONT_L: usize = 12;
const LEDGE_L: usize = 13;
const UNDER_R: usize = 14;
const FRONT_R: usize = 15;
const LEDGE_R: usize = 16;

// Each section is drawn in two parts. The far part (the side of the road farthest from the
// camera, then the deck and its lines) goes first and the near part (the nearer parapet and its
// outer faces) last, with the karts that are on the deck in between.
const FAR_LEFT: [usize; 10] = [
    LOW_L, UP_L, LEDGE_L, FRONT_L, UNDER_L, CAP_L, INNER_L, DECK_STRIP, LINE_L, LINE_R,
];
const FAR_RIGHT: [usize; 10] = [
    LOW_R, UP_R, LEDGE_R, FRONT_R, UNDER_R, CAP_R, INNER_R, DECK_STRIP, LINE_L, LINE_R,
];
const NEAR_LEFT: [usize; 7] = [INNER_L, CAP_L, UP_L, LOW_L, LEDGE_L, UNDER_L, FRONT_L];
const NEAR_RIGHT: [usize; 7] = [INNER_R, CAP_R, UP_R, LOW_R, LEDGE_R, UNDER_R, FRONT_R];

/// A set of strips, one bit each.
type Strips = u32;

const fn bits(strips: &[usize]) -> Strips {
    let mut set = 0;
    let mut i = 0;
    while i < strips.len() {
        set |= 1 << strips[i];
        i += 1;
    }
    set
}

fn has(set: Strips, strip: usize) -> bool {
    set >> strip & 1 != 0
}

/// The strips of the far part of a section: all but those of the near side.
const fn far_strips(far_is_left: bool) -> Strips {
    let near = if far_is_left { &NEAR_RIGHT } else { &NEAR_LEFT };
    !bits(near)
}

/// One piece of the bridge to draw, sorted by the scene with everything else: far to near by
/// `depth`, then by `order`, ties in the order handed out.
#[derive(Clone, Copy, Debug)]
pub struct BridgePart {
    pub depth: f64,
    pub order: i32,
    what: Piece,
}

#[derive(Clone, Copy, Debug)]
enum Piece {
    Interior,
    Section { index: usize, far: bool },
    Portal(usize),
}

/// What this frame decided about one section.
#[derive(Clone, Copy, Debug, Default)]
struct Section {
    show: Strips,
    /// Strips that cross the near plane.
    partial: Strips,
    far_is_left: bool,
    /// Drawn together with the next section.
    pair: bool,
    far_depth: f64,
    near_depth: f64,
}

/// The face of the embankment where the mouth of the tunnel is cut out of one of its strips.
struct Hole {
    k: usize,
    strip: usize,
    /// The opening, as fractions along the section.
    span: (f64, f64),
    /// What is left of the face: beside the opening and above it.
    pieces: Vec<[[f64; 3]; 4]>,
}

struct Portal {
    /// Which side of the upper road it opens to.
    tau: f64,
    left: (f64, f64),
    right: (f64, f64),
    /// Sections the mouth lies against (for the order of drawing).
    sections: Vec<usize>,
}

/// Geometry of one bridge and its tunnel, and the frame by frame drawing.
pub struct BridgeRenderer {
    track: Arc<Track>,
    variant: Variant,
    /// Ring points at the `count + 1` section boundaries.
    rings: Vec<Ring>,
    centre: Vec<(f64, f64)>,
    /// `(sin, cos)` of the heading of the road at every ring.
    turn: Vec<(f64, f64)>,
    heading: Vec<f64>,
    height: Vec<f64>,
    slab: Vec<f64>,
    /// Strips of each section that have any height (the foot of a ramp has none).
    ok: Vec<Strips>,
    lit_left: Vec<bool>,
    /// Centre dash of every other section.
    dashes: Vec<[[f64; 3]; 4]>,
    portals: [Portal; 2],
    holes: Vec<Hole>,
    /// Walls and roof of the tunnel, with their inks.
    interior: Vec<([[f64; 3]; 4], Ink)>,
    /// Centre of the crossing and the left normal of the upper road there.
    origin: (f64, f64),
    normal: (f64, f64),
    /// Half width of the embankment, and of the road between the parapets.
    wide: f64,
    inner: f64,
    roof: f64,
    fit_margin: f64,
    sections: Vec<Section>,
    view: View,
    /// The camera is under the deck: only what is beyond the far mouth shows of the outside.
    pub camera_in_tunnel: bool,
    /// Depth of the far mouth, while the inside of the tunnel is in view.
    pub exit_depth: f64,
}

impl BridgeRenderer {
    /// The bridge of `track`, which must have levels. `sun` is the direction shadows fall.
    ///
    /// # Panics
    /// If the track has no bridge.
    pub fn new(track: &Arc<Track>, sun: (f64, f64)) -> Self {
        let levels = track.levels.as_ref().expect("the track has a bridge");
        let wide = levels.embankment_half;
        let inner = track.half_width - WALL_INSET;

        let half = levels.reach + 1.0;
        let count = (2.0 * half / SECTION).ceil() as usize;
        let step = 2.0 * half / count as f64;
        let s: Vec<f64> = (0..=count)
            .map(|i| levels.s_over - half + step * i as f64)
            .collect();
        let poses: Vec<(f64, f64, f64)> = s.iter().map(|&s| track.pose_at(s, 0.0)).collect();
        let height: Vec<f64> = s.iter().map(|&s| levels.height_at(track, s)).collect();
        // The deck is a slab whose edge sticks out of the face, but only where the deck is high
        // enough to clear the mouth of the tunnel.
        let floor = levels.ceiling + LINTEL + 0.05;
        let slab: Vec<f64> = height
            .iter()
            .map(|&h| h - h.min((h - SLAB).max(floor)))
            .collect();
        let parapet: Vec<f64> = height
            .iter()
            .map(|&h| PARAPET * (h / PARAPET_FULL).clamp(0.0, 1.0))
            .collect();
        let rings: Vec<Ring> = (0..=count)
            .map(|i| {
                ring(
                    poses[i],
                    height[i],
                    parapet[i],
                    height[i] - slab[i],
                    wide,
                    inner,
                )
            })
            .collect();

        let ok = (0..count)
            .map(|k| {
                let either = |values: &[f64], over: f64| values[k] > over || values[k + 1] > over;
                let mut ok = !0;
                if !either(&height, 0.02) {
                    ok &= !bits(&[LOW_L, LOW_R]);
                }
                if !either(&parapet, 0.02) {
                    ok &= !bits(&[UP_L, UP_R, INNER_L, INNER_R]);
                }
                if !(slab[k] > 0.05 && slab[k + 1] > 0.05) {
                    ok &= !bits(&[UNDER_L, FRONT_L, LEDGE_L, UNDER_R, FRONT_R, LEDGE_R]);
                }
                ok
            })
            .collect();

        // Lit or shaded sides: the sun shines from the opposite way to the shadows.
        let length = sun.0.hypot(sun.1);
        let sun = (sun.0 / length, sun.1 / length);
        let turn: Vec<(f64, f64)> = poses.iter().map(|p| p.2.sin_cos()).collect();
        let lit: Vec<bool> = turn
            .iter()
            .map(|&(sin, cos)| -sin * -sun.0 + cos * -sun.1 > 0.0)
            .collect();
        let lit_left = (0..count).map(|k| lit[k] || lit[k + 1]).collect();

        let dashes = (0..count)
            .step_by(2)
            .map(|k| {
                let (a, b) = (s[k] + DASH.0, s[k] + DASH.1);
                [(a, 1.0), (b, 1.0), (b, -1.0), (a, -1.0)].map(|(along, side)| {
                    let (x, y, _) = track.pose_at(along, side * DASH_HALF_WIDTH);
                    [x, y, levels.height_at(track, along) + 0.01]
                })
            })
            .collect();

        let crossing = &levels.crossing;
        let origin = (crossing.x, crossing.y);
        let upper = track.pose_at(levels.s_over, 0.0).2;
        let normal = (-upper.sin(), upper.cos());
        let centre: Vec<(f64, f64)> = poses.iter().map(|p| (p.0, p.1)).collect();
        let (portals, interior) = tunnel(track, levels, origin, upper, &centre, wide, inner);
        let holes = holes(&portals, &rings, origin, upper, levels.ceiling);

        Self {
            track: Arc::clone(track),
            variant: Variant::Day,
            centre,
            turn,
            heading: poses.iter().map(|p| p.2).collect(),
            height,
            slab,
            ok,
            lit_left,
            dashes,
            portals,
            holes,
            interior,
            origin,
            normal,
            wide,
            inner,
            roof: levels.ceiling,
            fit_margin: FIT_MARGIN,
            sections: vec![Section::default(); count],
            view: Projection::new(1, 1, crate::camera::CHASE).from(&CameraPose::default()),
            rings,
            camera_in_tunnel: false,
            exit_depth: 0.0,
        }
    }

    /// Pick the inks of the light.
    pub fn set_variant(&mut self, variant: Variant) {
        self.variant = variant;
    }

    /// How much nearer (m) a kart on the bridge is sorted, so it goes after its own section.
    ///
    /// Looking along the road a section is 4 m long in depth; looking across it, the kart is
    /// already sorted between the far and the near part. So it follows the view direction.
    pub fn kart_bias(&self, pose: &CameraPose) -> f64 {
        let along = self.heading[self.sections.len() / 2];
        SECTION / 2.0 * (pose.heading - along).cos().abs()
    }

    /// Decide what this camera sees; `parts` is left holding what there is to draw of it.
    pub fn prepare(
        &mut self,
        pose: &CameraPose,
        projection: &Projection,
        parts: &mut Vec<BridgePart>,
    ) {
        parts.clear();
        self.view = projection.from(pose);
        let eye = self.view.eye;
        let across =
            (pose.x - self.origin.0) * self.normal.0 + (pose.y - self.origin.1) * self.normal.1;
        let levels = self.track.levels.as_ref().expect("the track has a bridge");
        self.camera_in_tunnel = eye < self.roof
            && levels.in_tunnel_zone(&self.track, pose.x, pose.y, 0.0)
            && across.abs() <= self.wide;
        let facing_a_mouth = self.portals.iter().any(|p| p.tau * across > self.wide);
        if self.camera_in_tunnel || facing_a_mouth {
            // The inside is drawn after what is beyond the far mouth (seen through it) and
            // before the karts in the tunnel; whatever stands beside the tunnel is hidden.
            self.exit_depth = self
                .portals
                .iter()
                .map(|p| {
                    let (x, y) = ((p.left.0 + p.right.0) / 2.0, (p.left.1 + p.right.1) / 2.0);
                    self.view.depth(x, y, self.roof / 2.0)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            parts.push(BridgePart {
                depth: self.exit_depth,
                order: 0,
                what: Piece::Interior,
            });
        }
        if self.camera_in_tunnel {
            return;
        }
        self.look_at_sections(pose, projection);

        for far in [true, false] {
            for (index, section) in self.sections.iter().enumerate() {
                let side = far_strips(section.far_is_left);
                let wanted = if far { side } else { !side };
                if section.show & wanted != 0 {
                    parts.push(BridgePart {
                        depth: if far {
                            section.far_depth
                        } else {
                            section.near_depth
                        },
                        order: i32::from(!far),
                        what: Piece::Section { index, far },
                    });
                }
            }
        }
        // The frames of the mouths go with their sections.
        for (number, portal) in self.portals.iter().enumerate() {
            if portal.tau * across > self.wide {
                let nearest = portal
                    .sections
                    .iter()
                    .map(|&k| self.sections[k].near_depth)
                    .fold(f64::INFINITY, f64::min);
                parts.push(BridgePart {
                    depth: if portal.sections.is_empty() {
                        0.0
                    } else {
                        nearest - 0.05
                    },
                    order: 0,
                    what: Piece::Portal(number),
                });
            }
        }
    }

    /// Which strips of which sections can be seen, how far they are and which go in pairs.
    fn look_at_sections(&mut self, pose: &CameraPose, projection: &Projection) {
        let view = self.view;
        let (width, height) = (f64::from(projection.width), f64::from(projection.height));
        // Lateral offset of the camera from the road at every ring.
        let lateral: Vec<f64> = self
            .centre
            .iter()
            .zip(&self.turn)
            .map(|(&(x, y), &(sin, cos))| -(pose.x - x) * sin + (pose.y - y) * cos)
            .collect();
        let seen_rings: Vec<[_; RING]> = self
            .rings
            .iter()
            .map(|ring| ring.map(|[x, y, z]| view.project(x, y, z)))
            .collect();

        for k in 0..self.sections.len() {
            let (from, to) = (&seen_rings[k], &seen_rings[k + 1]);
            let facing = self.facing(k, &lateral, view.eye);
            let mut section = Section::default();
            for (strip, &(a, b)) in STRIPS.iter().enumerate() {
                let corners = [from[a], from[b], to[a], to[b]];
                let low = |f: fn(&crate::camera::Projected) -> f64| {
                    corners.iter().map(f).fold(f64::INFINITY, f64::min)
                };
                let high = |f: fn(&crate::camera::Projected) -> f64| {
                    corners.iter().map(f).fold(f64::NEG_INFINITY, f64::max)
                };
                let ahead = low(|p| p.depth) > NEAR; // every corner is in front of the camera
                let partial = !ahead && high(|p| p.depth) > NEAR; // cut at the near plane
                let (x0, x1) = (low(|p| p.x), high(|p| p.x));
                let (y0, y1) = (low(|p| p.y), high(|p| p.y));
                // Less than a pixel across is nothing to draw; painted lines only nearby.
                let seen = x1 >= 0.0
                    && x0 <= width
                    && y1 >= 0.0
                    && y0 <= height
                    && (x1 - x0 >= 1.0 || y1 - y0 >= 1.0)
                    && !((strip == LINE_L || strip == LINE_R) && low(|p| p.depth) >= LINES_UNTIL);
                section.partial |= Strips::from(partial) << strip;
                section.show |= Strips::from((ahead && seen) || partial) << strip;
            }
            section.show &= self.ok[k] & facing;
            // How far each side of the section is: the farther goes first.
            let side = |first: usize| {
                let mean = |ring: &[crate::camera::Projected; RING]| {
                    (ring[first].depth + ring[first + 1].depth + ring[first + 2].depth) / 3.0
                };
                (mean(from) + mean(to)) / 2.0
            };
            let (left, right) = (side(0), side(7));
            section.far_is_left = left > right;
            section.far_depth = left.max(right);
            section.near_depth = left.min(right);
            self.sections[k] = section;
        }

        // Far away, two neighbouring sections are one polygon per strip: half the polygons for
        // a difference of less than a pixel. A pair over a mouth of the tunnel would wall it up.
        for k in (0..self.sections.len().saturating_sub(1)).step_by(2) {
            let (first, second) = (self.sections[k], self.sections[k + 1]);
            if first.near_depth > LOD_DEPTH
                && second.near_depth > LOD_DEPTH
                && first.partial == 0
                && second.partial == 0
                && !self.holes.iter().any(|h| h.k == k || h.k == k + 1)
            {
                self.sections[k] = Section {
                    show: first.show | second.show,
                    pair: true,
                    far_depth: (first.far_depth + second.far_depth) / 2.0,
                    near_depth: (first.near_depth + second.near_depth) / 2.0,
                    ..first
                };
                self.sections[k + 1].show = 0;
            }
        }
    }

    /// The strips of section `k` that face the camera.
    fn facing(&self, k: usize, lateral: &[f64], eye: f64) -> Strips {
        let both = |test: &dyn Fn(usize) -> bool| test(k) || test(k + 1);
        let left = both(&|i| lateral[i] > self.wide);
        let right = both(&|i| lateral[i] < -self.wide);
        let below = both(&|i| eye < self.height[i] - self.slab[i]);
        let over_deck = both(&|i| eye > self.height[i]);
        let over_caps = both(&|i| eye > self.rings[i][2][2]);
        let mut facing = 0;
        let mut add = |yes: bool, strips: &[usize]| {
            if yes {
                facing |= bits(strips);
            }
        };
        add(left, &[LOW_L, UP_L]);
        add(right, &[LOW_R, UP_R]);
        add(both(&|i| lateral[i] > self.wide + OVERHANG), &[FRONT_L]);
        add(both(&|i| lateral[i] < -self.wide - OVERHANG), &[FRONT_R]);
        add(left && below, &[UNDER_L]);
        add(right && below, &[UNDER_R]);
        add(both(&|i| lateral[i] < self.inner), &[INNER_L]);
        add(both(&|i| lateral[i] > -self.inner), &[INNER_R]);
        add(over_caps, &[CAP_L, CAP_R]);
        add(over_deck, &[DECK_STRIP, LINE_L, LINE_R, LEDGE_L, LEDGE_R]);
        facing
    }

    /// Paint one of the parts of the last [`Self::prepare`].
    pub fn draw(&self, part: &BridgePart, target: &mut Surface) {
        match part.what {
            Piece::Interior => {
                for (quad, ink) in &self.interior {
                    self.polygon(target, *ink, quad);
                }
            }
            Piece::Section { index, far } => self.draw_section(target, index, far),
            Piece::Portal(number) => self.draw_portal(target, number),
        }
    }

    /// The screen colour of an ink. The bridge is never fogged: a flat polygon pushed to a fog
    /// level lands on odd palette entries (an olive stone), where the floor hides that with a
    /// dither.
    fn colour(&self, ink: Ink) -> u32 {
        palette::rgb(palette().remap(self.variant)[usize::from(ink)])
    }

    /// A polygon given in world points, cut at the near plane and to the screen.
    fn polygon(&self, target: &mut Surface, ink: Ink, world: &[[f64; 3]]) {
        let mut points: Vec<Point> = clip_near(&self.view, world)
            .iter()
            .map(|&[x, y, z]| {
                let at = self.view.project(x, y, z);
                (at.x, at.y)
            })
            .collect();
        fit(
            &mut points,
            target.width(),
            target.height(),
            self.fit_margin,
        );
        if points.len() >= 3 {
            draw::polygon(target, self.colour(ink), &points);
        }
    }

    /// A one pixel line between two world points, unless it reaches behind the near plane.
    fn line(&self, target: &mut Surface, colour: u32, from: [f64; 3], to: [f64; 3]) {
        let a = self.view.project(from[0], from[1], from[2]);
        let b = self.view.project(to[0], to[1], to[2]);
        if a.depth.min(b.depth) > NEAR {
            draw::line(target, colour, (a.x, a.y), (b.x, b.y), 1);
        }
    }

    fn draw_section(&self, target: &mut Surface, k: usize, far: bool) {
        let section = &self.sections[k];
        let order: &[usize] = match (far, section.far_is_left) {
            (true, true) => &FAR_LEFT,
            (true, false) => &FAR_RIGHT,
            (false, true) => &NEAR_RIGHT,
            (false, false) => &NEAR_LEFT,
        };
        let end = if section.pair { k + 2 } else { k + 1 };
        for &strip in order {
            if !has(section.show, strip) {
                continue;
            }
            let ink = self.ink(k, strip);
            if !section.pair
                && let Some(hole) = self.holes.iter().find(|h| h.k == k && h.strip == strip)
            {
                for piece in &hole.pieces {
                    self.polygon(target, ink, piece);
                }
                self.draw_joints_around(target, hole);
                continue;
            }
            let (a, b) = STRIPS[strip];
            let (from, to) = (&self.rings[k], &self.rings[end]);
            self.polygon(target, ink, &[from[a], from[b], to[b], to[a]]);
            if (strip == LOW_L || strip == LOW_R)
                && !section.pair
                && !has(section.partial, strip)
                && section.near_depth <= LINES_UNTIL
            {
                self.draw_joints(target, k, strip == LOW_L);
            }
        }
        if far && k.is_multiple_of(2) && has(section.show, DECK_STRIP) {
            let dash = self.dashes[k / 2].map(|[x, y, z]| self.view.project(x, y, z));
            if dash.iter().all(|p| p.depth > NEAR) {
                let points = dash.map(|p| (p.x, p.y));
                draw::polygon(target, self.colour(inks_of(self.variant).line), &points);
            }
        }
    }

    fn joint_colour(&self, k: usize, left: bool) -> u32 {
        let inks = inks_of(self.variant);
        self.colour(if self.lit_left[k] == left {
            inks.joint
        } else {
            inks.joint_shade
        })
    }

    /// Joints between the blocks of the face, one up the section boundary and one along each
    /// course, so the face reads as masonry and not as one more asphalt-coloured slab.
    fn draw_joints(&self, target: &mut Surface, k: usize, left: bool) {
        let colour = self.joint_colour(k, left);
        let (near, far) = (&self.rings[k], &self.rings[k + 1]);
        let (ground, top, first) = if left { (0, 1, 20) } else { (9, 8, 23) };
        // Drawn whatever the depth: the caller has checked that the whole strip is ahead.
        let mut line = |from: [f64; 3], to: [f64; 3]| {
            let a = self.view.project(from[0], from[1], from[2]);
            let b = self.view.project(to[0], to[1], to[2]);
            draw::line(target, colour, (a.x, a.y), (b.x, b.y), 1);
        };
        if near[top][2] > 0.3 {
            line(near[ground], near[top]);
        }
        for (col, level) in (first..).zip(COURSES) {
            if near[top][2] > level + 0.15 && far[top][2] > level + 0.15 {
                line(near[col], far[col]);
            }
        }
    }

    /// The joints of a section the mouth of the tunnel is cut out of: only outside the opening.
    fn draw_joints_around(&self, target: &mut Surface, hole: &Hole) {
        if self.sections[hole.k].near_depth > LINES_UNTIL {
            return;
        }
        let left = hole.strip == LOW_L;
        let colour = self.joint_colour(hole.k, left);
        let (col, top) = if left { (0, 1) } else { (9, 8) };
        let (near, far) = (&self.rings[hole.k], &self.rings[hole.k + 1]);
        let (from, to) = (near[col], far[col]);
        let (h0, h1) = (near[top][2], far[top][2]);
        let (f_lo, f_hi) = hole.span;
        let mut line = |f0: f64, z0: f64, f1: f64, z1: f64| {
            let at = |f: f64, z: f64| {
                [
                    from[0] + (to[0] - from[0]) * f,
                    from[1] + (to[1] - from[1]) * f,
                    z,
                ]
            };
            self.line(target, colour, at(f0, z0), at(f1, z1));
        };
        if h0 > 0.3 {
            // The joint on the boundary of the section: above the opening if it is there.
            let bottom = if f_lo <= 0.0 && 0.0 < f_hi {
                self.roof
            } else {
                0.0
            };
            line(0.0, bottom, 0.0, h0);
        }
        for level in COURSES {
            if h0 > level + 0.15 && h1 > level + 0.15 {
                if level >= self.roof {
                    line(0.0, level, 1.0, level);
                } else {
                    if f_lo > 0.0 {
                        line(0.0, level, f_lo.min(1.0), level);
                    }
                    if f_hi < 1.0 {
                        line(f_hi.max(0.0), level, 1.0, level);
                    }
                }
            }
        }
    }

    fn ink(&self, k: usize, strip: usize) -> Ink {
        let inks = inks_of(self.variant);
        // The faces that look to the left of the road are lit when the left side is.
        let lit = matches!(strip, LOW_L | UP_L | INNER_R | FRONT_L) == self.lit_left[k];
        let pick = |light: Ink, shade: Ink| if lit { light } else { shade };
        match strip {
            DECK_STRIP => [ink::ASPHALT, ink::ASPHALT][k % 2],
            LINE_L | LINE_R => inks.line,
            CAP_L | CAP_R => inks.cap,
            UP_L | UP_R => pick(inks.up, inks.up_shade),
            LOW_L | LOW_R => pick(inks.face[k % 2], inks.face_shade[k % 2]),
            UNDER_L | UNDER_R => inks.under,
            FRONT_L | FRONT_R => pick(inks.front, inks.front_shade),
            LEDGE_L | LEDGE_R => inks.ledge,
            _ => pick(inks.inner, inks.inner_shade),
        }
    }

    /// The mouth of the tunnel seen from outside: lintel and jambs around the opening.
    fn draw_portal(&self, target: &mut Surface, number: usize) {
        let Portal {
            left: (ax, ay),
            right: (bx, by),
            ..
        } = self.portals[number];
        let span = (bx - ax).hypot(by - ay);
        let (dx, dy) = ((bx - ax) / span, (by - ay) / span);
        let a2 = (ax - dx * JAMB, ay - dy * JAMB);
        let b2 = (bx + dx * JAMB, by + dy * JAMB);
        let (roof, top) = (self.roof, self.roof + LINTEL);
        let mut wall = |p: (f64, f64), q: (f64, f64), bottom: f64| {
            let quad = [
                [p.0, p.1, bottom],
                [q.0, q.1, bottom],
                [q.0, q.1, top],
                [p.0, p.1, top],
            ];
            self.polygon(target, LINTEL_INK, &quad);
        };
        wall(a2, b2, roof);
        wall(a2, (ax, ay), 0.0);
        wall((bx, by), b2, 0.0);
    }
}

/// The ring of points across the road at one section boundary. `under` is the height of the
/// underside of the cornice there.
fn ring(
    (x, y, heading): (f64, f64, f64),
    height: f64,
    parapet: f64,
    under: f64,
    wide: f64,
    w: f64,
) -> Ring {
    let top = height + parapet;
    let (mark_out, mark_in) = (w - MARK_OUT, w - MARK_OUT - MARK_WIDTH);
    let ledge = wide + OVERHANG;
    let mark = height + 0.01;
    let [one, two, three] = COURSES.map(|level| level.min(height));
    // (lateral offset, height)
    let across: [(f64, f64); RING] = [
        (wide, 0.0),
        (wide, height),
        (wide, top),
        (w, top),
        (w, height),
        (-w, height),
        (-w, top),
        (-wide, top),
        (-wide, height),
        (-wide, 0.0),
        (mark_out, mark),
        (mark_in, mark),
        (-mark_in, mark),
        (-mark_out, mark),
        (wide, under),
        (ledge, under),
        (ledge, height),
        (-wide, under),
        (-ledge, under),
        (-ledge, height),
        (wide, one),
        (wide, two),
        (wide, three),
        (-wide, one),
        (-wide, two),
        (-wide, three),
    ];
    let (sin, cos) = heading.sin_cos();
    across.map(|(lat, z)| [x - sin * lat, y + cos * lat, z])
}

type Interior = Vec<([[f64; 3]; 4], Ink)>;

/// The two mouths of the tunnel (the one the lower road enters first) and its inside.
fn tunnel(
    track: &Track,
    levels: &Levels,
    (ox, oy): (f64, f64),
    upper: f64,
    centre: &[(f64, f64)],
    wide: f64,
    w: f64,
) -> ([Portal; 2], Interior) {
    let lower = track.pose_at(levels.s_under, 0.0).2;
    let (ux, uy) = (upper.cos(), upper.sin());
    let (nx, ny) = (-uy, ux); // left of the upper road
    let (lx, ly) = (lower.cos(), lower.sin());
    let (mx, my) = (-ly, lx); // left of the lower road
    let (ln, mn) = (lx * nx + ly * ny, mx * nx + my * ny);
    let roof = levels.ceiling;
    // Where the wall on side `sigma` of the tunnel meets the face on side `tau` of the bank.
    let meet = |tau: f64, sigma: f64| {
        let t = (tau * wide - sigma * w * mn) / ln;
        (
            ox + t * lx + sigma * w * mx,
            oy + t * ly + sigma * w * my,
            t,
        )
    };
    let entry = if ln > 0.0 { -1.0 } else { 1.0 };

    let along = |(px, py): (f64, f64)| (px - ox) * ux + (py - oy) * uy;
    let portals = [entry, -entry].map(|tau| {
        let (left, right) = (meet(tau, 1.0), meet(tau, -1.0));
        let (left, right) = ((left.0, left.1), (right.0, right.1));
        let lo = along(left).min(along(right)) - JAMB;
        let hi = along(left).max(along(right)) + JAMB;
        let sections = (0..centre.len() - 1)
            .filter(|&k| {
                let (a, b) = (along(centre[k]), along(centre[k + 1]));
                a.max(b) >= lo && a.min(b) <= hi
            })
            .collect();
        Portal {
            tau,
            left,
            right,
            sections,
        }
    });

    // Inside: walls and roof, cut into segments so they have some rhythm.
    let (a, b) = (meet(entry, 1.0), meet(-entry, 1.0));
    let (c, d) = (meet(entry, -1.0), meet(-entry, -1.0));
    let segments = (((b.2 - a.2).abs() / 3.0).round_ties_even() as usize).max(1);
    let mut interior = Vec::with_capacity(segments * 3);
    let lerp = |p: (f64, f64, f64), q: (f64, f64, f64), t: f64| {
        (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t)
    };
    for k in 0..segments {
        let (t0, t1) = (k as f64 / segments as f64, (k + 1) as f64 / segments as f64);
        let left = (lerp(a, b, t0), lerp(a, b, t1));
        let right = (lerp(c, d, t0), lerp(c, d, t1));
        let mouth = k == 0 || k == segments - 1; // lighter where the daylight comes in
        for (p, q) in [left, right] {
            let quad = [
                [p.0, p.1, 0.0],
                [q.0, q.1, 0.0],
                [q.0, q.1, roof],
                [p.0, p.1, roof],
            ];
            interior.push((
                quad,
                if mouth {
                    ink::ASPHALT
                } else {
                    WALL_INKS[k % 2]
                },
            ));
        }
        let quad = [left.0, left.1, right.1, right.0].map(|(x, y)| [x, y, roof]);
        let shade = if k % LAMP_EVERY == 1 {
            LAMP_INK
        } else if mouth {
            ink::ASPHALT
        } else {
            ROOF_INK
        };
        interior.push((quad, shade));
    }
    (portals, interior)
}

/// The face of the embankment with the mouths of the tunnel cut out of it.
///
/// For every section an opening touches, the strip of face is replaced by up to three polygons:
/// what is left of the opening, what is right of it and what is above it. What is behind the
/// hole (the inside of the tunnel, the world through its far mouth) then shows, instead of a
/// flat dark block that would hide it, and the kart, when the camera is close.
fn holes(
    portals: &[Portal; 2],
    rings: &[Ring],
    (ox, oy): (f64, f64),
    upper: f64,
    roof: f64,
) -> Vec<Hole> {
    let (ux, uy) = (upper.cos(), upper.sin());
    let along = |x: f64, y: f64| (x - ox) * ux + (y - oy) * uy;
    let mut holes = Vec::new();
    for portal in portals {
        let (strip, col, top) = if portal.tau > 0.0 {
            (LOW_L, 0, 1)
        } else {
            (LOW_R, 9, 8)
        };
        let (a, b) = (
            along(portal.left.0, portal.left.1),
            along(portal.right.0, portal.right.1),
        );
        let (lo, hi) = (a.min(b), a.max(b));
        for k in 0..rings.len() - 1 {
            let ([x0, y0, _], [x1, y1, _]) = (rings[k][col], rings[k + 1][col]);
            let (h0, h1) = (rings[k][top][2], rings[k + 1][top][2]);
            let (a0, a1) = (along(x0, y0), along(x1, y1));
            if (a1 - a0).abs() < 1e-9 || a0.max(a1) <= lo || a0.min(a1) >= hi {
                continue;
            }
            // A point a fraction `f` along the face, at `z` or else at the top of the face.
            let at = |f: f64, z: Option<f64>| {
                let height = h0 + (h1 - h0) * f;
                [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, z.unwrap_or(height)]
            };
            let (first, second) = ((lo - a0) / (a1 - a0), (hi - a0) / (a1 - a0));
            let (f_lo, f_hi) = (first.min(second), first.max(second));
            let mut pieces = Vec::new();
            if f_lo > 0.0 {
                // beside the opening, full height
                pieces.push([
                    at(0.0, Some(0.0)),
                    at(f_lo, Some(0.0)),
                    at(f_lo, None),
                    at(0.0, None),
                ]);
            }
            if f_hi < 1.0 {
                pieces.push([
                    at(f_hi, Some(0.0)),
                    at(1.0, Some(0.0)),
                    at(1.0, None),
                    at(f_hi, None),
                ]);
            }
            let (f0, f1) = (f_lo.max(0.0), f_hi.min(1.0));
            let above = [f0, f1].map(|f| (h0 + (h1 - h0) * f).max(roof));
            if above[0].max(above[1]) > roof + 1e-6 {
                pieces.push([
                    at(f0, Some(roof)),
                    at(f1, Some(roof)),
                    at(f1, Some(above[1])),
                    at(f0, Some(above[0])),
                ]);
            }
            holes.push(Hole {
                k,
                strip,
                span: (f_lo, f_hi),
                pieces,
            });
        }
    }
    holes
}

/// The part of a polygon in front of the near plane (Sutherland-Hodgman), in world points.
fn clip_near(view: &View, points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let depth = |p: [f64; 3]| view.depth(p[0], p[1], p[2]);
    let mut out = Vec::with_capacity(points.len() + 1);
    for (i, &a) in points.iter().enumerate() {
        let b = points[(i + 1) % points.len()];
        let (da, db) = (depth(a), depth(b));
        if da > NEAR {
            out.push(a);
        }
        if (da > NEAR) != (db > NEAR) {
            let t = (NEAR - da) / (db - da);
            out.push(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t));
        }
    }
    out
}

/// Cut a polygon to the screen when it reaches far outside it.
///
/// A strip that is almost edge-on is thousands of pixels tall; cutting it moves its corners, so
/// it is done the same way as when the reference pictures were taken.
fn fit(points: &mut Vec<Point>, width: i32, height: i32, margin: f64) {
    let (width, height) = (f64::from(width), f64::from(height));
    if points
        .iter()
        .all(|&(x, y)| -margin <= x && x <= width + margin && -margin <= y && y <= height + margin)
    {
        return;
    }
    let bounds = [
        (0, -1.0, true),
        (0, width + 1.0, false),
        (1, -1.0, true),
        (1, height + 1.0, false),
    ];
    for (axis, bound, keep_above) in bounds {
        let along = |p: Point| if axis == 0 { p.0 } else { p.1 };
        let inside = |p: Point| {
            if keep_above {
                along(p) >= bound
            } else {
                along(p) <= bound
            }
        };
        let mut out = Vec::with_capacity(points.len() + 1);
        for (i, &a) in points.iter().enumerate() {
            let b = points[(i + 1) % points.len()];
            if inside(a) {
                out.push(a);
            }
            if inside(a) != inside(b) {
                let t = (bound - along(a)) / (along(b) - along(a));
                let mut cut = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                // Exactly on the bound: a rounding error would put a corner meant to be off
                // screen on its first column.
                *(if axis == 0 { &mut cut.0 } else { &mut cut.1 }) = bound;
                out.push(cut);
            }
        }
        *points = out;
        if points.len() < 3 {
            points.clear();
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use kart_core::tracksets::resolve_track;

    use super::*;
    use crate::camera::{BROADCAST, CHASE, Lens};

    fn renderer() -> BridgeRenderer {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks/ocho_puente.json");
        let track = resolve_track(file.to_str().expect("the path is text")).expect("a valid track");
        BridgeRenderer::new(&track, (0.55, -0.35))
    }

    #[test]
    fn a_polygon_inside_the_margin_is_left_alone() {
        let inside = vec![(10.0, 10.0), (300.0, 20.0), (310.0, 170.0), (-50.0, 160.0)];
        let mut points = inside.clone();
        fit(&mut points, 320, 180, FIT_MARGIN);
        assert_eq!(points, inside);
    }

    #[test]
    fn a_polygon_far_off_screen_is_cut_to_it_or_vanishes() {
        let mut points = vec![
            (-5000.0, 90.0),
            (5000.0, 90.0),
            (5000.0, 100.0),
            (-5000.0, 100.0),
        ];
        fit(&mut points, 320, 180, FIT_MARGIN);
        assert!(points.len() >= 4);
        for (x, y) in points {
            assert!((-1.0 - 1e-9..=321.0 + 1e-9).contains(&x), "x {x}");
            assert!((90.0 - 1e-9..=100.0 + 1e-9).contains(&y), "y {y}");
        }
        let mut away = vec![
            (1000.0, 1000.0),
            (2000.0, 1000.0),
            (2000.0, 2000.0),
            (1000.0, 2000.0),
        ];
        fit(&mut away, 320, 180, FIT_MARGIN);
        assert!(away.is_empty());
    }

    fn picture(bridge: &mut BridgeRenderer, pose: &CameraPose, lens: Lens) -> Surface {
        let mut parts = Vec::new();
        bridge.prepare(pose, &Projection::new(320, 180, lens), &mut parts);
        parts.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));
        let mut target = Surface::new(320, 180);
        for part in &parts {
            bridge.draw(part, &mut target);
        }
        target
    }

    #[test]
    fn cutting_polygons_to_the_screen_does_not_change_a_pixel() {
        let mut bridge = renderer();
        let track = Arc::clone(&bridge.track);
        let levels = track.levels.as_ref().expect("a bridge");
        for (s, z, lens) in [
            (levels.s_over - 10.0, 3.5, BROADCAST),
            (levels.s_over - 40.0, 0.0, BROADCAST),
            (levels.s_over - 2.0, 3.5, CHASE),
            (levels.s_over - 30.0, 0.0, CHASE),
            (levels.s_under - 6.0, 0.0, CHASE),
            (levels.s_under - 14.0, 0.0, CHASE),
        ] {
            let (x, y, heading) = track.pose_at(s, 0.0);
            let pose = CameraPose {
                x: x - 8.0 * heading.cos(),
                y: y - 8.0 * heading.sin(),
                heading,
                z,
                ..CameraPose::default()
            };
            bridge.fit_margin = 1e12;
            let whole = picture(&mut bridge, &pose, lens);
            bridge.fit_margin = FIT_MARGIN;
            let cut = picture(&mut bridge, &pose, lens);
            assert!(whole.pixels == cut.pixels, "differs at s={s:.0}");
        }
    }

    #[test]
    fn the_deck_has_a_cornice_only_where_it_clears_the_mouth() {
        let bridge = renderer();
        let middle = bridge.sections.len() / 2;
        assert!(has(bridge.ok[middle], FRONT_L) && has(bridge.ok[middle], UNDER_R));
        assert!(!has(bridge.ok[0], FRONT_L));
    }

    #[test]
    fn the_faces_are_blocks_of_two_stones_unlike_the_road() {
        let bridge = renderer();
        let mut inks: Vec<Ink> = (0..bridge.sections.len())
            .map(|k| bridge.ink(k, LOW_L))
            .collect();
        inks.sort_unstable();
        inks.dedup();
        assert_eq!(inks.len(), 2);
        assert!(!inks.contains(&ink::ASPHALT));
    }

    #[test]
    fn the_deck_stands_out_from_the_parapets_in_every_light() {
        let mut bridge = renderer();
        let k = bridge.sections.len() / 2;
        for variant in Variant::ALL {
            bridge.set_variant(variant);
            let channels = |strip| palette::channels(bridge.colour(bridge.ink(k, strip)));
            let apart: f64 = channels(DECK_STRIP)
                .iter()
                .zip(channels(CAP_L))
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(apart > 150.0, "{} only {apart}", variant.key());
        }
    }
}
