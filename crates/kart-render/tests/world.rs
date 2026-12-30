//! The pseudo-3D world against what was recorded of it: first from the Python version, and since
//! the drawing changed on purpose (see `docs/tests-python-a-rust.md`) from this one.
//!
//! With `KARTLAB_RECORD=1` what differs is written again instead of failing.

mod common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use kart_core::autopilot::Autopilot;
use kart_core::drift::DriftState;
use kart_core::kart::{DT, KartParams, KartState};
use kart_core::race::{Racer, Start};
use kart_core::track::Track;
use kart_core::tracksets::resolve_track;
use kart_render::camera::{Camera, CameraKind, CameraPose};
use kart_render::palette::Variant;
use kart_render::rect::Rect;
use kart_render::scene::{Rays, WorldRenderer, place_gates, place_props};
use kart_render::sprites::PropKind;
use kart_render::surface::Surface;
use kart_render::visual::KartVisual;
use serde::Deserialize;

/// Rows of the texture hashed together.
const STRIP: usize = 128;

#[derive(Deserialize)]
struct Golden {
    textures: HashMap<String, Texture>,
    frames: Vec<Scene>,
}

#[derive(Deserialize)]
struct Texture {
    origin: (f64, f64),
    sizes: Vec<(usize, usize)>,
    strips: Vec<String>,
    mips: Vec<String>,
    props: Vec<(String, f64, f64, u32)>,
}

#[derive(Deserialize)]
struct Scene {
    name: String,
    track: String,
    lens: String,
    variant: String,
    light: bool,
    pose: [f64; 4],
    now: f64,
    karts: Vec<Kart>,
    rays: Option<RaySpec>,
    #[serde(default)]
    skids: Vec<Kart>,
    hash: String,
}

#[derive(Deserialize)]
struct Kart {
    pose: [f64; 3],
    #[serde(default)]
    velocity: [f64; 2],
    #[serde(default)]
    ramp: usize,
    label: Option<String>,
    #[serde(default)]
    ghost: bool,
    #[serde(default)]
    lift: f64,
    #[serde(default)]
    ground: f64,
    #[serde(default)]
    trail: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
struct RaySpec {
    x: f64,
    y: f64,
    heading: f64,
    ground: f64,
    range: f64,
    angles: Vec<f64>,
    lengths: Vec<f64>,
}

impl Kart {
    fn visual(&self) -> KartVisual {
        let [x, y, heading] = self.pose;
        let [vx, vy] = self.velocity;
        KartVisual {
            kart: KartState {
                vx,
                vy,
                ..KartState::at(x, y, heading)
            },
            ramp: self.ramp,
            label: self.label.clone(),
            ghost: self.ghost,
            lift: self.lift,
            ground: self.ground,
            trail: self.trail.clone(),
            ..KartVisual::default()
        }
    }
}

fn track(name: &str) -> Arc<Track> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let choice = if name.ends_with(".json") {
        format!("{root}{name}")
    } else {
        name.to_string()
    };
    resolve_track(&choice).unwrap()
}

fn world(name: &str) -> WorldRenderer {
    WorldRenderer::new(
        track(name),
        CameraKind::Chase.lens(),
        Variant::Day,
        false,
        0,
    )
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> String {
    let hash = bytes.into_iter().fold(0xCBF2_9CE4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    });
    format!("{hash:016x}")
}

fn draw(world: &mut WorldRenderer, scene: &Scene) -> Surface {
    for kart in &scene.skids {
        world.update_effects(&[kart.visual()], 1.0 / 60.0);
    }
    assert!(world.particles.items.is_empty());
    world.set_variant(Variant::from_key(&scene.variant).unwrap());
    world.set_light_mode(scene.light);
    world.set_lens(CameraKind::from_key(&scene.lens).unwrap().lens());
    world.rays = scene.rays.as_ref().map(|r| Rays {
        x: r.x,
        y: r.y,
        heading: r.heading,
        angles: r.angles.clone(),
        lengths: r.lengths.clone(),
        range: r.range,
        ground: r.ground,
    });
    let [x, y, heading, z] = scene.pose;
    let karts: Vec<KartVisual> = scene.karts.iter().map(Kart::visual).collect();
    let mut canvas = Surface::new(320, 180);
    let pose = CameraPose {
        x,
        y,
        heading,
        z,
        ..CameraPose::default()
    };
    world.render(&mut canvas, &pose, &karts, scene.now);
    canvas
}

/// Change a recorded file, for a change of the drawing that was wanted. The tests of this file
/// that write run one after another.
fn record(file: &str, change: impl FnOnce(&mut serde_json::Value)) {
    let mut golden: serde_json::Value = common::golden_json(file);
    change(&mut golden);
    std::fs::write(common::golden(file), format!("{golden}\n")).expect("the file can be written");
}

fn recording() -> bool {
    std::env::var_os("KARTLAB_RECORD").is_some()
}

static WRITING: Mutex<()> = Mutex::new(());

const KINDS: [&str; 10] = [
    "pine",
    "tree",
    "cone",
    "tyres",
    "grandstand",
    "banner",
    "post",
    "bush",
    "arrow_left",
    "arrow_right",
];

fn kind_name(kind: PropKind) -> &'static str {
    KINDS[PropKind::ALL.iter().position(|&k| k == kind).unwrap()]
}

#[test]
fn floor_textures_and_scenery_match_the_recorded_ones() {
    let _one_at_a_time = WRITING.lock();
    let golden: Golden = common::golden_json("mundo.json");
    for (name, expected) in &golden.textures {
        let world = world(name);
        if recording() {
            let texture = &world.texture;
            let base = texture.base();
            let strips = base.texels.chunks(STRIP * base.width);
            let mips = texture.levels[1..].iter();
            let props = world.props.iter();
            record("mundo.json", |golden| {
                let ours = &mut golden["textures"][name];
                ours["strips"] = strips.map(|rows| fnv(rows.iter().copied())).collect();
                ours["mips"] = mips.map(|m| fnv(m.texels.iter().copied())).collect();
                ours["props"] = props
                    .map(|p| serde_json::json!([kind_name(p.kind), p.x, p.y, p.seed]))
                    .collect();
            });
            continue;
        }
        // Generated tracks differ from the recorded ones in the last bits of their points.
        let (x, y) = world.texture.origin;
        assert!(
            (x - expected.origin.0).abs() < 1e-9 && (y - expected.origin.1).abs() < 1e-9,
            "{name}"
        );
        let sizes: Vec<_> = world
            .texture
            .levels
            .iter()
            .map(|m| (m.width, m.height))
            .collect();
        assert_eq!(sizes, expected.sizes, "{name}");
        let base = world.texture.base();
        let strips: Vec<String> = base
            .texels
            .chunks(STRIP * base.width)
            .map(|rows| fnv(rows.iter().copied()))
            .collect();
        let wrong: Vec<usize> = (0..strips.len())
            .filter(|&k| strips[k] != expected.strips[k])
            .collect();
        assert!(wrong.is_empty(), "{name}: strips {wrong:?} differ");
        for (level, hash) in world.texture.levels[1..].iter().zip(&expected.mips) {
            assert_eq!(&fnv(level.texels.iter().copied()), hash, "{name}: mipmap");
        }
        assert_eq!(world.props.len(), expected.props.len(), "{name}");
        for (prop, (kind, x, y, seed)) in world.props.iter().zip(&expected.props) {
            assert_eq!(
                (kind_name(prop.kind), prop.seed),
                (kind.as_str(), *seed),
                "{name}"
            );
            assert!(
                (prop.x - x).abs() < 1e-9 && (prop.y - y).abs() < 1e-9,
                "{name}"
            );
        }
    }
}

#[test]
fn frames_match_the_recorded_ones() {
    check_frames("mundo.json", 90);
}

/// Karts on the bridge, in the tunnel and around, from cameras above and below.
#[test]
fn frames_with_a_bridge_match_the_recorded_ones() {
    check_frames("bridge_world.json", 19);
}

fn check_frames(file: &str, at_least: usize) {
    let _one_at_a_time = WRITING.lock();
    let mut hashes = Vec::new();
    let golden: Golden = common::golden_json(file);
    let mut worlds: HashMap<&str, WorldRenderer> = HashMap::new();
    assert!(golden.frames.len() > at_least);
    let mut wrong = Vec::new();
    for scene in &golden.frames {
        // Skid marks change the texture: those scenes get a world of their own.
        let mut own;
        let shown = if scene.skids.is_empty() {
            worlds
                .entry(&scene.track)
                .or_insert_with(|| world(&scene.track))
        } else {
            own = world(&scene.track);
            &mut own
        };
        let canvas = draw(shown, scene);
        let bytes = canvas
            .pixels
            .iter()
            .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
        hashes.push(fnv(bytes));
        let same = hashes.last() == Some(&scene.hash);
        let picture = format!("mundo-{}.png", scene.name);
        if common::golden(&picture).exists() {
            if let Err(message) =
                std::panic::catch_unwind(|| common::assert_picture(&canvas, &picture, 0))
            {
                wrong.push(format!("{message:?}"));
                wrong.extend(message.downcast_ref::<String>().cloned());
            }
        } else if !same && !recording() {
            let folder = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("../pictures");
            canvas.save_png(&folder.join(&picture)).unwrap();
            wrong.push(scene.name.clone());
        }
    }
    assert!(
        wrong.is_empty(),
        "{} frames differ: {wrong:#?}",
        wrong.len()
    );
    if recording() {
        record(file, |golden| {
            for (k, hash) in hashes.into_iter().enumerate() {
                golden["frames"][k]["hash"] = hash.into();
            }
        });
    }
}

/// A drift as it is seen from behind, by day and by night: each level as it begins and a while
/// later, the push and, at the end, a sweep lost on the grass.
#[test]
fn the_levels_of_a_drift_the_push_and_a_lost_sweep_match_the_recorded_ones() {
    const CELL: (i32, i32) = (160, 90);
    /// Steps of the sweep that are shown, and steps after letting go.
    const SWEEP: [u32; 6] = [16, 40, 74, 100, 147, 165];
    const PUSH: [u32; 2] = [3, 25];
    const LOST: u32 = 8;
    /// Where the sweep and its push stay on the road (m).
    const START: f64 = 600.0;
    let columns = SWEEP.len() + PUSH.len() + 1;
    let mut sheet = Surface::new(CELL.0 * columns as i32, CELL.1 * 2);
    for (row, variant) in (0..).zip([Variant::Day, Variant::Night]) {
        let mut column = 0;
        for lost in [false, true] {
            let track = track("harbor");
            let mut world = world("harbor");
            world.set_variant(variant);
            let pilot = Autopilot::new(&track, &KartParams::default());
            let start = Start {
                s: START,
                speed: 16.0,
                ..Start::default()
            };
            let mut racer = Racer::new(track.clone(), start);
            let mut drift = DriftState::default();
            let mut camera = Camera::new(CameraKind::Chase);
            let (mut swept, mut after) = (0, 0);
            let end = if lost { LOST } else { PUSH[1] };
            while after < end {
                let (steer, throttle) = pilot.act(&racer);
                drift.hold = lost || swept < SWEEP[SWEEP.len() - 1];
                racer.step_drifting(steer, throttle, &mut drift);
                if lost && swept == SWEEP[3] && drift.active {
                    // What the grass does to it, without leaving the road.
                    drift = DriftState {
                        hold: true,
                        armed: false,
                        ..DriftState::default()
                    };
                }
                swept += u32::from(drift.active);
                after += u32::from(swept > 0 && !drift.active);
                let visual = KartVisual {
                    kart: racer.kart,
                    throttle,
                    drift: Some(drift),
                    ..KartVisual::default()
                };
                let pose = camera.update(&racer.kart, DT, &track);
                world.update_effects(std::slice::from_ref(&visual), DT);
                let shown = if lost {
                    after == LOST
                } else if drift.active {
                    SWEEP.contains(&swept)
                } else {
                    PUSH.contains(&after)
                };
                if shown {
                    let mut canvas = Surface::new(320, 180);
                    world.render(&mut canvas, &pose, &[visual], 0.0);
                    let cell = Rect::new(80, 88, CELL.0, CELL.1);
                    sheet.blit_part(&canvas, cell, column * CELL.0, row * CELL.1);
                    column += 1;
                }
                assert!(!racer.on_grass(), "after {swept} and {after} steps");
            }
        }
        assert_eq!(column, columns as i32);
    }
    common::assert_picture(&sheet, "mundo-derrape.png", 0);
}

/// Whatever stands beside the road stands off it, also where the road passes a second time.
#[test]
fn nothing_stands_on_the_road_and_gates_only_over_it() {
    for name in [
        "harbor",
        "canyon",
        "plateau",
        "eval:7",
        "tracks/ocho_puente.json",
    ] {
        let track = track(name);
        for prop in place_props(&track, 0) {
            let lateral = track.locate(prop.x, prop.y).lateral.abs();
            assert!(lateral > track.half_width + 1.0, "{name}: {prop:?}");
        }
        let gates = place_gates(&track);
        assert_eq!(gates.iter().filter(|gate| gate.finish).count(), 1, "{name}");
        assert!(gates.len() >= 2, "{name}");
        for gate in &gates {
            for (x, y) in [gate.left, gate.right] {
                let lateral = track.locate(x, y).lateral.abs();
                assert!(lateral > track.half_width + 1.0, "{name}: {gate:?}");
            }
        }
    }
}

/// Every corner that cannot be taken flat out has its panels, on the outside and pointing the way
/// it goes, and nothing else has them.
#[test]
fn the_arrows_of_a_corner_point_the_way_it_goes() {
    let params = KartParams::default();
    let flat_out = params.max_path_curvature(params.cruise_speed());
    for (name, corners) in [("harbor", 5), ("canyon", 8), ("plateau", 1)] {
        let track = track(name);
        let props = place_props(&track, 0);
        let mut seen = Vec::new();
        for prop in &props {
            let left = match prop.kind {
                PropKind::ArrowLeft => true,
                PropKind::ArrowRight => false,
                _ => continue,
            };
            let place = track.locate(prop.x, prop.y);
            let apex = (place.index..place.index + 40)
                .map(|i| track.curvature[i % track.len()])
                .find(|bend| bend.abs() > flat_out)
                .unwrap_or_else(|| panic!("{name}: a panel at {} and no corner", place.s));
            assert_eq!(left, apex > 0.0, "{name}: {}", place.s);
            assert_eq!(left, place.lateral < 0.0, "outside: {name}: {}", place.s);
            seen.push(place.s);
        }
        assert_eq!(seen.len(), 3 * corners, "{name}: {seen:?}");
    }
}

/// One goes under every gate and past every post, right beside the camera and at any speed.
#[test]
fn a_whole_lap_can_be_drawn_from_very_close_to_everything() {
    let mut canvas = Surface::new(320, 180);
    let mut world = world("harbor");
    let track = track("harbor");
    for step in 0..(track.length / 1.5) as usize {
        let lateral = if step % 2 == 0 { 0.98 } else { -0.98 } * track.half_width;
        let (x, y, heading) = track.pose_at(step as f64 * 1.5, lateral);
        let speed = (step % 40) as f64;
        let pose = CameraPose {
            x,
            y,
            heading: heading + (step % 7) as f64 - 3.0,
            z: -1.3,
            wide: (step % 5) as f64 * 0.16,
            motion: (heading.cos() * speed, heading.sin() * speed),
        };
        world.render(&mut canvas, &pose, &[], 0.0);
    }
}

/// The faster, the more air goes by; standing still, none.
#[test]
fn air_goes_by_with_the_speed_and_never_over_the_road_ahead() {
    let mut world = world("harbor");
    let (x, y, heading) = track("harbor").pose_at(30.0, 0.0);
    let mut painted = |speed: f64| {
        let mut canvas = Surface::new(320, 180);
        let pose = CameraPose {
            x,
            y,
            heading,
            motion: (heading.cos() * speed, heading.sin() * speed),
            ..CameraPose::default()
        };
        world.render(&mut canvas, &pose, &[], 0.0);
        canvas
    };
    let still = painted(0.0);
    let moved: Vec<usize> = [10.0, 24.0, 32.0]
        .map(|speed| common::differing(&painted(speed), &still))
        .into();
    assert_eq!(moved[0], 0);
    assert!(0 < moved[1] && moved[1] < moved[2], "{moved:?}");
    let turbo = painted(32.0);
    let middle = (100..220).flat_map(|x| (0..180).map(move |y| (x, y)));
    let over = middle.filter(|&(x, y)| turbo.get(x, y) != still.get(x, y));
    assert_eq!(over.count(), 0);
}

/// `cargo test --release -p kart-render --test world speed -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn speed() {
    use std::time::Instant;
    let harbor = track("harbor");
    let mut times = Vec::new();
    let mut world = None;
    for _ in 0..7 {
        let start = Instant::now();
        world = Some(WorldRenderer::new(
            harbor.clone(),
            CameraKind::Chase.lens(),
            Variant::Day,
            false,
            0,
        ));
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    println!("new: {:.1} ms (median of 7)", times[3]);
    let mut world = world.unwrap();
    let mut canvas = Surface::new(320, 180);
    let mut camera = kart_render::camera::Camera::new(CameraKind::Chase);
    let (mut totals, mut parts) = (Vec::new(), [0.0; 4]);
    for step in 0..1200 {
        let karts: Vec<KartVisual> = (0..4)
            .map(|k| {
                let s = f64::from(step) * 0.25 + f64::from(k) * 4.0;
                let (x, y, heading) = harbor.pose_at(s, f64::from(k % 2) * 3.0 - 1.5);
                KartVisual {
                    kart: KartState {
                        vx: heading.cos() * 15.0,
                        vy: heading.sin() * 15.0,
                        ..KartState::at(x, y, heading)
                    },
                    ramp: k as usize,
                    label: Some(format!("Kart {k}")),
                    on_grass: k == 3,
                    throttle: 1.0,
                    ..KartVisual::default()
                }
            })
            .collect();
        let start = Instant::now();
        world.update_effects(&karts, 1.0 / 60.0);
        let pose = camera.update(&karts[0].kart, 1.0 / 60.0, &harbor);
        let used = world.render(&mut canvas, &pose, &karts, f64::from(step) / 60.0);
        totals.push(start.elapsed().as_secs_f64() * 1000.0);
        for (sum, (_, part)) in parts.iter_mut().zip(used.parts()) {
            *sum += part / 1200.0;
        }
    }
    totals.sort_by(f64::total_cmp);
    println!(
        "frame: median {:.2} ms, 99 % {:.2} ms, worst {:.2} ms",
        totals[600], totals[1188], totals[1199]
    );
    println!("sky, floor, copy, sprites (mean ms): {parts:.3?}");
    let mut bank = kart_render::sprites::SpriteBank::new(Variant::Day);
    for scale in [1.0, 3.0] {
        let start = Instant::now();
        for view in 0..32 {
            bank.kart(
                0,
                f64::from(view) * std::f64::consts::TAU / 32.0,
                0.38,
                scale,
            );
        }
        let each = start.elapsed().as_secs_f64() * 1000.0 / 32.0;
        println!("a new kart view at {scale} px per voxel: {each:.3} ms");
    }
}
