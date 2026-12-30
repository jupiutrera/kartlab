//! The view that joins world, camera and HUD.

use std::sync::Arc;

use kart_core::kart::{DT, KartState};
use kart_core::track::Track;
use kart_core::tracksets::showcase_track;
use kart_render::camera::CameraKind;
use kart_render::hud::HudInfo;
use kart_render::palette::Variant;
use kart_render::surface::Surface;
use kart_render::texture::build_floor_texture;
use kart_render::view::GameView;
use kart_render::visual::KartVisual;
use kart_render::{CANVAS_H, CANVAS_W};

fn plateau() -> Arc<Track> {
    showcase_track("plateau").unwrap()
}

fn kart_at(track: &Track, s: f64) -> KartVisual {
    let (x, y, heading) = track.pose_at(s, 0.0);
    KartVisual {
        kart: KartState {
            x,
            y,
            heading,
            ..KartState::default()
        },
        ..KartVisual::default()
    }
}

fn canvas() -> Surface {
    Surface::new(CANVAS_W, CANVAS_H)
}

/// Draw `count` frames of a parked kart in a window that manages `fps`.
fn frames(view: &mut GameView, count: usize, fps: f64, mut after: impl FnMut(&mut GameView)) {
    let visual = [kart_at(&view.track().clone(), 10.0)];
    let mut canvas = canvas();
    for frame in 0..count {
        let now = frame as f64 * DT;
        let pose = view.update(&visual, 0, DT);
        view.draw(
            &mut canvas,
            &pose,
            &visual,
            Some(HudInfo::default()),
            DT,
            now,
        );
        view.finish(&mut canvas, Some(fps), now);
        after(view);
    }
}

/// In the race of versions the kart followed is any of them.
#[test]
fn the_arrow_of_the_minimap_is_the_kart_followed() {
    let track = plateau();
    let kart = |s, ramp| KartVisual {
        ramp,
        ..kart_at(&track, s)
    };
    let minimap = |karts: &[KartVisual], focus: usize| {
        let mut view = GameView::new(track.clone(), CameraKind::Chase, Variant::Day);
        let mut canvas = canvas();
        let pose = view.update(karts, focus, DT);
        view.draw(&mut canvas, &pose, karts, Some(HudInfo::default()), DT, 0.0);
        view.draw(&mut canvas, &pose, karts, Some(HudInfo::default()), DT, 9.0); // all in
        let (w, h) = view.hud.minimap_size();
        let mut corner = Surface::new(w, h);
        corner.blit(&canvas, -3, h + 3 - CANVAS_H);
        corner.pixels
    };
    let (one, two) = (kart(10.0, 0), kart(300.0, 1));
    let first = minimap(&[one.clone(), two.clone()], 0);
    assert!(first != minimap(&[one.clone(), two.clone()], 1));
    assert!(
        first == minimap(&[two, one], 1),
        "whatever its place among them"
    );
}

#[test]
fn a_slow_computer_gets_the_light_mode() {
    let mut view = GameView::new(plateau(), CameraKind::Chase, Variant::Day);
    frames(&mut view, 100, 22.0, |_| {});
    assert!(!view.world.light_mode(), "a moment is not enough");
    frames(&mut view, 30, 22.0, |_| {});
    assert!(view.world.light_mode());
    assert_eq!(view.target_fps(), 30.0);
    assert_eq!(view.hud.notice(), Some("Modo ligero: Sí (30 fps)"));

    // Loading something is not being slow, and the player can turn it off.
    let mut view = GameView::new(plateau(), CameraKind::Chase, Variant::Day);
    frames(&mut view, 130, 22.0, GameView::forget_fps);
    view.auto_light = false;
    frames(&mut view, 130, 22.0, |_| {});
    assert!(!view.world.light_mode());

    // Nor is a window that stopped for a moment: the rate is not known then.
    let mut view = GameView::new(plateau(), CameraKind::Chase, Variant::Day);
    frames(&mut view, 100, 22.0, |_| {});
    view.finish(&mut canvas(), None, 2.0);
    frames(&mut view, 100, 22.0, |_| {});
    assert!(!view.world.light_mode());
}

/// A kart that skids on the grass at full throttle: marks and particles in every frame.
fn skid(track: &Arc<Track>, seed: u64) -> Vec<u32> {
    let mut track = Track::clone(track);
    track.decoration_seed = seed;
    let mut view = GameView::new(Arc::new(track), CameraKind::Chase, Variant::Day);
    let mut canvas = canvas();
    let start = kart_at(view.track(), 30.0);
    for frame in 0..45 {
        let mut visual = start.clone();
        visual.kart.x += f64::from(frame) * 0.1;
        (visual.kart.vx, visual.kart.vy) = (6.0 * start.kart.heading.cos(), 6.0);
        visual.on_grass = true;
        visual.throttle = 1.0;
        let visual = [visual];
        let pose = view.update(&visual, 0, DT);
        view.draw(&mut canvas, &pose, &visual, None, DT, f64::from(frame) * DT);
    }
    canvas.pixels
}

#[test]
fn the_same_drive_gives_the_same_pixels() {
    let track = plateau();
    assert!(skid(&track, 5) == skid(&track, 5));
    assert!(
        skid(&track, 5) != skid(&track, 6),
        "the scenery comes from the seed"
    );
}

/// How far the camera is turned by a blow in each of some frames (px).
fn shaken(camera: CameraKind, shakes: bool, force: f64) -> Vec<f64> {
    let track = plateau();
    let visual = [kart_at(&track, 30.0)];
    let mut view = GameView::new(track, camera, Variant::Day);
    view.shakes = shakes;
    let still = view.update(&visual, 0, DT).heading;
    view.blow((visual[0].kart.x, visual[0].kart.y, 0.0), force);
    assert!(!view.world.particles.items.is_empty(), "there are sparks");
    let focal = view.world.projection().focal;
    let mut turned = || (view.update(&visual, 0, DT).heading - still) * focal;
    (0..30).map(|_| turned()).collect()
}

#[test]
fn a_blow_shakes_the_picture_two_pixels_for_a_moment_unless_the_player_says_no() {
    let hard = shaken(CameraKind::Chase, true, 1.0);
    let most = |turns: &[f64]| turns.iter().fold(0.0, |top: f64, t| top.max(t.abs()));
    assert!((1.5..=2.01).contains(&most(&hard)), "{hard:?}");
    assert!(hard.iter().any(|&t| t > 0.5) && hard.iter().any(|&t| t < -0.5));
    assert!(most(&hard[10..]) < 1e-6, "it is over in 0.15 s");
    let soft = shaken(CameraKind::Chase, true, 0.0);
    assert!(most(&soft) > 0.5 && most(&soft) < 0.6 * most(&hard));
    assert!(most(&shaken(CameraKind::Chase, false, 1.0)) < 1e-6);
    assert!(most(&shaken(CameraKind::Top, true, 1.0)) < 1e-6);
}

#[test]
fn the_hud_can_be_left_out() {
    let track = plateau();
    let visual = [kart_at(&track, 30.0)];
    let mut view = GameView::new(track, CameraKind::Chase, Variant::Day);
    let pose = view.update(&visual, 0, DT);
    let (mut with, mut without) = (canvas(), canvas());
    view.draw(&mut with, &pose, &visual, Some(HudInfo::default()), DT, 1.0);
    view.draw(&mut with, &pose, &visual, Some(HudInfo::default()), DT, 3.0);
    assert!(!view.hud.reserved().is_empty());
    view.draw(&mut without, &pose, &visual, None, DT, 3.0);
    assert!(view.hud.reserved().is_empty(), "nothing keeps its place");
    assert!(with.get(12, 8) != without.get(12, 8), "the lap panel");
    assert!(with.get(160, 100) == without.get(160, 100), "the world");
}

#[test]
fn the_rays_start_at_the_kart_and_go_away() {
    let track = plateau();
    let visual = kart_at(&track, 30.0);
    let mut view = GameView::new(track, CameraKind::Top, Variant::Night);
    view.show_rays(Some(&visual));
    let rays = view.world.rays.as_ref().unwrap();
    assert_eq!((rays.x, rays.y), (visual.kart.x, visual.kart.y));
    assert_eq!(rays.lengths.len(), 11);
    assert!(rays.lengths.iter().all(|&d| d > 0.0 && d <= rays.range));
    view.show_rays(None);
    assert!(view.world.rays.is_none());
}

#[test]
fn a_cross_on_the_ground_is_seen_from_afar() {
    let track = plateau();
    let (x, y, _) = track.pose_at(100.0, 0.0);
    let mut texture = build_floor_texture(&track, 0);
    let before = texture.clone();
    let ink = 40;
    texture.cross(x, y, 1.6, ink);
    for (dx, dy, painted) in [
        (0.0, 0.0, true),
        (1.0, 1.0, true),
        (-1.0, 1.0, true),
        (1.4, 0.0, false),
        (0.0, -1.4, false),
        (3.0, 3.0, false),
    ] {
        let was = before.sample(x + dx, y + dy);
        let expected = if painted { ink } else { was };
        assert_eq!(texture.sample(x + dx, y + dy), expected, "{dx}, {dy}");
    }
    // The far levels have it too, and at the border nothing is written outside.
    let count = |level: usize| {
        let texels = texture.levels[level].texels.iter();
        texels.filter(|&&texel| texel == ink).count()
    };
    assert!(count(1) > 4 && count(0) > 2 * count(1));
    texture.cross(texture.origin.0, texture.origin.1, 5.0, ink);
    texture.cross(-1e6, 1e6, 5.0, ink);
}
