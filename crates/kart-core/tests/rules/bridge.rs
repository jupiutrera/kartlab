//! A crossing that is a bridge over a tunnel: solid walls, and each kart keeps its road.

use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use kart_core::kart::DT;
use kart_core::levels::{EMBANKMENT_MARGIN, Levels, Over, WALL_INSET, WALL_MIN_HEIGHT};
use kart_core::race::{Racer, Start};
use kart_core::track::Track;
use kart_core::trackfile::{TrackSpec, build_track};

use crate::{drive_laps, racer_at, track_file};

fn bridge() -> Arc<Track> {
    track_file("ocho_puente.json")
}

fn levels(track: &Track) -> &Levels {
    track.levels.as_ref().unwrap()
}

#[test]
fn laps_go_over_the_deck_and_through_the_tunnel() {
    let track = bridge();
    let mut top = 0.0_f64;
    drive_laps(&track, 2, |racer| {
        top = top.max(racer.level_z());
        assert!(!racer.on_grass());
    });
    assert_eq!(top, levels(&track).deck_height);
}

#[test]
fn either_branch_can_go_over() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tracks/ocho_puente.json");
    let mut spec = TrackSpec::load(file.as_ref()).unwrap();
    let second = spec.bridge.as_mut().unwrap();
    assert_eq!(second.over, Over::Second);
    (second.over, second.deck_height, second.ramp) = (Over::First, 5.0, 40.0);
    let track = build_track(&spec).unwrap();
    let c = track.crossings[0];
    assert_eq!((track.height_at(c.s_a), track.height_at(c.s_b)), (5.0, 0.0));
    drive_laps(&track, 1, |racer| {
        assert!(!racer.on_grass() && !racer.wall_hit)
    });
}

#[test]
fn the_deck_is_flat_the_ramps_only_go_down_and_the_tunnel_is_at_ground_level() {
    let track = bridge();
    let levels = levels(&track);
    assert_eq!(track.height_at(levels.s_under), 0.0);
    for side in [1.0, -1.0] {
        let height = |d: f64| track.height_at(levels.s_over + side * d);
        assert_eq!(height(levels.deck_half - 1.0), levels.deck_height);
        assert_eq!(height(levels.reach + 1.0), 0.0);
        let ramp: Vec<f64> = (0..=80)
            .map(|k| height(levels.deck_half + f64::from(k) / 80.0 * levels.ramp))
            .collect();
        assert!(ramp.windows(2).all(|pair| pair[1] <= pair[0] + 1e-12));
    }
    for (i, &s) in track.s.iter().enumerate() {
        let in_tunnel = levels.wrap(s - levels.s_under).abs() <= levels.tunnel_half;
        assert_eq!(
            levels.walled[i],
            in_tunnel || levels.height[i] > WALL_MIN_HEIGHT
        );
    }
}

#[test]
fn a_kart_turning_in_the_crossing_keeps_its_road() {
    let track = bridge();
    let levels = levels(&track);
    for s in [levels.s_under, levels.s_over] {
        for turn in [FRAC_PI_2, -FRAC_PI_2] {
            let start = Start {
                s,
                heading_offset: turn,
                speed: 20.0,
                ..Start::default()
            };
            let mut racer = Racer::new(track.clone(), start);
            let height = racer.level_z();
            for _ in 0..180 {
                racer.step(0.0, 1.0);
            }
            assert_eq!(racer.level_z(), height);
            assert!((racer.position.s - s).abs() < levels.deck_half + 10.0);
            assert!(!racer.on_grass());
        }
    }
}

#[test]
fn the_walls_stop_a_kart_at_any_speed_and_angle() {
    let track = bridge();
    let levels = levels(&track);
    for s in [levels.s_under, levels.s_over] {
        for speed in [8.0, 26.0] {
            for angle in [60.0_f64.to_radians(), FRAC_PI_2] {
                let start = Start {
                    s: s - 3.0,
                    heading_offset: angle,
                    speed,
                    ..Start::default()
                };
                let mut racer = Racer::new(track.clone(), start);
                let mut hits = 0;
                for _ in 0..90 {
                    racer.step(0.0, 1.0);
                    let (i, lateral) = (racer.position.index, racer.position.lateral);
                    if levels.walled[i] {
                        assert!(lateral.abs() <= track.half_width - WALL_INSET + 1e-3);
                    }
                    if racer.wall_hit {
                        hits += 1;
                        let [dx, dy] = track.segment_dirs[i];
                        let outwards = (racer.kart.vy * dx - racer.kart.vx * dy) * lateral.signum();
                        assert!(outwards <= 1e-9, "still pushing into the wall");
                    }
                }
                assert!(hits > 0);
            }
        }
    }
}

#[test]
fn grazing_the_tunnel_wall_never_teleports_the_kart() {
    let track = bridge();
    let levels = levels(&track);
    for (side, speed) in [(1.0, 10.0), (-1.0, 20.0), (1.0, 30.0), (-1.0, 30.0)] {
        for angle in [0.0, 30.0_f64.to_radians(), FRAC_PI_2] {
            for offset in [-6.0, -2.0, 0.0, 3.0, 6.0] {
                let start = Start {
                    s: levels.s_under + offset,
                    lateral: side * (track.half_width - WALL_INSET - 0.5),
                    heading_offset: side * angle,
                    speed,
                };
                let mut racer = Racer::new(track.clone(), start);
                let mut best = 0.0_f64;
                for _ in 0..40 {
                    let (x, y) = (racer.kart.x, racer.kart.y);
                    racer.step(0.0, 1.0);
                    let moved = (racer.kart.x - x).hypot(racer.kart.y - y);
                    assert!(moved <= speed * 1.5 * DT + 1.0, "jumped {moved} m");
                    assert!(racer.progress.distance >= best - 1.0);
                    best = best.max(racer.progress.distance);
                    assert_eq!(racer.level_z(), 0.0);
                    assert!(levels.wrap(racer.position.s - levels.s_under).abs() < 60.0);
                }
            }
        }
    }
}

#[test]
fn the_embankment_cannot_be_crossed_from_the_grass_below() {
    let track = bridge();
    let levels = levels(&track);
    let (x0, y0, heading) = track.pose_at(levels.s_over, 0.0);
    let (uy, ux) = heading.sin_cos();
    for side in [1.0, -1.0] {
        for along in [14.0, 20.0, -25.0] {
            let mut racer = racer_at(&track, levels.s_under, 0.0);
            let kart = &mut racer.kart;
            kart.x = x0 + along * ux - side * 14.0 * uy;
            kart.y = y0 + along * uy + side * 14.0 * ux;
            kart.heading = heading - side * FRAC_PI_2; // towards the upper road
            kart.vx = 12.0 * kart.heading.cos();
            kart.vy = 12.0 * kart.heading.sin();
            let hint = track.index_at(levels.s_under);
            racer.position = track.locate_from(racer.kart.x, racer.kart.y, hint);
            let mut pushed = 0;
            for _ in 0..240 {
                racer.step(0.0, 1.0);
                pushed += u32::from(racer.wall_hit);
                let across = (racer.kart.y - y0) * ux - (racer.kart.x - x0) * uy;
                assert!(across.abs() >= track.half_width + EMBANKMENT_MARGIN - 0.05);
            }
            assert!(pushed > 0);
        }
    }
}

#[test]
fn a_kart_beside_the_ramp_is_on_the_ground_and_stays_out() {
    let track = bridge();
    let levels = levels(&track);
    for s in [levels.s_over - levels.deck_half - 8.0, levels.s_over] {
        assert!(racer_at(&track, s, 0.0).level_z() > 0.5);
        let start = Start {
            s,
            lateral: track.half_width + 3.0,
            heading_offset: -FRAC_PI_2,
            speed: 10.0,
        };
        let mut racer = Racer::new(track.clone(), start);
        for _ in 0..120 {
            racer.step(0.0, 0.5);
            assert!(racer.position.lateral.abs() > track.half_width);
            assert_eq!(racer.level_z(), 0.0);
        }
    }
}

#[test]
fn the_grass_is_decided_by_the_karts_own_road() {
    let (track, flat) = (bridge(), track_file("ocho.json"));
    for s in [levels(&track).s_under, levels(&track).s_over] {
        let start = Start {
            s,
            lateral: track.half_width + 0.5,
            ..Start::default()
        };
        assert!(Racer::new(track.clone(), start).on_grass());
        assert!(!Racer::new(flat.clone(), start).on_grass()); // there the other road is asphalt
    }
    let (left, right) = track.edge_covered();
    assert!(!left.iter().chain(&right).any(|&covered| covered));
    let (left, right) = flat.edge_covered();
    assert!(left.iter().chain(&right).any(|&covered| covered));
}
