//! KART LAB simulation: tracks, kart physics, ray sensors and the learning environment.
//!
//! World units are metres. `x` grows to the right and `y` upwards, headings are
//! counterclockwise radians from the +x axis, lateral offsets are positive to the left of the
//! driving direction, and `steer > 0` turns left. Sample 0 of every track is the start line.
//!
//! This crate only simulates: it never draws, and nothing here knows there is a window.

pub mod autopilot;
pub mod contact;
pub mod drift;
pub mod env;
pub mod geometry;
pub mod io;
pub mod kart;
pub mod levels;
pub mod math;
pub mod progress;
pub mod race;
pub mod rng;
pub mod sensors;
pub mod timetrial;
pub mod track;
pub mod trackcheck;
pub mod trackedit;
pub mod trackfile;
pub mod tracksets;
