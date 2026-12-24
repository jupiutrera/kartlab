//! KART LAB drawing: everything that ends up on the 320x180 canvas, without a window.
//!
//! The crate reads the state of the simulation (`kart-core`) and never changes it. Nothing here
//! uses the GPU, opens a window or looks at the clock: the caller says what time it is, so the
//! same call always paints the same pixels.
//!
//! The first version of this code was Python and pygame. Its pictures are kept in
//! `tests/golden/` and the tests compare with them pixel by pixel.

pub mod bigtext;
pub mod bridge;
pub mod camera;
pub mod draw;
pub mod floor;
pub mod font;
pub mod hud;
pub mod palette;
pub mod rect;
pub mod scene;
pub mod sky;
pub mod sparks;
pub mod sprites;
pub mod surface;
pub mod texture;
pub mod topdown;
pub mod ui;
pub mod view;
pub mod visual;

/// The logical resolution of the world and of the interface.
pub const CANVAS_W: i32 = 320;
pub const CANVAS_H: i32 = 180;
pub const CANVAS_SIZE: (i32, i32) = (CANVAS_W, CANVAS_H);
