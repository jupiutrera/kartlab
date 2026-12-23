//! The KART LAB game: the window, every screen, the track editor and the videos.
//!
//! The library exists so that the tests can drive the screens without a window; the `kartlab`
//! program is a thin command line over it.

pub mod app;
pub mod editor;
pub mod panels;
pub mod paths;
pub mod play;
pub mod screens;
pub mod sound;
pub mod video;
