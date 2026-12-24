//! The screens of the program: what the player sees and does. Each one is an
//! [`Activity`](crate::app::Activity) with the options it is opened with.
//!
//! The menu opens the others on top of itself; the command line opens any of them directly.

pub mod drive;
mod duel;
mod hands;
pub mod learn;
pub mod live;
pub mod losses;
pub mod menu;
pub mod practice;
pub mod swarm;
pub mod viewer;
