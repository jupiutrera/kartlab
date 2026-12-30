//! KART LAB training: PPO on the CPU, run folders, saved policies and evaluation.
//!
//! The algorithm is the one of Stable-Baselines3 with the options this project uses, checked
//! against it number by number (`tests/parity.rs`). The policy only sees the numeric sensors
//! of `kart_core::env`, and nothing here draws.

pub mod config;
pub mod evaluate;
pub mod exam;
pub mod network;
pub mod policy;
pub mod ppo;
pub mod rollout;
pub mod run;
pub mod system;
pub mod train;
