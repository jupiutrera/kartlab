//! The logic of the game, without drawing: compared with what the Python version did, and
//! what each rule promises.

mod drivers;
mod duel;
mod ghosts;
mod goals;
mod launch;
mod parity;
mod practice;
mod race;
mod rival;
mod sabotage;
mod session;
mod settings;
mod swarm;
mod tips;
mod training;
mod versions;
mod wrongway;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kart_core::rng::Rng;
use kart_core::track::Track;
use kart_core::tracksets::showcase_track;
use kart_train::policy::{Policy, SavedPolicy};
use kartlab::play::drivers::Version;

/// An empty folder of its own, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("kartlab-logic-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, file: &str, text: &str) -> PathBuf {
        let path = self.0.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name)
}

fn golden_json(name: &str) -> serde_json::Value {
    serde_json::from_slice(&fs::read(golden(name)).unwrap()).unwrap()
}

fn harbor() -> Arc<Track> {
    showcase_track("harbor").unwrap()
}

/// A policy that always answers `[steer, throttle]`, whatever it sees.
fn fixed_policy(steer: f32, throttle: f32) -> SavedPolicy {
    let mut policy = Policy::new(18, 2, &[], 0.0, &mut Rng::new(0));
    for network in [&mut policy.actor, &mut policy.critic] {
        network.params.fill(0.0);
    }
    let end = policy.actor.params.len();
    policy.actor.params[end - 2..].copy_from_slice(&[steer, throttle]);
    SavedPolicy {
        steps: 0,
        policy,
        reward_scale: None,
    }
}

fn fixed(steer: f32, throttle: f32) -> Version {
    Version::new(fixed_policy(steer, throttle))
}

/// The linear policy of `policy.json`, which follows the road by its rays, but slow enough to
/// stay on it lap after lap. `cruise` is the bias of its throttle: 2 is a lap of 79 s in the
/// harbor and 2.4 one of 67 s; at the 2.5 of the file it ends up on the grass.
fn careful_policy(cruise: f32) -> SavedPolicy {
    let mut saved = SavedPolicy::load(&golden("policy.json")).unwrap();
    *saved.policy.actor.params.last_mut().unwrap() = cruise;
    saved
}
