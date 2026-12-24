//! How far each trick lets the AI get: `cargo run --release --example sabotage_table -- <run>`.

use std::path::PathBuf;

use kart_core::tracksets::resolve_track;
use kart_train::run::RunPaths;
use kartlab::play::drivers::PolicyDriver;
use kartlab::play::runs::env_config;
use kartlab::play::sabotage::Trick;
use kartlab::play::versions::load_best_version;

fn main() {
    let run = RunPaths {
        root: PathBuf::from(std::env::args().nth(1).expect("a run")),
    };
    let (version, config) = (load_best_version(&run).unwrap(), env_config(&run).unwrap());
    println!(
        "{:<18}{:>9}{:>9}{:>9}{:>9}{:>9}",
        "metros en 30 s", "plateau", "eval:1", "eval:2", "eval:3", "salidas"
    );
    for trick in [None].into_iter().chain(Trick::ALL.map(Some)) {
        let mut row = String::new();
        let mut restarts = 0;
        for name in ["plateau", "eval:1", "eval:2", "eval:3"] {
            let track = resolve_track(name).unwrap();
            let mut driver = PolicyDriver::new(version.clone(), track, &config).unwrap();
            if let Some(trick) = trick {
                driver.sabotage.toggle(trick);
            }
            // Net progress summed over restarts at the line.
            let (mut total, mut last) = (0.0, 0.0);
            for _ in 0..1800 {
                driver.step();
                let now = driver.racer().progress.distance;
                if now >= last - 5.0 {
                    total += now - last;
                }
                last = now;
            }
            restarts += driver.restarts;
            row += &format!("{total:>9.0}");
        }
        println!(
            "{:<18}{row}{restarts:>9}",
            trick.map_or("nada", Trick::label)
        );
    }
}
