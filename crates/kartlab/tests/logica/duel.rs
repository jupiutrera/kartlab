//! The duel: which generations race, what a lap decides and what is kept of it.

use kart_core::env::EnvConfig;
use kartlab::paths::Paths;
use kartlab::play::duel::{
    BUSY, Duel, DuelOptions, Generation, LIVES, Ladder, Verdict, mark_file, practice, try_out,
};
use kartlab::play::pilots::{CROSSING_REFUSAL, Circuit, EVAL_REFUSAL};
use kartlab::play::rival::best_laps;
use kartlab::play::training::{Folders, hold_lock};

use super::rival::lap;
use super::training::write_job;
use super::{Folder, careful_policy, fixed, harbor};

/// A generation whose lap of 1000 m takes `time`.
fn generation(steps: u64, time: f64) -> Generation {
    Generation {
        steps,
        drive: lap(1000.0, [time / 4.0; 4]),
        beginner: false,
        veteran: false,
    }
}

fn beginner(steps: u64) -> Generation {
    Generation {
        beginner: true,
        ..generation(steps, 9.0)
    }
}

/// Two beginners and generations with these laps.
fn ladder(times: &[f64]) -> Ladder {
    let mut ladder = Ladder::default();
    ladder.offer(beginner(0));
    ladder.offer(beginner(16_000));
    for (time, k) in times.iter().zip(2..) {
        ladder.offer(generation(k * 50_000, *time));
    }
    ladder.complete = true;
    ladder
}

fn duel(folder: &Folder, times: &[f64]) -> Duel {
    Duel::against(ladder(times), folder.0.join("pilots/x/duelo.json"))
}

#[test]
fn practice_is_told_in_the_time_it_takes_at_the_wheel() {
    let told = [0, 16_000, 64_000, 150_000, 1_000_000, 12_000_000].map(practice);
    assert_eq!(told, ["0 min", "18 min", "1,2 h", "2,8 h", "19 h", "222 h"]);
}

#[test]
fn only_generations_clearly_faster_than_the_last_one_race() {
    let times = |ladder: &Ladder| -> Vec<f64> {
        let laps = ladder.rungs.iter().map(Generation::lap_time);
        laps.map(|time| (time * 100.0).round() / 100.0).collect()
    };
    // 49.9 is hardly any faster than 50, and 55 is a step back.
    let mut ladder = ladder(&[50.0, 49.9, 55.0, 49.6, 47.0]);
    assert_eq!(times(&ladder), [50.0, 49.6, 47.0]);
    assert_eq!((ladder.beginners.len(), ladder.count()), (2, 4));
    // Once one of them can drive, the ones that leave the road are of no interest.
    ladder.offer(beginner(32_000));
    assert_eq!(ladder.beginners.len(), 2);

    let mut crowd = Ladder::default();
    for steps in 0..9 {
        crowd.offer(beginner(steps));
    }
    assert_eq!(crowd.beginners.len(), 4);
}

#[test]
fn beating_a_generation_brings_the_next_one_and_the_last_one_ends_it() {
    let folder = Folder::new("duel-won");
    let mut duel = duel(&folder, &[50.0, 45.0]);
    assert!(duel.rival().is_none() && duel.beginners().len() == 2);
    // The beginners never get there: any lap beats them.
    assert_eq!(duel.on_lap(90.0), Verdict::Beaten);
    assert!(duel.beginners().is_empty());
    assert_eq!((duel.number(), duel.rival().unwrap().steps), (2, 100_000));
    // A tie, as it reads on screen, is for the player.
    assert_eq!(duel.on_lap(50.004), Verdict::Beaten);
    assert_eq!(duel.on_lap(44.0), Verdict::Won);
    assert!(duel.is_over() && duel.lives == LIVES && duel.beaten == 3);
    assert_eq!(duel.on_lap(40.0), Verdict::Over, "nothing counts after it");
    let laps: Vec<_> = duel.laps.iter().map(|l| (l.generation, l.won)).collect();
    assert_eq!(laps, [(1, true), (2, true), (3, true)]);
    assert_eq!(duel.laps[0].ai, None);
}

#[test]
fn a_lost_lap_costs_a_life_and_the_same_generation_comes_again() {
    let folder = Folder::new("duel-lost");
    let mut duel = duel(&folder, &[50.0, 45.0]);
    duel.on_lap(90.0);
    assert_eq!(duel.on_lap(50.01), Verdict::Lost);
    assert_eq!((duel.lives, duel.number()), (LIVES - 1, 2));
    assert_eq!(duel.on_lap(49.0), Verdict::Beaten);
    assert_eq!(duel.lives, LIVES - 1, "no life comes back");
    assert_eq!(duel.on_lap(46.0), Verdict::Lost);
    assert_eq!(duel.on_lap(46.0), Verdict::Over);
    assert!(duel.is_over());

    duel.restart();
    assert_eq!((duel.lives, duel.number(), duel.laps.len()), (LIVES, 1, 0));
    assert!(!duel.is_over() && duel.beginners().len() == 2);
}

#[test]
fn while_the_next_generation_is_learning_laps_do_not_count() {
    let folder = Folder::new("duel-waiting");
    let mut duel = duel(&folder, &[]);
    duel.ladder.complete = false;
    assert_eq!(duel.on_lap(90.0), Verdict::Beaten);
    assert_eq!(duel.on_lap(50.0), Verdict::Waiting);
    assert_eq!((duel.lives, duel.beaten, duel.laps.len()), (LIVES, 1, 1));
    duel.ladder.offer(generation(200_000, 48.0));
    assert_eq!(duel.on_lap(50.0), Verdict::Lost);
    assert_eq!(duel.on_lap(47.0), Verdict::Beaten);
    // If it turns out that there are no more, the next lap says so.
    duel.ladder.complete = true;
    assert_eq!(duel.on_lap(60.0), Verdict::Won);

    // An AI that could not learn is not beaten.
    duel.restart();
    duel.problem = Some("no".to_owned());
    assert_eq!(duel.on_lap(50.0), Verdict::Waiting);
    assert_eq!(duel.beaten, 0);
}

#[test]
fn the_mark_of_a_circuit_is_kept_only_when_it_is_better() {
    let folder = Folder::new("duel-mark");
    let file = folder.0.join("pilots/x/duelo.json");
    let play = |laps: &[f64]| {
        let mut duel = duel(&folder, &[50.0, 45.0]);
        for &time in laps {
            duel.on_lap(time);
        }
        (duel.mark, duel.is_record(), duel.save_mark())
    };
    assert_eq!(play(&[]), (0, false, true));
    assert!(!file.exists(), "nothing beaten, nothing to keep");
    assert_eq!(play(&[90.0, 49.0]), (0, true, true));
    assert_eq!(play(&[90.0]), (2, false, true));
    assert_eq!(play(&[90.0, 49.0, 44.0]), (2, true, true));
    assert_eq!(play(&[]).0, 3);
    std::fs::write(&file, "{").unwrap();
    assert_eq!(play(&[]).0, 0, "a broken file is no mark");

    let paths = Paths::new(&folder.0);
    let of = |name: &str| mark_file(&paths, &Circuit::from_choice(&paths, name).unwrap().track);
    assert_ne!(of("harbor"), of("canyon"));
}

#[test]
fn an_ai_is_tried_out_from_the_line() {
    let (track, config) = (harbor(), EnvConfig::default());
    let at = |version: kartlab::play::drivers::Version, steps, side| {
        try_out(
            kartlab::play::drivers::Version { steps, ..version },
            &track,
            &config,
            side,
        )
    };
    let able = || kartlab::play::drivers::Version::new(careful_policy(2.0));
    let best = best_laps(&able(), &track, &config).unwrap();
    let tried = at(able(), 200_000, 0.0).expect("it laps harbor");
    assert!(!tried.beginner && !tried.veteran && tried.steps == 200_000);
    assert!((tried.lap_time() - best.best().lap_time).abs() < 0.2);

    // One that turns always the same way leaves the road, and that is how it ends.
    let lost = at(fixed(0.3, 1.0), 16_000, 2.0).expect("a beginner");
    assert!(lost.beginner && lost.lap_time() < 30.0);
    let (x, y, _) = lost.drive.pose_at(0.0);
    assert!((track.locate(x, y).lateral - 2.0).abs() < 0.05);
    let (x, y) = lost.wreck();
    assert!(track.locate(x, y).lateral.abs() > track.half_width);
    // It sets off in time to end in front of the player.
    assert!(lost.head_start() < lost.lap_time());
    assert!(
        at(fixed(0.3, 1.0), 100_000, 0.0).is_none(),
        "too old for it"
    );
}

#[test]
fn a_duel_that_cannot_start_says_why_and_leaves_nothing() {
    let folder = Folder::new("duel-refused");
    let paths = Paths::new(&folder.0);
    let start = |circuit: Circuit| {
        let options = DuelOptions::new(circuit, folder.0.join("no-such-program"));
        Duel::start(&paths, &options).err().expect("it cannot")
    };
    let bridge = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tracks/ocho_puente.json")
        .to_string_lossy()
        .into_owned();
    let bridge = Circuit::from_choice(&paths, &bridge).unwrap();
    assert_eq!(start(bridge), CROSSING_REFUSAL);
    let evaluation = Circuit::from_choice(&paths, "eval:1").err();
    assert_eq!(evaluation.as_deref(), Some(EVAL_REFUSAL));
    assert!(!folder.0.join("pilots").exists());

    let harbor = || Circuit::from_choice(&paths, "harbor").unwrap();
    assert!(start(harbor()).starts_with("no se pudo lanzar"));

    // One training at a time.
    let folders = Folders::in_root(&folder.0);
    let stop = folders.logs.join("train-7.stop");
    write_job(&folders, std::process::id(), &stop, 2);
    let _lock = hold_lock(&stop).unwrap();
    assert_eq!(start(harbor()), BUSY);
}
