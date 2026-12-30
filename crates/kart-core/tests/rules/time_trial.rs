//! Records: what counts as a lap, what is kept on disk and what the ghost and the gap show.

use std::fs;
use std::sync::Arc;

use kart_core::autopilot::Autopilot;
use kart_core::drift::{DriftState, step_drift};
use kart_core::kart::{DT, KartParams, KartState, step_kart};
use kart_core::race::{Racer, Start};
use kart_core::timetrial::{
    LapEvent, PHYSICS_VERSION, Record, RecordStore, Sample, Signature, TimeTrial, record_filename,
};
use kart_core::track::Track;
use kart_core::tracksets::{eval_track, showcase_track};

use super::harbor;

/// An empty folder of its own, removed when the test ends.
struct Folder(std::path::PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("kartlab-tt-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn store(&self) -> RecordStore {
        RecordStore::new(&self.0)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Run {
    racer: Racer,
    trial: TimeTrial,
    pilot: Autopilot,
}

impl Run {
    fn new(track: &Arc<Track>, folder: &Folder) -> Self {
        let racer = Racer::new(track.clone(), Start::default());
        let mut trial = TimeTrial::new(track.clone(), folder.store());
        trial.begin(&racer, true);
        let pilot = Autopilot::new(track, &racer.params);
        Self {
            racer,
            trial,
            pilot,
        }
    }

    fn step(&mut self, throttle: f64, manual: bool) -> Option<LapEvent> {
        let (steer, pedal) = self.pilot.act(&self.racer);
        self.racer.step(steer, pedal * throttle);
        self.trial.update(&self.racer, manual)
    }

    fn lap(&mut self, throttle: f64, manual: bool) -> LapEvent {
        (0..60 * 400)
            .find_map(|_| self.step(throttle, manual))
            .expect("no lap completed in 400 s")
    }

    fn drive(&mut self, steps: usize, steer: f64, throttle: f64) {
        for _ in 0..steps {
            self.racer.step(steer, throttle);
            assert!(self.trial.update(&self.racer, true).is_none());
        }
    }
}

/// One autopilot lap of the harbor.
fn lap() -> Record {
    let folder = Folder::new(&format!("lap-{:?}", std::thread::current().id()));
    let mut run = Run::new(&harbor(), &folder);
    assert!(run.lap(1.0, true).record);
    run.trial.record.clone().unwrap()
}

/// The same lap driven `factor` times as slowly.
fn scaled(record: &Record, factor: f64) -> Record {
    let samples = record
        .samples()
        .iter()
        .map(|s| Sample {
            t: s.t * factor,
            ..*s
        })
        .collect();
    Record::new(
        record.lap_time * factor,
        samples,
        record.signature.clone(),
        record.physics_version,
    )
}

fn reshaped(track: &Track, points: Vec<[f64; 2]>) -> Arc<Track> {
    Arc::new(Track::new(
        points,
        track.width,
        track.name.clone(),
        track.clearance,
    ))
}

fn rotated(track: &Track, by: usize) -> Arc<Track> {
    let mut points = track.points.clone();
    points.rotate_left(by);
    reshaped(track, points)
}

#[test]
fn a_worse_lap_never_replaces_a_record_saved_meanwhile_from_another_window() {
    let (folder, track) = (Folder::new("windows"), harbor());
    let mut run = Run::new(&track, &folder);
    folder.store().save(&track, &scaled(&lap(), 0.9)).unwrap();
    let better = folder.store().load(&track).unwrap().unwrap();
    let event = run.lap(1.0, true);
    assert!(event.valid && !event.record);
    assert_eq!(event.previous, Some(better.lap_time));
    assert_eq!(folder.store().load(&track).unwrap().unwrap(), better);
}

#[test]
fn a_saved_record_loads_again_from_a_small_utf8_file_with_unix_line_ends() {
    let (folder, track, record) = (Folder::new("round"), harbor(), lap());
    let path = folder.store().save(&track, &record).unwrap();
    assert_eq!(
        path.file_name().unwrap().to_string_lossy(),
        record_filename(&track)
    );
    let text = fs::read_to_string(&path).unwrap();
    assert!(!text.contains('\r') && text.ends_with("}\n") && text.len() < 200_000);
    assert!(text.contains("\"name\":\"Puerto\""));
    let loaded = folder.store().load(&track).unwrap().unwrap();
    assert_eq!(loaded, record);
    assert_eq!(loaded.to_json(), text);
    assert_eq!(
        fs::read_dir(&folder.0).unwrap().count(),
        1,
        "no temporary files left"
    );
}

#[test]
fn the_file_name_keeps_the_letters_of_the_track_name() {
    let base = showcase_track("canyon").unwrap();
    let track = Arc::new(Track::new(
        base.points.clone(),
        base.width,
        "Cañón del Águila",
        base.clearance,
    ));
    assert!(record_filename(&track).starts_with("canon-del-aguila-"));
    let nameless = Arc::new(Track::new(
        base.points.clone(),
        base.width,
        "¡!",
        base.clearance,
    ));
    assert!(record_filename(&nameless).starts_with("circuito-"));
}

#[test]
fn the_identity_of_a_track_is_its_shape_not_its_start_sample() {
    let track = harbor();
    let stretched = reshaped(
        &track,
        track
            .points
            .iter()
            .map(|p| [p[0] * 1.1, p[1] * 1.1])
            .collect(),
    );
    assert_ne!(record_filename(&stretched), record_filename(&track));
    assert_eq!(
        record_filename(&rotated(&track, 8)),
        record_filename(&track)
    );
    let (a, b) = (eval_track(0).unwrap(), eval_track(0).unwrap());
    assert_eq!(record_filename(&a), record_filename(&b));
    assert_eq!(Signature::of(&a), Signature::of(&b));
    assert_ne!(
        record_filename(&a),
        record_filename(&eval_track(1).unwrap())
    );
}

#[test]
fn a_record_of_other_physics_or_of_a_changed_track_is_not_used() {
    let (folder, track, record) = (Folder::new("other"), harbor(), lap());
    let store = folder.store();
    let canyon = showcase_track("canyon").unwrap();
    assert_eq!(store.load(&canyon), Ok(None), "another track has no record");

    let mut newer = record.clone();
    newer.physics_version += 1;
    store.save(&track, &newer).unwrap();
    assert!(store.load(&track).unwrap_err().contains("física"));

    store.save(&track, &record).unwrap();
    let mut points = track.points.clone();
    let third = points.len() / 3;
    points[third][0] += 1.0; // a metre-wide bump
    let changed = reshaped(&track, points);
    fs::copy(store.path_for(&track), store.path_for(&changed)).unwrap();
    assert!(store.load(&changed).unwrap_err().contains("circuito"));
    assert!(store.load(&track).unwrap().is_some());
}

#[test]
fn the_signature_tolerates_platform_noise_but_not_a_moved_finish_line() {
    let (track, record) = (harbor(), lap());
    let noisy = track
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| [p[0] + 1e-9 * (i % 3) as f64, p[1] - 1e-9])
        .collect();
    assert!(record.signature.matches(&reshaped(&track, noisy)));
    assert!(!record.signature.matches(&rotated(&track, 8)));
}

#[test]
fn a_record_from_another_finish_line_moves_the_line_back_where_it_was() {
    let (folder, track, record) = (Folder::new("line"), harbor(), lap());
    let store = folder.store();
    assert!(
        Arc::ptr_eq(&store.with_record_line(track.clone()), &track),
        "no record"
    );
    store.save(&track, &record).unwrap();
    assert!(
        Arc::ptr_eq(&store.with_record_line(track.clone()), &track),
        "same line"
    );
    let moved = rotated(&track, 77);
    assert!(store.load(&moved).is_err());
    let restored = store.with_record_line(moved);
    assert_eq!(restored.points, track.points);
    assert_eq!(store.load(&restored).unwrap().unwrap(), record);
}

#[test]
fn a_broken_file_never_stops_the_game() {
    let (folder, track, record) = (Folder::new("broken"), harbor(), lap());
    let store = folder.store();
    let good = record.to_json();
    let huge = format!("1{}", "0".repeat(400));
    let mut broken: Vec<Vec<u8>> = [
        "",
        "{",
        "[]",
        r#"{"format": "kartlab-record"}"#,
        r#"{"format":"kartlab-record","version":1,"physics_version":1,"lap_time":NaN}"#,
    ]
    .iter()
    .map(|text| text.as_bytes().to_vec())
    .collect();
    broken.push(b"\xff\xfe\x00 not utf8".to_vec());
    broken.extend([good.len() / 2, good.len() - 3, 10].map(|cut| good.as_bytes()[..cut].to_vec()));
    // Columns of different lengths, time going backwards and numbers that do not fit.
    let x_start = good.find("\"x\": [").unwrap() + 6;
    let comma = x_start + good[x_start..].find(',').unwrap();
    broken.push(format!("{}{}", &good[..x_start], &good[comma + 1..]).into_bytes());
    broken.push(good.replacen("\"t\": [0,", "\"t\": [0,-1,", 1).into_bytes());
    broken.push(format!("{}{huge},{}", &good[..x_start], &good[comma + 1..]).into_bytes());
    broken.push(
        good.replacen("\"width\":13.0", &format!("\"width\":{huge}"), 1)
            .into_bytes(),
    );
    for content in broken {
        fs::write(store.path_for(&track), &content).unwrap();
        let trial = TimeTrial::new(track.clone(), store.clone());
        assert!(trial.record.is_none());
        assert!(trial.problem.unwrap().contains("dañado"));
    }
}

#[test]
fn the_first_lap_is_the_record_and_only_a_faster_one_replaces_it() {
    let (folder, track) = (Folder::new("first"), harbor());
    let mut run = Run::new(&track, &folder);
    let first = run.lap(1.0, true);
    assert!(first.record && first.previous.is_none() && first.saved);
    let best = run.trial.record.as_ref().unwrap().lap_time;
    assert!((best - first.lap_time).abs() < 1e-6);
    let slow = run.lap(0.4, true);
    assert!(!slow.record && slow.lap_time > best && slow.previous == Some(best));
    assert_eq!(run.trial.last_lap, Some(slow.lap_time));
    assert_eq!(folder.store().load(&track).unwrap().unwrap().lap_time, best);

    let slower = scaled(run.trial.record.as_ref().unwrap(), 1.2);
    folder.store().save(&track, &slower).unwrap();
    let mut run = Run::new(&track, &folder);
    let event = run.lap(1.0, true);
    assert!(event.record && event.previous == Some(slower.lap_time));
    let saved = folder.store().load(&track).unwrap().unwrap();
    assert!((saved.lap_time - event.lap_time).abs() < 1e-6);
}

#[test]
fn only_a_whole_lap_driven_by_hand_from_the_line_sets_a_record() {
    let (folder, track) = (Folder::new("hand"), harbor());
    let path = folder.store().save(&track, &scaled(&lap(), 1.6)).unwrap();
    let before = fs::read(&path).unwrap();
    let mut run = Run::new(&track, &folder);
    // A fast partial lap, then a reset: the next lap starts from scratch.
    for _ in 0..60 * 20 {
        assert!(run.step(1.0, true).is_none());
    }
    run.racer.reset(Start::default());
    run.trial.begin(&run.racer, true);
    assert_eq!(run.trial.samples().len(), 1);
    let piloted = run.lap(1.0, false);
    assert!(!piloted.record && piloted.lap_time < run.trial.record.as_ref().unwrap().lap_time);
    // The lap that began under the autopilot stays void if you take over halfway...
    assert!(!run.lap(1.0, true).record);
    assert_eq!(fs::read(&path).unwrap(), before);
    // ...and the next one, driven by hand from the line, counts.
    assert!(run.lap(1.0, true).record);
    assert_ne!(fs::read(&path).unwrap(), before);
}

#[test]
fn a_lap_count_without_the_distance_and_going_back_and_forth_set_nothing() {
    let (folder, track) = (Folder::new("fake"), harbor());
    let mut run = Run::new(&track, &folder);
    run.drive(30, 0.0, 1.0);
    run.racer.progress.laps = 1;
    run.racer.lap_times.push(10.0);
    let event = run.trial.update(&run.racer, true).unwrap();
    assert!(!event.record && !event.valid && run.trial.record.is_none());
    let mut run = Run::new(&track, &folder);
    run.drive(300, 0.0, 1.0);
    run.drive(300, 0.0, -1.0);
    assert!(run.racer.laps() == 0 && run.trial.record.is_none());
    assert!(!folder.store().path_for(&track).exists());
}

#[test]
fn drifted_laps_are_recorded_too() {
    let (folder, track) = (Folder::new("drift"), harbor());
    let mut run = Run::new(&track, &folder);
    let mut drift = DriftState::default();
    let event = (0..60 * 400).find_map(|step| {
        let (steer, throttle) = run.pilot.act(&run.racer);
        drift.hold = steer > 0.4 && step % 300 < 150;
        run.racer.step_drifting(steer, throttle, &mut drift);
        run.trial.update(&run.racer, true)
    });
    assert!(event.unwrap().record);
}

#[test]
fn the_ghost_follows_the_lap_clock_without_jumps_waits_at_the_line_and_hides() {
    let (folder, track, record) = (Folder::new("ghost"), harbor(), lap());
    let mut previous = record.pose_at(0.0);
    let mut t = 0.0;
    while t < record.lap_time + 1.0 {
        t += DT / 3.0;
        let pose = record.pose_at(t);
        let step = (pose.0 - previous.0).hypot(pose.1 - previous.1);
        assert!(
            step < 0.35 * KartParams::default().max_speed * DT,
            "a jump of {step} m"
        );
        assert!((pose.2 - previous.2).abs() < 0.1);
        previous = pose;
    }
    let sample = record.samples()[record.samples().len() / 2];
    assert_eq!(
        record.pose_at(sample.t),
        (sample.x, sample.y, sample.heading)
    );
    assert_eq!(record.pose_at(-5.0), record.pose_at(0.0));
    assert_eq!(
        record.pose_at(record.lap_time + 9.0),
        record.pose_at(record.lap_time)
    );

    assert_eq!(
        TimeTrial::new(track.clone(), folder.store()).ghost_pose(1.0),
        None
    );
    folder.store().save(&track, &record).unwrap();
    let trial = TimeTrial::new(track, folder.store());
    let start = trial.ghost_pose(0.0).unwrap();
    let end = trial.ghost_pose(record.lap_time).unwrap();
    assert!((start.0 - end.0).hypot(start.1 - end.1) < 3.0);
    assert!(trial.ghost_pose(record.lap_time + 0.5).is_some());
    assert!(trial.ghost_pose(record.lap_time + 5.0).is_none());
}

#[test]
fn the_gap_is_by_distance_driven_signed_and_smooth() {
    let (folder, track, record) = (Folder::new("gap"), harbor(), lap());
    folder.store().save(&track, &record).unwrap();
    let mut run = Run::new(&track, &folder);
    let mut previous = None;
    for step in 0..(record.lap_time / DT) as usize - 5 {
        run.step(1.0, true);
        let delta = run.trial.delta.unwrap();
        if let Some(previous) = previous {
            assert!(f64::abs(delta - previous) < 0.02, "the gap on screen jumps");
        }
        previous = Some(delta);
        if step > 30 {
            let worst = delta.abs().max(run.trial.raw_delta.unwrap().abs());
            assert!(worst < 0.05, "gap of {worst} s on an identical lap");
        }
    }
    for (factor, sign) in [(1.1, -1.0), (0.9, 1.0)] {
        folder
            .store()
            .save(&track, &scaled(&record, factor))
            .unwrap();
        let mut run = Run::new(&track, &folder);
        for _ in 0..60 * 30 {
            run.step(1.0, true);
        }
        assert!(run.trial.delta.unwrap() * sign > 1.0);
    }
    folder.store().save(&track, &record).unwrap();
    let mut run = Run::new(&track, &folder);
    run.drive(120, 0.0, 0.0); // two seconds waiting at the line
    assert!(run.trial.raw_delta.unwrap() > 1.9);
}

#[test]
fn the_time_at_a_distance_is_the_first_time_it_was_reached() {
    let d = [0.0, 0.0, 0.0, 1.0, 2.0, 1.5, 1.0, 2.5, 3.0];
    let samples = d
        .iter()
        .enumerate()
        .map(|(i, &d)| Sample {
            t: i as f64 * 0.5,
            d,
            ..Sample::default()
        })
        .collect();
    let record = Record::new(4.0, samples, Signature::default(), 3);
    assert_eq!(record.time_at(0.0), 0.0);
    assert!((record.time_at(2.0) - 2.0).abs() < 1e-12);
    assert!((record.time_at(2.5) - 3.5).abs() < 1e-12);
    assert_eq!(record.time_at(99.0), 4.0);
    assert_eq!(record.time_at(-1.0), 0.0);
}

/// 600 steps of fixed inputs over asphalt and two grass stretches, so that every physics
/// parameter shows in the final state.
fn fingerprint(drifting: bool, params: &KartParams) -> [f64; 5] {
    let mut kart = KartState::default();
    let mut drift = DriftState::default();
    for step in 0..600 {
        let steer = if (100..400).contains(&step) {
            0.6
        } else {
            -0.2
        };
        let grass = (200..260).contains(&step) || (430..500).contains(&step);
        let throttle = if step < 520 { 1.0 } else { 0.0 };
        if drifting {
            drift.hold = (150..330).contains(&step);
            step_drift(&mut kart, steer, throttle, grass, params, DT, &mut drift);
        } else {
            step_kart(&mut kart, steer, throttle, grass, params, DT);
        }
    }
    [kart.x, kart.y, kart.heading, kart.vx, kart.vy]
}

/// If this fails, the physics changed: bump `PHYSICS_VERSION` and these numbers together, so
/// that old records are ignored.
#[test]
fn physics_fingerprint() {
    assert_eq!(PHYSICS_VERSION, 3);
    let pinned = [
        (
            false,
            [
                46.65317995,
                80.2135172412,
                1.5081925968,
                0.4222852541,
                9.677378705,
            ],
        ),
        (
            true,
            [
                18.5753618667,
                71.8692185505,
                1.8487398,
                -2.8331828527,
                9.2591821099,
            ],
        ),
    ];
    for (drifting, expected) in pinned {
        let got = fingerprint(drifting, &KartParams::default());
        for (got, expected) in got.iter().zip(expected) {
            assert!((got - expected).abs() < 1e-8, "{got} instead of {expected}");
        }
    }
}

/// The turbo of the start did not need another `PHYSICS_VERSION`: a step is the same as ever, and
/// a lap from standstill is still slower than one that crosses the line at full speed.
#[test]
fn the_best_start_does_not_make_the_first_lap_the_fastest() {
    let circuits = ["harbor", "canyon", "plateau"].map(|key| showcase_track(key).unwrap());
    for track in circuits
        .into_iter()
        .chain((0..5).map(|k| eval_track(k).unwrap()))
    {
        let laps = |charge: f64| {
            let mut racer = Racer::new(track.clone(), Start::default());
            let pilot = Autopilot::new(&track, &racer.params);
            let mut drift = DriftState::default();
            drift.launch(charge);
            while racer.laps() < 2 {
                let (steer, throttle) = pilot.act(&racer);
                racer.step_drifting(steer, throttle, &mut drift);
            }
            racer.lap_times
        };
        let (plain, best) = (laps(0.0), laps(1.0));
        assert!(
            plain[0] - best[0] > 0.5,
            "{}: {plain:?}, {best:?}",
            track.name
        );
        assert!(
            best[0] > plain[1] + 0.2,
            "{}: {plain:?}, {best:?}",
            track.name
        );
    }
}

#[test]
fn the_two_eights_keep_separate_records() {
    let load = |name: &str| {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
        kart_core::trackfile::load_track_file(&file.join(name)).expect("a valid track")
    };
    let (flat, bridge) = (load("ocho.json"), load("ocho_puente.json"));
    assert_ne!(flat.name, bridge.name);
    assert_ne!(
        kart_core::timetrial::record_filename(&flat),
        kart_core::timetrial::record_filename(&bridge)
    );
}
