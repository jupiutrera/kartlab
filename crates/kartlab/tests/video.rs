//! Videos: what is drawn (no ffmpeg needed) and what ends up in the file (skipped, with a
//! line saying why, on a computer without ffmpeg).

use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use kart_core::rng::Rng;
use kart_render::surface::Surface;
use kart_train::policy::{Policy, SavedPolicy};
use kart_train::run::RunPaths;
use kartlab::video::{Kind, Production, Request, VideoWriter, find_ffmpeg};

/// An empty folder of its own, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("kartlab-video-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A run trained on harbor with two versions whose pedal is down all the time.
fn tiny_run(folder: &Folder) -> RunPaths {
    let run = RunPaths {
        root: folder.0.join("run"),
    };
    fs::create_dir_all(run.checkpoints()).unwrap();
    fs::write(run.config(), "name: video\nenv:\n  track: harbor\n").unwrap();
    for (steps, throttle) in [(0, 0.4), (512, 0.9)] {
        let mut policy = Policy::new(18, 2, &[], 0.0, &mut Rng::new(0));
        for network in [&mut policy.actor, &mut policy.critic] {
            network.params.fill(0.0);
        }
        let end = policy.actor.params.len();
        policy.actor.params[end - 2..].copy_from_slice(&[0.0, throttle]);
        let saved = SavedPolicy {
            steps,
            policy,
            reward_scale: None,
        };
        saved.save(&run.checkpoint(steps)).unwrap();
        if steps == 512 {
            saved.save(&run.best_model()).unwrap();
        }
    }
    run
}

/// Half a second of driving per version or in all.
fn short(kind: Kind, run: &RunPaths, track: &str) -> Request {
    Request {
        track: Some(track.to_owned()),
        seconds: Some(0.5),
        laps: Some(1),
        targets: vec![0],
        ..Request::new(kind, run.clone())
    }
}

/// How many frames a video has and a fingerprint of all their pixels.
fn drawn(request: Request) -> (usize, u64) {
    let production = Production::load(request).unwrap();
    let (mut frames, mut print) = (0, 0xcbf2_9ce4_8422_2325_u64);
    production
        .draw(&mut |canvas: &Surface| {
            assert_eq!(canvas.size(), (320, 180));
            frames += 1;
            for &pixel in &canvas.pixels {
                print = (print ^ u64::from(pixel)).wrapping_mul(0x100_0000_01b3);
            }
            Ok(())
        })
        .unwrap();
    (frames, print)
}

#[test]
fn every_kind_of_video_has_its_frames_and_the_same_run_gives_the_same_picture() {
    let folder = Folder::new("frames");
    let run = tiny_run(&folder);
    // Two versions, the last with twice the time, each followed by half a second of fade out.
    let progression = drawn(short(Kind::Progression, &run, "harbor"));
    assert_eq!(progression.0, (29 + 30) + (59 + 30));
    // Three seconds of countdown, the driving, four seconds after the finish.
    let race = drawn(short(Kind::Race, &run, "plateau"));
    assert_eq!(race.0, 180 + 29 + 240);
    // The driving and three and a half seconds of results.
    let demo = drawn(short(Kind::Demo, &run, "plateau"));
    assert_eq!(demo.0, 29 + 210);
    assert_eq!(drawn(short(Kind::Demo, &run, "plateau")), demo);
}

#[test]
fn a_demo_on_the_training_track_is_warned_about() {
    let folder = Folder::new("warning");
    let run = tiny_run(&folder);
    let seen = Production::load(short(Kind::Demo, &run, "harbor")).unwrap();
    assert!(seen.warning.is_some_and(|w| w.contains("entrenamiento")));
    let unseen = Production::load(short(Kind::Demo, &run, "plateau")).unwrap();
    assert_eq!(unseen.warning, None);
}

#[test]
fn what_cannot_be_recorded_fails_before_the_first_frame() {
    let folder = Folder::new("fails");
    let run = tiny_run(&folder);
    let error = |request| Production::load(request).err().unwrap();
    assert!(error(short(Kind::Race, &run, "nowhere")).contains("Circuito no válido"));
    let empty = RunPaths {
        root: folder.0.join("empty"),
    };
    fs::create_dir_all(&empty.root).unwrap();
    fs::write(empty.config(), "name: empty\n").unwrap();
    assert!(error(short(Kind::Race, &empty, "harbor")).contains("no tiene versiones"));
    assert!(error(short(Kind::Demo, &empty, "harbor")).contains("best_model.json"));
}

#[test]
fn a_missing_ffmpeg_is_said_with_how_to_install_it() {
    let error = find_ffmpeg(Some(OsStr::new("no-such-ffmpeg"))).unwrap_err();
    for part in ["KARTLAB_FFMPEG", "no-such-ffmpeg", "Instálalo"] {
        assert!(error.contains(part), "{error}");
    }
}

// -- with ffmpeg ------------------------------------------------------------------------------

fn ffmpeg() -> Option<OsString> {
    let found = find_ffmpeg(std::env::var_os("KARTLAB_FFMPEG").as_deref());
    if let Err(reason) = &found {
        eprintln!("SKIPPED: {reason}");
    }
    found.ok()
}

/// What ffmpeg says about a file, and the number of frames it decodes from it.
fn probe(ffmpeg: &OsStr, video: &Path) -> (String, usize) {
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-i"])
        .arg(video)
        .args(["-map", "0:v:0", "-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let frames = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .count();
    (String::from_utf8_lossy(&output.stderr).into_owned(), frames)
}

#[test]
fn a_video_is_1080p60_h264_and_has_its_name_only_when_it_is_whole() {
    let Some(ffmpeg) = ffmpeg() else { return };
    let folder = Folder::new("writer");
    let out = folder.0.join("plain.mp4");
    let mut writer = VideoWriter::new(&ffmpeg, &out).unwrap();
    for i in 0..12 {
        writer
            .write(&Surface::filled(320, 180, (i * 20) << 16 | 0x50A0))
            .unwrap();
    }
    assert!(!out.exists());
    writer.finish().unwrap();
    assert_eq!(folder.files(), ["plain.mp4"]);
    let (says, frames) = probe(&ffmpeg, &out);
    assert_eq!(frames, 12);
    for part in ["h264", "yuv420p", "bt709", "1920x1080", "60 fps"] {
        assert!(says.contains(part), "{part} is not in: {says}");
    }
}

#[test]
fn a_video_that_is_not_finished_leaves_nothing_behind() {
    let Some(ffmpeg) = ffmpeg() else { return };
    let folder = Folder::new("abandoned");
    let mut writer = VideoWriter::new(&ffmpeg, &folder.0.join("a.mp4")).unwrap();
    let wrong = writer.write(&Surface::new(64, 36)).unwrap_err();
    assert!(wrong.contains("320x180"), "{wrong}");
    writer.write(&Surface::new(320, 180)).unwrap();
    drop(writer);
    assert_eq!(folder.files(), [""; 0]);
}

#[test]
fn a_whole_video_that_cannot_take_its_name_is_kept_and_said() {
    let Some(ffmpeg) = ffmpeg() else { return };
    let folder = Folder::new("busy");
    let out = folder.0.join("a.mp4");
    fs::create_dir(&out).unwrap(); // as when a player has the old video open
    let mut writer = VideoWriter::new(&ffmpeg, &out).unwrap();
    writer.write(&Surface::new(320, 180)).unwrap();
    let error = writer.finish().unwrap_err();
    assert!(error.contains("a.part.mp4"), "{error}");
    assert!(folder.0.join("a.part.mp4").is_file());
}

#[test]
fn when_ffmpeg_dies_its_last_words_are_shown() {
    let Some(ffmpeg) = ffmpeg() else { return };
    let folder = Folder::new("dies");
    // A container that ffmpeg does not know.
    let mut writer = VideoWriter::new(&ffmpeg, &folder.0.join("a.nothing")).unwrap();
    let canvas = Surface::new(320, 180);
    let refused = (0..600).find_map(|_| writer.write(&canvas).err());
    let failed = match refused {
        Some(error) => error,
        None => writer.finish().unwrap_err(),
    };
    assert!(
        failed.contains("ffmpeg ha fallado") && failed.contains("a.part.nothing"),
        "{failed}"
    );
}
