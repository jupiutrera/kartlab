//! Comparing pictures with the ones recorded from the Python version.
#![allow(dead_code)]

use std::path::PathBuf;

use kart_render::surface::Surface;

pub fn golden(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name)
}

pub fn golden_json<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let text = std::fs::read_to_string(golden(name)).expect("the golden file is in the repository");
    serde_json::from_str(&text).expect("the golden file has the expected shape")
}

/// The pictures were recorded on Windows, where they have to be equal. The sines and square roots
/// of other systems differ in the last digit, which moves the odd pixel one place: there a few
/// may differ, and a glow by a shade.
const EXACT: bool = cfg!(windows);
const SLACK: usize = if EXACT { 0 } else { 40 };
const SHADE: u32 = if EXACT { 0 } else { 16 };

fn alike(a: u32, b: u32) -> bool {
    [0, 8, 16]
        .iter()
        .all(|shift| (a >> shift & 0xFF).abs_diff(b >> shift & 0xFF) <= SHADE)
}

/// How many pixels of two pictures differ.
pub fn differing(ours: &Surface, theirs: &Surface) -> usize {
    assert_eq!(ours.size(), theirs.size());
    ours.pixels
        .iter()
        .zip(&theirs.pixels)
        .filter(|&(&a, &b)| !alike(a, b))
        .count()
}

/// Fail unless `ours` is the golden picture `name` but for `allowed` pixels. What differs is left
/// in `target/pictures/`: ours, and a copy with the wrong pixels in magenta.
pub fn assert_picture(ours: &Surface, name: &str, allowed: usize) {
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("../pictures");
    let shown = folder.join(name);
    let theirs = Surface::load_png(&golden(name));
    let wrong = theirs
        .as_ref()
        .map_or(usize::MAX, |theirs| differing(ours, theirs));
    if wrong > allowed + SLACK {
        ours.save_png(&shown).expect("the picture can be written");
        if let Ok(theirs) = theirs {
            let mut marked = theirs.clone();
            for (pixel, (a, b)) in marked
                .pixels
                .iter_mut()
                .zip(ours.pixels.iter().zip(&theirs.pixels))
            {
                *pixel = if a == b {
                    *pixel >> 2 & 0x003F_3F3F
                } else {
                    0x00FF_00FF
                };
            }
            marked
                .save_png(&shown.with_extension("diff.png"))
                .expect("the picture can be written");
        }
        panic!(
            "{wrong} pixels differ from {name} ({allowed} allowed); see {}",
            shown.display()
        );
    }
}
