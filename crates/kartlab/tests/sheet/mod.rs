//! Comparing frames with the strips of pictures recorded from the Python version.

use std::path::PathBuf;

use kart_render::palette::{palette, rgb};
use kart_render::rect::Rect;
use kart_render::surface::Surface;
use kart_render::{CANVAS_H, CANVAS_W};

/// An empty frame of the flat background the references are painted on.
pub fn frame() -> Surface {
    Surface::filled(CANVAS_W, CANVAS_H, rgb(30))
}

pub fn palette_only(picture: &Surface) -> bool {
    let colours = &palette().rgb;
    picture.pixels.iter().all(|pixel| colours.contains(pixel))
}

/// Fail unless the frames, one under the other, are the golden picture `name`. What differs is
/// left in `target/pictures/`: ours, and a copy with the wrong pixels in magenta.
pub fn assert_strip(frames: &[Surface], name: &str) {
    assert_strip_around(frames, name, None);
}

/// The same, but for a `hole` in every frame: what the Python version did not have.
pub fn assert_strip_around(frames: &[Surface], name: &str, hole: Option<Rect>) {
    let mut ours = Surface::new(CANVAS_W, CANVAS_H * frames.len() as i32);
    for (picture, k) in frames.iter().zip(0..) {
        assert!(
            palette_only(picture),
            "{name}, frame {k}: not a palette ink"
        );
        ours.blit(picture, 0, k * CANVAS_H);
    }
    let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    let theirs = Surface::load_png(&golden).expect("the golden picture is in the repository");
    assert_eq!(
        ours.size(),
        theirs.size(),
        "{name}: a different number of frames"
    );
    let wrong: Vec<usize> = ours
        .pixels
        .iter()
        .zip(&theirs.pixels)
        .enumerate()
        .filter_map(|(at, (a, b))| (a != b).then_some(at))
        .filter(|&at| {
            let (x, y) = (at as i32 % CANVAS_W, at as i32 / CANVAS_W % CANVAS_H);
            hole.is_none_or(|hole| !hole.contains((x, y)))
        })
        .collect();
    if wrong.is_empty() {
        return;
    }
    let shown = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("../pictures")
        .join(name);
    ours.save_png(&shown).expect("the picture can be written");
    let mut marked = theirs.clone();
    for pixel in &mut marked.pixels {
        *pixel = *pixel >> 2 & 0x003F_3F3F;
    }
    let mut frames: Vec<usize> = Vec::new();
    for &at in &wrong {
        marked.pixels[at] = 0x00FF_00FF;
        frames.push(at / (CANVAS_W * CANVAS_H) as usize);
    }
    frames.dedup();
    marked
        .save_png(&shown.with_extension("diff.png"))
        .expect("the picture can be written");
    panic!(
        "{} pixels differ from {name}, in frames {frames:?}; see {}",
        wrong.len(),
        shown.display()
    );
}
