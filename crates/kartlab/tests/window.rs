//! How the 320x180 canvas lands on a window: whole magnification, black bars around it.

use kart_render::surface::Surface;
use kartlab::app::window::{present, scale_for, to_canvas};

#[test]
fn the_canvas_is_magnified_by_the_largest_integer_that_fits() {
    for (width, height, scale) in [
        (320, 180, 1),
        (640, 360, 2),
        (1280, 720, 4),
        (1366, 768, 4),
        (1920, 1080, 6),
        (2560, 1440, 8),
        // Never less than one, even when the canvas does not fit.
        (200, 100, 1),
    ] {
        assert_eq!(scale_for(width, height), scale, "{width}x{height}");
    }
}

#[test]
fn every_canvas_pixel_becomes_a_square_block_and_nothing_is_added() {
    let mut canvas = Surface::new(320, 180);
    for i in 0..320 * 180 {
        canvas.set(i % 320, i / 320, i as u32 + 1);
    }
    // 3x, with bars of 5 columns and 7 rows.
    let (width, height) = (970, 554);
    let mut window = vec![u32::MAX; (width * height) as usize];
    present(&canvas, &mut window, width, height);
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let (cx, cy) = to_canvas((f64::from(x), f64::from(y)), width, height);
            let inside = (0..320).contains(&cx) && (0..180).contains(&cy);
            let expected = if inside {
                (cy * 320 + cx + 1) as u32
            } else {
                0
            };
            assert_eq!(window[(y * width as i32 + x) as usize], expected, "{x},{y}");
        }
    }
    assert_eq!(to_canvas((5.0, 7.0), width, height), (0, 0));
    assert_eq!(to_canvas((964.9, 546.9), width, height), (319, 179));
    assert_eq!(to_canvas((4.0, 6.0), width, height), (-1, -1));
}
