//! Lines, polygons, circles and ellipses with hard edges.
//!
//! The exact pixels matter: they are the ones pygame painted, so that the pictures recorded from
//! the first version of the game stay comparable. `tests/primitives.rs` has a few hundred shapes.

use crate::rect::Rect;
use crate::surface::Surface;

/// A coordinate without the noise of its last digits, which is not the same on every system: what
/// is centred on the screen falls exactly between two pixels, and a hair decided to which it went.
pub fn steady(v: f64) -> f64 {
    const GRID: f64 = (1 << 20) as f64;
    (v * GRID).round_ties_even() / GRID
}

/// The pixel nearest to a coordinate.
pub fn nearest(v: f64) -> i32 {
    steady(v).round_ties_even() as i32
}

/// Coordinates in pixels. Fractions are cut off, not rounded.
pub type Point = (f64, f64);

fn cell(point: Point) -> (i32, i32) {
    (point.0 as i32, point.1 as i32)
}

/// The cells of a one pixel line, both ends included (Bresenham).
fn walk(from: (i32, i32), to: (i32, i32), mut visit: impl FnMut(i32, i32)) {
    let (dx, dy) = ((to.0 - from.0).abs(), (to.1 - from.1).abs());
    let (step_x, step_y) = ((to.0 - from.0).signum(), (to.1 - from.1).signum());
    let mut error = if dx > dy { dx } else { -dy } / 2;
    let (mut x, mut y) = from;
    for _ in 0..=dx.max(dy) {
        visit(x, y);
        let before = error;
        if before > -dx {
            error -= dy;
            x += step_x;
        }
        if before < dy {
            error += dx;
            y += step_y;
        }
    }
}

/// A line `width` pixels thick. The thickness grows along the axis the line is steeper against,
/// so its ends are flat; an even width has its extra pixel to the right or below.
pub fn line(target: &mut Surface, colour: u32, from: Point, to: Point, width: i32) {
    if width < 1 {
        return;
    }
    let (from, to) = (cell(from), cell(to));
    let reach = Rect::new(
        from.0.min(to.0),
        from.1.min(to.1),
        (from.0 - to.0).abs() + 1,
        (from.1 - to.1).abs() + 1,
    );
    if !reach
        .inflated(2 * width, 2 * width)
        .overlaps(&target.clip())
    {
        return;
    }
    let steep = (from.0 - to.0).abs() <= (from.1 - to.1).abs();
    let before = (width - 1) / 2;
    walk(from, to, |x, y| match (width, steep) {
        (1, _) => target.set(x, y, colour),
        (_, true) => target.fill_rect(Rect::new(x - before, y, width, 1), colour),
        (_, false) => target.fill_rect(Rect::new(x, y - before, 1, width), colour),
    });
}

/// Consecutive lines through `points`, joined at the ends if `closed`.
pub fn lines(target: &mut Surface, colour: u32, closed: bool, points: &[Point], width: i32) {
    for pair in points.windows(2) {
        line(target, colour, pair[0], pair[1], width);
    }
    if closed && points.len() > 2 {
        line(target, colour, points[points.len() - 1], points[0], width);
    }
}

/// A filled triangle. Its sides are cut towards their upper end, unlike those of the polygons
/// with more corners.
fn triangle(target: &mut Surface, colour: u32, mut corners: [(i32, i32); 3]) {
    corners.sort_by_key(|corner| corner.1);
    let [top, middle, bottom] = corners;
    let slope = |from: (i32, i32), to: (i32, i32)| {
        (f64::from(to.0 - from.0) / f64::from((to.1 - from.1).max(1))) as f32
    };
    let along =
        |from: (i32, i32), slope: f32, y: i32| from.0 + ((y - from.1) as f32 * slope) as i32;
    let (long, upper, lower) = (
        slope(top, bottom),
        slope(top, middle),
        slope(middle, bottom),
    );
    let clip = target.clip();
    for y in top.1.max(clip.y)..=bottom.1.min(clip.bottom() - 1) {
        let one = along(top, long, y);
        let other = if y < middle.1 {
            along(top, upper, y)
        } else {
            along(middle, lower, y)
        };
        target.span(one.min(other), one.max(other), y, colour);
    }
}

/// A filled polygon (even-odd rule), its border included.
pub fn polygon(target: &mut Surface, colour: u32, points: &[Point]) {
    if let &[a, b, c] = points {
        return triangle(target, colour, [cell(a), cell(b), cell(c)]);
    }
    let corners: Vec<(i32, i32)> = points.iter().map(|&p| cell(p)).collect();
    let (Some(top), Some(bottom)) = (
        corners.iter().map(|p| p.1).min(),
        corners.iter().map(|p| p.1).max(),
    ) else {
        return;
    };
    if top == bottom {
        let left = corners.iter().map(|p| p.0).min().unwrap_or(0);
        let right = corners.iter().map(|p| p.0).max().unwrap_or(0);
        target.span(left, right, top, colour);
        return;
    }
    let edge = |i: usize| {
        (
            corners[if i == 0 { corners.len() - 1 } else { i - 1 }],
            corners[i],
        )
    };
    let clip = target.clip();
    let mut crossings: Vec<i32> = Vec::with_capacity(corners.len());
    for y in top.max(clip.y)..=bottom.min(clip.bottom() - 1) {
        crossings.clear();
        for i in 0..corners.len() {
            let (a, b) = edge(i);
            let (upper, lower) = if a.1 < b.1 { (a, b) } else { (b, a) };
            // The lower end belongs to the next edge, except on the last row.
            let crossed = upper.1 != lower.1
                && ((y >= upper.1 && y < lower.1) || (y == bottom && lower.1 == bottom));
            if crossed {
                // Something right beside the camera has corners very far off the screen.
                let wide = |from: i32, to: i32| i64::from(to) - i64::from(from);
                let along = wide(upper.1, y).saturating_mul(wide(upper.0, lower.0)) as f32
                    / wide(upper.1, lower.1) as f32;
                let along = if crossings.len().is_multiple_of(2) {
                    along.floor()
                } else {
                    along.ceil()
                };
                crossings.push((along as i32).saturating_add(upper.0));
            }
        }
        crossings.sort_unstable();
        for pair in crossings.as_chunks::<2>().0 {
            target.span(pair[0], pair[1], y, colour);
        }
    }
    // A flat edge with the inside above it is not crossed by any row.
    for i in 0..corners.len() {
        let (a, b) = edge(i);
        if a.1 == b.1 && a.1 > top && a.1 < bottom {
            target.span(a.0.min(b.0), a.0.max(b.0), a.1, colour);
        }
    }
}

/// The border of a polygon, one pixel wide.
pub fn outline(target: &mut Surface, colour: u32, points: &[Point]) {
    lines(target, colour, true, points, 1);
}

/// A filled circle. It is an even number of pixels wide: the centre is the corner between four.
pub fn circle(target: &mut Surface, colour: u32, center: Point, radius: i32) {
    let (cx, cy) = cell(center);
    if radius < 1 {
        return;
    }
    if radius == 1 {
        target.fill_rect(Rect::new(cx - 1, cy - 1, 2, 2), colour);
        return;
    }
    let (mut x, mut y) = (0, radius);
    let mut error = 1 - radius;
    while x < y {
        if error >= 0 {
            y -= 1;
            error -= 2 * y;
        }
        x += 1;
        error += 2 * x + 1;
        for (reach, away) in [(x, y), (y, x)] {
            target.span(cx - reach, cx + reach - 1, cy + away - 1, colour);
            target.span(cx - reach, cx + reach - 1, cy - away, colour);
        }
    }
}

/// The half widths of the rows of an ellipse, from the middle row out (midpoint algorithm).
fn ellipse_rows(half_w: i32, half_h: i32) -> Vec<i32> {
    let (a2, b2) = (f64::from(half_w * half_w), f64::from(half_h * half_h));
    let mut reach = vec![0; half_h as usize + 1];
    let (mut x, mut y) = (0, half_h);
    let mut decision = b2 - a2 * f64::from(half_h) + 0.25 * a2;
    while b2 * f64::from(x) < a2 * f64::from(y) {
        reach[y as usize] = reach[y as usize].max(x);
        x += 1;
        if decision >= 0.0 {
            y -= 1;
            decision -= 2.0 * a2 * f64::from(y);
        }
        decision += 2.0 * b2 * f64::from(x) + b2;
    }
    let (px, py) = (f64::from(x) + 0.5, f64::from(y) - 1.0);
    let mut decision = b2 * px * px + a2 * py * py - a2 * b2;
    while y >= 0 {
        reach[y as usize] = reach[y as usize].max(x);
        y -= 1;
        if decision <= 0.0 {
            x += 1;
            decision += 2.0 * b2 * f64::from(x);
        }
        decision += a2 - 2.0 * a2 * f64::from(y);
    }
    reach
}

/// A filled ellipse inside `rect`.
pub fn ellipse(target: &mut Surface, colour: u32, rect: Rect) {
    ring(target, colour, rect, 0);
}

/// An ellipse inside `rect`: filled if `width` is 0, else only a border that thick.
pub fn ring(target: &mut Surface, colour: u32, rect: Rect, width: i32) {
    if rect.is_empty() {
        return;
    }
    let mut picture = Surface::clear(rect.w, rect.h);
    paint_ellipse(&mut picture, colour, rect.w, rect.h, 0);
    if width > 0 && rect.w > 2 * width && rect.h > 2 * width {
        paint_ellipse(
            &mut picture,
            crate::surface::CLEAR,
            rect.w - 2 * width,
            rect.h - 2 * width,
            width,
        );
    }
    target.blit(&picture, rect.x, rect.y);
}

fn paint_ellipse(picture: &mut Surface, colour: u32, w: i32, h: i32, inset: i32) {
    let (cx, cy) = (inset + w / 2, inset + h / 2);
    // An even side has no middle pixel: both halves meet at the centre line.
    let (even_x, even_y) = (1 - w % 2, 1 - h % 2);
    for (away, &reach) in ellipse_rows(w / 2, h / 2).iter().enumerate() {
        for y in [cy - away as i32, cy + away as i32 - even_y] {
            picture.span(cx - reach, cx + reach - even_x, y, colour);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_digits_do_not_move_what_falls_between_two_pixels() {
        for middle in [-3.5, -0.5, 0.5, 123.5, 124.5] {
            let there = nearest(middle);
            for noise in [-1e-9, -1e-12, 1e-12, 1e-9] {
                assert_eq!(nearest(middle + noise), there, "{middle} {noise}");
            }
        }
    }

    #[test]
    fn whole_pixels_and_clear_fractions_stay_where_they_were() {
        for whole in [-4.0, 0.0, 160.0] {
            assert_eq!(steady(whole).to_bits(), f64::to_bits(whole));
        }
        assert_eq!([nearest(-4.4), nearest(7.49), nearest(7.51)], [-4, 7, 8]);
    }
}
