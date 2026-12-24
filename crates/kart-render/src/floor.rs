//! Perspective floor ("Mode 7" style): one table lookup per screen pixel.
//!
//! For a fixed lens everything that does not depend on where the camera is gets computed once:
//! the distance of each screen row, the lateral offset of each pixel, the mipmap level of each
//! row (texel footprint) and a dithered fog level per pixel.

use crate::camera::{CameraPose, Projection};
use crate::palette::{COLOURS, FOG_LEVELS, FogTable, Ink};
use crate::texture::{BAYER4, FloorTexture};

/// Above 0 picks coarser mipmap levels sooner: less shimmer far away.
const MIP_BIAS: f64 = 0.35;
/// Far away a pixel covers much more ground along the view than across it. The levels are chosen
/// as if it covered this many times less along: at full length a road of 12 m melts into the grass
/// from 80 m on, and with nothing taken off it shimmers.
const ALONG_SHARE: f64 = 7.0;

/// What one computed screen row needs.
struct Row {
    /// Distance along the view, in texels.
    ahead: f32,
    level: i32,
    /// The screen row, from the centre of the picture, and the distance along the ray (texels).
    below: f64,
    along_ray: f64,
}

/// Where a row looks from a camera that sees more than its lens: distance along the view, and how
/// much farther to the sides than in the table.
struct Reach {
    ahead: f32,
    side: f32,
}

pub struct FloorRenderer {
    projection: Projection,
    /// 2 in light mode: every other row is computed and then repeated.
    row_step: usize,
    /// The first screen row that shows floor.
    first_row: usize,
    rows: Vec<Row>,
    /// Lateral offset in texels of each pixel of the computed rows.
    lateral: Vec<f32>,
    /// `fog level * 64` of each pixel of the computed rows.
    fog: Vec<u16>,
}

impl FloorRenderer {
    pub fn new(projection: Projection, texture: &FloorTexture, row_step: usize) -> Self {
        let lens = projection.lens;
        let (width, height) = (projection.width as usize, projection.height as usize);
        let focal = projection.focal;
        let (cx, cy) = projection.centre();
        let (sin_p, cos_p) = lens.pitch.sin_cos();

        // Distance along the ray (`t`) and along the ground (`ahead`) of every screen row.
        let (t, ahead): (Vec<f64>, Vec<f64>) = (0..height)
            .map(|row| {
                let b = (row as f64 + 0.5 - cy) / focal;
                let below = sin_p + b * cos_p;
                let t = if below > 1e-6 {
                    lens.height / below
                } else {
                    f64::INFINITY
                };
                (t, t * (cos_p - b * sin_p))
            })
            .unzip();
        let first_row = (0..height)
            .find(|&row| t[row].is_finite() && ahead[row] > 0.0 && ahead[row] <= lens.far)
            .unwrap_or(height);

        let tpm = texture.tpm;
        let mut rows = Vec::new();
        let mut lateral = Vec::new();
        let mut fog = Vec::new();
        for row in (first_row..height).step_by(row_step) {
            // Texel footprint: the larger of the lateral spacing and the spacing along.
            let spacing = if height - first_row > 1 {
                let (low, high) = ((row.max(first_row + 1)) - 1, (row + 1).min(height - 1));
                ((ahead[high] - ahead[low]) / (high - low) as f64).abs()
            } else {
                1.0
            };
            let along = spacing * row_step as f64 / ALONG_SHARE;
            let footprint = (t[row] / focal).max(along) * tpm;
            let level = (footprint.max(1e-9).log2() + MIP_BIAS)
                .floor()
                .clamp(0.0, (texture.levels.len() - 1) as f64);
            rows.push(Row {
                ahead: (ahead[row] * tpm) as f32,
                level: level as i32,
                below: row as f64 + 0.5 - cy,
                along_ray: t[row] * tpm,
            });
            let haze =
                ((ahead[row] - lens.fog_start) / (lens.fog_end - lens.fog_start)).clamp(0.0, 1.0);
            for column in 0..width {
                let a = (column as f64 + 0.5 - cx) / focal;
                lateral.push((t[row] * a * tpm) as f32);
                let level = (haze * (FOG_LEVELS - 1) as f64 + BAYER4[row % 4][column % 4])
                    .floor()
                    .clamp(0.0, (FOG_LEVELS - 1) as f64);
                fog.push((level as usize * COLOURS) as u16);
            }
        }
        Self {
            projection,
            row_step,
            first_row,
            rows,
            lateral,
            fog,
        }
    }

    pub fn first_row(&self) -> usize {
        self.first_row
    }

    /// Where on the ground the centre of a pixel of a computed row looks, as metres ahead of the
    /// camera and to its right (with a camera at its lens height).
    #[cfg(test)]
    fn ground(&self, row: usize, column: usize, tpm: f64) -> (f64, f64) {
        let index = (row - self.first_row) / self.row_step;
        let width = self.projection.width as usize;
        (
            f64::from(self.rows[index].ahead) / tpm,
            f64::from(self.lateral[index * width + column]) / tpm,
        )
    }

    /// Where every row looks with the view opened up `wide` more. The horizon does not move, so
    /// the rows are the same ones.
    fn reach(&self, row: &Row, wide: f64, tpm: f64) -> Reach {
        if wide == 0.0 {
            return Reach {
                ahead: row.ahead,
                side: 1.0,
            };
        }
        let (focal, pitch) = self.projection.widened(wide);
        let (sin_p, cos_p) = pitch.sin_cos();
        let b = row.below / focal;
        let along_ray = self.projection.lens.height * tpm / (sin_p + b * cos_p);
        Reach {
            ahead: (along_ray * (cos_p - b * sin_p)) as f32,
            side: (along_ray / focal / (row.along_ray / self.projection.focal)) as f32,
        }
    }

    /// Write the palette indices of the floor into `out`, a picture of the projection's size.
    /// Rows above the floor are left alone.
    pub fn render(
        &self,
        out: &mut [Ink],
        texture: &FloorTexture,
        pose: &CameraPose,
        fog_table: &FogTable,
    ) {
        let width = self.projection.width as usize;
        let lens_height = self.projection.lens.height;
        let (sin_h, cos_h) = pose.heading.sin_cos();
        let u0 = ((pose.x - texture.origin.0) * texture.tpm) as f32;
        let v0 = ((texture.origin.1 - pose.y) * texture.tpm) as f32;
        // A camera higher (lower) than the lens sees every floor point k times farther (nearer)
        // along its ray: k scales the tables, and the texels grow with it, so the mipmap level
        // moves by log2(k).
        let k = (lens_height + pose.z) / lens_height;
        let shift = if k != 1.0 {
            k.log2().round_ties_even() as i32
        } else {
            0
        };
        let last = texture.levels.len() as i32 - 1;
        // world = camera + forward * ahead + right * lateral, right = (sin h, -cos h)
        let (side_u, side_v) = ((sin_h * k) as f32, (cos_h * k) as f32);
        let (forward_u, forward_v) = ((cos_h * k) as f32, (sin_h * k) as f32);
        for (index, row) in self.rows.iter().enumerate() {
            let level = (row.level + shift).clamp(0, last);
            let mip = &texture.levels[level as usize];
            let scale = 0.5f32.powi(level);
            let reach = self.reach(row, pose.wide, texture.tpm);
            let (base_u, base_v) = (u0 + forward_u * reach.ahead, v0 - forward_v * reach.ahead);
            let (side_u, side_v) = (side_u * reach.side, side_v * reach.side);
            let (width_in, height_in) = (mip.width as u32, mip.height as u32);
            let start = (self.first_row + index * self.row_step) * width;
            let lateral = &self.lateral[index * width..][..width];
            let fog = &self.fog[index * width..][..width];
            for ((pixel, &side), &fog) in out[start..start + width].iter_mut().zip(lateral).zip(fog)
            {
                let (u, v) = (side * side_u + base_u, side * side_v + base_v);
                let (column, line) = ((u * scale) as i32, (v * scale) as i32);
                // A negative one is a huge one.
                let texel = if (column as u32) < width_in && (line as u32) < height_in {
                    mip.texels[line as usize * mip.width + column as usize]
                } else {
                    texture.beyond(u, v, level)
                };
                // The table has 8 levels of 64 colours: the mask only removes a bounds check.
                *pixel = fog_table[(usize::from(fog) + usize::from(texel)) & 511];
            }
            for copy in 1..self.row_step {
                let below = start + copy * width;
                if below < out.len() {
                    out.copy_within(start..start + width, below);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use kart_core::tracksets::showcase_track;

    use super::*;
    use crate::camera::{BROADCAST, CHASE, TOP};
    use crate::palette::{Variant, palette};
    use crate::sky::Sky;
    use crate::texture::build_floor_texture;

    fn texture() -> FloorTexture {
        build_floor_texture(&showcase_track("harbor").unwrap(), 0)
    }

    #[test]
    fn floor_pixels_show_the_ground_points_that_project_onto_them() {
        let track = showcase_track("harbor").unwrap();
        let texture = build_floor_texture(&track, 0);
        let (x, y, heading) = track.pose_at(200.0, 0.0);
        let pose = CameraPose {
            x: x - 8.0 * heading.cos(),
            y: y - 8.0 * heading.sin(),
            heading,
            ..CameraPose::default()
        };
        for lens in [CHASE, BROADCAST, TOP] {
            let projection = Projection::new(320, 180, lens);
            let floor = FloorRenderer::new(projection, &texture, 1);
            let mut checked = 0;
            for row in (floor.first_row..180).step_by(7) {
                for column in (0..320).step_by(13) {
                    let (ahead, lateral) = floor.ground(row, column, texture.tpm);
                    if ahead > 80.0 {
                        continue;
                    }
                    let wx = pose.x + heading.cos() * ahead + heading.sin() * lateral;
                    let wy = pose.y + heading.sin() * ahead - heading.cos() * lateral;
                    let seen = projection.from(&pose).project(wx, wy, 0.0);
                    assert!(seen.depth > 0.0);
                    assert!((seen.x - (column as f64 + 0.5)).abs() < 0.05);
                    assert!((seen.y - (row as f64 + 0.5)).abs() < 0.05);
                    checked += 1;
                }
            }
            assert!(checked > 50);
        }
    }

    /// Opened up by the speed, the floor still goes under what stands on it, and the horizon does
    /// not move.
    #[test]
    fn a_wider_view_sees_the_same_ground_the_scenery_stands_on() {
        let projection = Projection::new(320, 180, CHASE);
        let texture = texture();
        let floor = FloorRenderer::new(projection, &texture, 1);
        let mut pose = CameraPose {
            z: -0.7,
            ..CameraPose::default()
        };
        let horizon = |pose: &CameraPose| projection.from(pose).project(1e9, 0.0, 0.0).y;
        let narrow = horizon(&pose);
        for wide in [0.0, 0.1, 0.32, 0.64] {
            pose.wide = wide;
            assert!((horizon(&pose) - narrow).abs() < 1e-3, "{wide}");
            let eye = (CHASE.height + pose.z) / CHASE.height;
            for row in (floor.first_row + 4..180).step_by(9) {
                let reach = floor.reach(&floor.rows[row - floor.first_row], wide, texture.tpm);
                let ahead = f64::from(reach.ahead) / texture.tpm * eye;
                let table = floor.lateral[(row - floor.first_row) * 320 + 40];
                let right = f64::from(table * reach.side) / texture.tpm * eye;
                let seen = projection.from(&pose).project(ahead, -right, 0.0);
                assert!((seen.x - 40.5).abs() < 0.05, "{wide} {row}: {seen:?}");
                assert!(
                    (seen.y - row as f64 - 0.5).abs() < 0.05,
                    "{wide} {row}: {seen:?}"
                );
            }
        }
    }

    #[test]
    fn the_floor_writes_palette_inks_and_leaves_the_rows_above_alone() {
        let texture = texture();
        let floor = FloorRenderer::new(Projection::new(320, 180, CHASE), &texture, 1);
        let mut buffer = vec![200; 320 * 180];
        let pose = CameraPose {
            heading: 0.3,
            ..CameraPose::default()
        };
        floor.render(
            &mut buffer,
            &texture,
            &pose,
            palette().fog_table(Variant::Day),
        );
        let (sky, ground) = buffer.split_at(floor.first_row() * 320);
        assert!(!sky.is_empty() && sky.iter().all(|&ink| ink == 200));
        assert!(ground.iter().all(|&ink| ink < 64));
    }

    #[test]
    fn light_mode_repeats_every_computed_row() {
        let texture = texture();
        let floor = FloorRenderer::new(Projection::new(320, 180, CHASE), &texture, 2);
        let mut buffer = vec![0; 320 * 180];
        let pose = CameraPose {
            x: 10.0,
            y: 5.0,
            heading: 1.0,
            ..CameraPose::default()
        };
        floor.render(
            &mut buffer,
            &texture,
            &pose,
            palette().fog_table(Variant::Day),
        );
        let rows: Vec<&[Ink]> = buffer.chunks(320).skip(floor.first_row()).collect();
        assert!(
            rows.chunks(2)
                .all(|pair| pair.len() < 2 || pair[0] == pair[1])
        );
    }

    #[test]
    fn the_sky_meets_the_floor_without_a_gap() {
        let texture = texture();
        let projection = Projection::new(320, 180, CHASE);
        let floor = FloorRenderer::new(projection, &texture, 1);
        let sky = Sky::new(&projection, Variant::Day, floor.first_row(), 0);
        let mut buffer = vec![200; 320 * 180];
        sky.render(&mut buffer, 0.0, 0.0);
        floor.render(
            &mut buffer,
            &texture,
            &CameraPose::default(),
            palette().fog_table(Variant::Day),
        );
        assert!(buffer.iter().all(|&ink| ink < 64));
    }
}
