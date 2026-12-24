//! A picture in memory: rows of `0x00RRGGBB` pixels with a clip rectangle.
//!
//! A pixel whose top byte is not zero ([`CLEAR`]) means "nothing here": `blit` skips it, which is
//! how sprites, letters and masks with holes are drawn.

use std::io::{self, BufReader, BufWriter};
use std::path::Path;

use crate::rect::Rect;

/// The pixel that `blit` leaves out.
pub const CLEAR: u32 = 0xFF00_0000;

#[derive(Clone, Debug)]
pub struct Surface {
    w: i32,
    h: i32,
    clip: Rect,
    pub pixels: Vec<u32>,
}

impl Surface {
    /// A black surface.
    pub fn new(w: i32, h: i32) -> Self {
        Self::filled(w, h, 0)
    }

    /// A surface with every pixel transparent.
    pub fn clear(w: i32, h: i32) -> Self {
        Self::filled(w, h, CLEAR)
    }

    pub fn filled(w: i32, h: i32, colour: u32) -> Self {
        let (w, h) = (w.max(0), h.max(0));
        Self {
            w,
            h,
            clip: Rect::new(0, 0, w, h),
            pixels: vec![colour; (w * h) as usize],
        }
    }

    pub fn width(&self) -> i32 {
        self.w
    }

    pub fn height(&self) -> i32 {
        self.h
    }

    pub fn size(&self) -> (i32, i32) {
        (self.w, self.h)
    }

    pub fn rect(&self) -> Rect {
        Rect::new(0, 0, self.w, self.h)
    }

    pub fn clip(&self) -> Rect {
        self.clip
    }

    /// Limit all drawing to `rect` (cut to the surface). Returns the clip there was, so that the
    /// caller can put it back.
    pub fn set_clip(&mut self, rect: Rect) -> Rect {
        let previous = self.clip;
        self.clip = rect.clip(&self.rect());
        previous
    }

    pub fn reset_clip(&mut self) {
        self.clip = self.rect();
    }

    /// The colour of a pixel; black outside the surface.
    pub fn get(&self, x: i32, y: i32) -> u32 {
        if self.rect().contains((x, y)) {
            self.pixels[(y * self.w + x) as usize]
        } else {
            0
        }
    }

    pub fn set(&mut self, x: i32, y: i32, colour: u32) {
        if self.clip.contains((x, y)) {
            self.pixels[(y * self.w + x) as usize] = colour;
        }
    }

    pub fn row(&self, y: i32) -> &[u32] {
        let start = (y * self.w) as usize;
        &self.pixels[start..start + self.w as usize]
    }

    pub fn fill(&mut self, colour: u32) {
        self.fill_rect(self.clip, colour);
    }

    pub fn fill_rect(&mut self, rect: Rect, colour: u32) {
        let area = rect.clip(&self.clip);
        for y in area.y..area.bottom() {
            let start = (y * self.w + area.x) as usize;
            self.pixels[start..start + area.w as usize].fill(colour);
        }
    }

    /// The pixels from `x0` to `x1`, both included, of row `y`.
    pub(crate) fn span(&mut self, x0: i32, x1: i32, y: i32, colour: u32) {
        if x1 >= x0 {
            self.fill_rect(Rect::new(x0, y, x1 - x0 + 1, 1), colour);
        }
    }

    /// Copy `source` with its top left corner at `x`, `y`, leaving out its transparent pixels.
    pub fn blit(&mut self, source: &Surface, x: i32, y: i32) {
        self.blit_part(source, source.rect(), x, y);
    }

    /// Copy the part `area` of `source`.
    pub fn blit_part(&mut self, source: &Surface, area: Rect, x: i32, y: i32) {
        self.combine(source, area, x, y, |under, over| {
            if over >> 24 == 0 { over } else { under }
        });
    }

    /// Add the colours of `source` to what is there, each channel up to 255 (a halo of light).
    pub fn blit_add(&mut self, source: &Surface, x: i32, y: i32) {
        self.combine(source, source.rect(), x, y, |under, over| {
            if over >> 24 != 0 {
                return under;
            }
            let channel =
                |shift: u32| (((under >> shift) & 255) + ((over >> shift) & 255)).min(255) << shift;
            channel(16) | channel(8) | channel(0)
        });
    }

    fn combine(
        &mut self,
        source: &Surface,
        area: Rect,
        x: i32,
        y: i32,
        mix: impl Fn(u32, u32) -> u32,
    ) {
        let area = area.clip(&source.rect());
        let seen = Rect::new(x, y, area.w, area.h).clip(&self.clip);
        for row in 0..seen.h {
            let from = ((area.y + seen.y - y + row) * source.w + area.x + seen.x - x) as usize;
            let to = ((seen.y + row) * self.w + seen.x) as usize;
            let width = seen.w as usize;
            let (over, under) = (
                &source.pixels[from..from + width],
                &mut self.pixels[to..to + width],
            );
            for (pixel, &new) in under.iter_mut().zip(over) {
                *pixel = mix(*pixel, new);
            }
        }
    }

    /// The picture `factor` times bigger, every pixel a square block.
    pub fn magnified(&self, factor: i32) -> Self {
        let mut out = Self::new(self.w * factor, self.h * factor);
        for y in 0..out.h {
            let row = self.row(y / factor);
            let start = (y * out.w) as usize;
            for (block, &colour) in out.pixels[start..]
                .chunks_exact_mut(factor as usize)
                .zip(row)
            {
                block.fill(colour);
            }
        }
        out
    }

    /// Write an 8 bit RGB PNG (transparent pixels as black).
    pub fn save_png(&self, path: &Path) -> io::Result<()> {
        if let Some(folder) = path
            .parent()
            .filter(|folder| !folder.as_os_str().is_empty())
        {
            std::fs::create_dir_all(folder)?;
        }
        let bytes: Vec<u8> = self
            .pixels
            .iter()
            .map(|&p| if p >> 24 == 0 { p } else { 0 })
            .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, p as u8])
            .collect();
        let file = BufWriter::new(std::fs::File::create(path)?);
        let mut encoder = png::Encoder::new(file, self.w as u32, self.h as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header()?.write_image_data(&bytes)?;
        Ok(())
    }

    /// Read a PNG; any transparency in it is dropped.
    pub fn load_png(path: &Path) -> io::Result<Self> {
        let mut decoder = png::Decoder::new(BufReader::new(std::fs::File::open(path)?));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        let size = reader
            .output_buffer_size()
            .ok_or_else(|| io::Error::other("the picture is too big"))?;
        let mut bytes = vec![0; size];
        let info = reader.next_frame(&mut bytes)?;
        let channels = info.color_type.samples();
        let mut out = Self::new(info.width as i32, info.height as i32);
        for (pixel, sample) in out.pixels.iter_mut().zip(bytes.chunks_exact(channels)) {
            let [r, g, b] = if channels < 3 {
                [sample[0]; 3]
            } else {
                [sample[0], sample[1], sample[2]]
            };
            *pixel = u32::from_be_bytes([0, r, g, b]);
        }
        Ok(out)
    }
}
