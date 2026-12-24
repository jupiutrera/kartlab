//! `kartlab gallery`: a grid of tracks in one PNG, for a quick look at the generator.

use std::path::PathBuf;
use std::sync::Arc;

use clap::Args;
use kart_core::track::{Track, TrackParams};
use kart_core::tracksets::{SHOWCASE, showcase_track, train_track};
use kart_render::surface::Surface;
use kart_render::topdown::{GRASS, TrackMap};
use kart_render::ui::{NIGHT, TEXT, Text};

/// Size of the picture of each track (px).
const CELL: (i32, i32) = (400, 300);

#[derive(Args)]
pub struct Options {
    /// PNG de salida
    #[arg(long)]
    out: PathBuf,
    /// Circuitos aleatorios
    #[arg(long, default_value_t = 8)]
    count: u64,
    /// Semilla del primer circuito aleatorio
    #[arg(long, default_value_t = 0)]
    start_seed: u64,
    /// De 0 (curvas suaves) a 1 (muchas curvas cerradas)
    #[arg(long, default_value_t = TrackParams::default().curviness)]
    curviness: f64,
    /// Incluye los circuitos escaparate
    #[arg(long)]
    showcase: bool,
    /// Circuitos por fila
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(i32).range(1..))]
    columns: i32,
}

pub fn run(options: &Options) -> Result<(), String> {
    let params = TrackParams {
        curviness: options.curviness,
        ..TrackParams::default()
    };
    params.validate()?;
    let mut tracks: Vec<Arc<Track>> = if options.showcase {
        SHOWCASE
            .iter()
            .filter_map(|design| showcase_track(design.key))
            .collect()
    } else {
        Vec::new()
    };
    for seed in options.start_seed..options.start_seed.saturating_add(options.count) {
        tracks.push(train_track(seed, &params)?);
    }
    if tracks.is_empty() {
        return Err("no hay ningún circuito que dibujar".into());
    }
    render(&tracks, options.columns)
        .save_png(&options.out)
        .map_err(|error| format!("no se pudo escribir {}: {error}", options.out.display()))
}

/// Every track in its own cell, with its name, length and tightest radius.
fn render(tracks: &[Arc<Track>], columns: i32) -> Surface {
    let scale = (CELL.1 / 150).max(1); // the pixel font, at a whole scale
    let rows = (tracks.len() as i32 + columns - 1) / columns;
    let mut sheet = Surface::filled(columns * CELL.0, rows * CELL.1, GRASS);
    for (number, track) in (0..).zip(tracks) {
        let (x, y) = ((number % columns) * CELL.0, (number / columns) * CELL.1);
        let map = TrackMap::fitted(track, CELL, false);
        let mut cell = Surface::filled(CELL.0, CELL.1, GRASS);
        let centred =
            |room: i32, size: i32| (f64::from(room - size) / 2.0).round_ties_even() as i32;
        cell.blit(
            &map.surface,
            centred(CELL.0, map.surface.width()),
            centred(CELL.1, map.surface.height()),
        );
        sheet.blit(&cell, x, y);
        let tightest = 1.0 / track.curvature.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
        let label = format!(
            "{}, {:.0} m, R mín {tightest:.0} m",
            track.name, track.length
        );
        Text::new(&label)
            .ink(TEXT)
            .scale(scale)
            .outline(NIGHT)
            .draw(&mut sheet, x + 8, y + 8);
    }
    sheet
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn the_showcase_gallery_is_the_picture_python_painted() {
        let out = std::env::temp_dir().join("kartlab-gallery-test.png");
        run(&Options {
            out: out.clone(),
            count: 8,
            start_seed: 0,
            curviness: TrackParams::default().curviness,
            showcase: true,
            columns: 4,
        })
        .expect("the gallery is drawn");
        let ours = Surface::load_png(&out).expect("our picture");
        let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/gallery.png");
        let theirs = Surface::load_png(&golden).expect("the recorded picture");
        assert_eq!(ours.size(), theirs.size());
        let wrong = ours
            .pixels
            .iter()
            .zip(&theirs.pixels)
            .filter(|(a, b)| a != b)
            .count();
        // A map fitted to its cell is a whole number of pixels high but for the last bit of the
        // arithmetic, which is not the same in both languages: in two of the generated tracks
        // one of the two has a row more, and with it the last line of the grass grid.
        if wrong > 65 && std::env::var_os("KARTLAB_RECORD").is_some() {
            ours.save_png(&golden).expect("the picture can be written");
        } else {
            assert!(wrong <= 65, "{wrong} pixels differ; see {}", out.display());
        }
    }
}
