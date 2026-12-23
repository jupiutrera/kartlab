//! Which tracks are used for what.
//!
//! Training draws seeds from `0..TRAIN_SEED_LIMIT`. Evaluation uses a fixed list of seeds
//! outside that range, so evaluation tracks are never seen during training.

use std::path::Path;
use std::sync::Arc;

use crate::geometry::{Point, filleted_polygon, finish_centerline};
use crate::rng::Rng;
use crate::track::{Track, TrackParams, generate_track};
use crate::trackfile::load_track_file;

pub const TRAIN_SEED_LIMIT: u32 = 1_000_000;
pub const EVAL_TRACKS: usize = 20;

pub fn is_eval_seed(seed: u64) -> bool {
    seed >= u64::from(TRAIN_SEED_LIMIT)
}

pub fn sample_train_seed(rng: &mut Rng) -> u64 {
    u64::from(rng.integers(TRAIN_SEED_LIMIT))
}

pub fn train_track(seed: u64, params: &TrackParams) -> Result<Arc<Track>, String> {
    if is_eval_seed(seed) {
        return Err(format!("seed {seed} is reserved for evaluation"));
    }
    generate_track(seed, params, None)
}

/// Evaluation track `index` (0-based), always generated with the default params.
pub fn eval_track(index: usize) -> Result<Arc<Track>, String> {
    if index >= EVAL_TRACKS {
        return Err(format!("there are {EVAL_TRACKS} evaluation tracks"));
    }
    let seed = u64::from(TRAIN_SEED_LIMIT) + index as u64;
    generate_track(
        seed,
        &TrackParams::default(),
        Some(&format!("Evaluación {}", index + 1)),
    )
}

/// The track a person names: a showcase key (`harbor`), an evaluation track (`eval:3`, from
/// 1), a training seed (`1234`) or the path of a track file (`*.json`, validated on load).
pub fn resolve_track(choice: &str) -> Result<Arc<Track>, String> {
    if choice.to_lowercase().ends_with(".json") {
        return load_track_file(Path::new(choice))
            .map_err(|error| format!("Circuito no válido:\n{error}"));
    }
    let named = match choice.strip_prefix("eval:") {
        Some(number) => number
            .parse::<usize>()
            .ok()
            .and_then(|number| number.checked_sub(1))
            .and_then(|index| eval_track(index).ok()),
        None => showcase_track(choice).or_else(|| {
            let seed = choice.parse().ok()?;
            train_track(seed, &TrackParams::default()).ok()
        }),
    };
    named.ok_or_else(|| {
        let keys: Vec<&str> = SHOWCASE.iter().map(|design| design.key).collect();
        format!(
            "Circuito no válido: «{choice}». Usa {}, eval:1-{EVAL_TRACKS}, una semilla de \
             entrenamiento o un fichero .json.",
            keys.join(", ")
        )
    })
}

/// A hand-designed track for demos. Original layouts drawn for this project.
pub struct ShowcaseDesign {
    pub key: &'static str,
    pub name: &'static str,
    /// `(x, y, radius)` in metres, in driving order.
    pub corners: &'static [[f64; 3]],
    pub width: f64,
}

pub const SHOWCASE: [ShowcaseDesign; 3] = [
    // Long main straight into a hairpin, a back straight broken by a bay, wide final turn.
    ShowcaseDesign {
        key: "harbor",
        name: "Puerto",
        corners: &[
            [0.0, 0.0, 32.0],
            [330.0, 0.0, 26.0],
            [360.0, 150.0, 17.0],
            [225.0, 110.0, 30.0],
            [140.0, 175.0, 40.0],
            [15.0, 165.0, 34.0],
        ],
        width: 13.0,
    },
    // Technical: a pair of switchbacks up one side and a quick return down the other.
    ShowcaseDesign {
        key: "canyon",
        name: "Cañón",
        corners: &[
            [0.0, 0.0, 28.0],
            [215.0, -20.0, 18.0],
            [235.0, 65.0, 16.0],
            [150.0, 85.0, 18.0],
            [170.0, 155.0, 16.0],
            [265.0, 165.0, 22.0],
            [245.0, 250.0, 24.0],
            [20.0, 235.0, 32.0],
        ],
        width: 11.0,
    },
    // Fast and flowing: big sweepers, one tight corner and a gentle bay.
    ShowcaseDesign {
        key: "plateau",
        name: "Meseta",
        corners: &[
            [0.0, 0.0, 60.0],
            [380.0, -40.0, 45.0],
            [470.0, 120.0, 70.0],
            [330.0, 260.0, 24.0],
            [200.0, 220.0, 50.0],
            [60.0, 280.0, 55.0],
            [-60.0, 140.0, 80.0],
        ],
        width: 15.0,
    },
];

/// The showcase track called `key` (`harbor`, `canyon` or `plateau`), if there is one.
pub fn showcase_track(key: &str) -> Option<Arc<Track>> {
    let design = SHOWCASE.iter().find(|design| design.key == key)?;
    let corners: Vec<Point> = design.corners.iter().map(|c| [c[0], c[1]]).collect();
    let radii: Vec<f64> = design.corners.iter().map(|c| c[2]).collect();
    let (path, _) = filleted_polygon(&corners, &radii);
    let limits = TrackParams::default();
    let points = finish_centerline(
        &path,
        design.width,
        limits.min_radius,
        limits.clearance,
        None,
    )
    .expect("the showcase designs keep the radius and clearance limits");
    Some(Arc::new(Track::new(
        points,
        design.width,
        design.name,
        limits.clearance,
    )))
}
