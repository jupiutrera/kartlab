//! Hand-made tracks as JSON files: format, reading, writing and building.
//!
//! A file describes a closed polygon of corners with a turning radius at each one. The track
//! is built through the same path as the generator, so a valid file gives the same kind of
//! centerline the AI was trained on. Nothing is ever driven without passing the validator
//! (`trackcheck`): `load_track_file` always validates.
//!
//! Format 1:
//!
//! ```json
//! {
//!   "format": 1,
//!   "name": "Mi circuito",
//!   "width": 12.0,
//!   "decoration_seed": 0,
//!   "corners": [[x, y, radius], ...]
//! }
//! ```
//!
//! `corners` are in metres, in driving order. The start line goes on the straightest stretch.
//! `decoration_seed` only affects the scenery.
//!
//! Format 2 is for tracks that cross themselves. It adds:
//!
//! - `"crossings": [[x, y], ...]` (required): the approximate points where the centerline
//!   crosses itself. It may do so only there, and only as a clean X.
//! - `"start": [x, y]`: where the start line goes, a point of the centerline on a straight.
//! - `"bridge": {"crossing": 0, "over": "second", "deck_height": 3.5, "ramp": 25.0}`: turns one
//!   crossing into a bridge over a tunnel. `over` says which branch goes over, in the order they
//!   are driven from the start line. All but `crossing` are optional.
//!
//! Unknown fields are an error, so a file written for a newer version is never silently loaded
//! half-understood.

use std::fmt::{self, Write as _};
use std::io;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value;

use crate::geometry::{
    Point, closed_length, filleted_polygon, find_crossings, finish_centerline, rotated,
};
use crate::io::write_atomic;
use crate::levels::{
    BridgeSpec, DECK_HEIGHT_RANGE, DEFAULT_DECK_HEIGHT, DEFAULT_RAMP, Levels, Over, RAMP_RANGE,
};
use crate::rng::Rng;
use crate::track::{MAX_ATTEMPTS, Track, TrackParams, random_layout};
use crate::trackcheck::{CLEARANCE, analyze, match_declared};
use crate::tracksets::SHOWCASE;

/// Tracks without crossings are written in this format.
const PLAIN_FORMAT: i64 = 1;
const CROSSINGS_FORMAT: i64 = 2;
const KNOWN_FIELDS: [&str; 8] = [
    "format",
    "name",
    "width",
    "decoration_seed",
    "corners",
    "crossings",
    "start",
    "bridge",
];
const BRIDGE_FIELDS: [&str; 4] = ["crossing", "over", "deck_height", "ramp"];
pub const MAX_CROSSINGS: usize = 4;
pub const MAX_NAME: usize = 40;
const MAX_FILE_BYTES: u64 = 1_000_000;
pub const MAX_DECORATION_SEED: u64 = (1 << 31) - 1;

/// A track file that cannot be read or fails validation: why, one problem per line.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackFileError {
    pub problems: Vec<String>,
}

impl TrackFileError {
    fn one(problem: impl Into<String>) -> Self {
        Self {
            problems: vec![problem.into()],
        }
    }

    fn in_file(self, path: &Path) -> Self {
        let named = |problem: &String| format!("{}: {problem}", path.display());
        Self {
            problems: self.problems.iter().map(named).collect(),
        }
    }
}

impl fmt::Display for TrackFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.problems.join("\n"))
    }
}

impl std::error::Error for TrackFileError {}

/// The contents of a track file: what the author draws.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSpec {
    pub name: String,
    pub width: f64,
    /// `(x, y, radius)` in metres.
    pub corners: Vec<[f64; 3]>,
    pub decoration_seed: u64,
    /// Approximate points of the crossings.
    pub crossings: Vec<Point>,
    pub start: Option<Point>,
    pub bridge: Option<BridgeSpec>,
}

// -- reading -------------------------------------------------------------------------------

/// A figure with up to six significant digits, as `%g` writes it.
pub(crate) fn general(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return format!("{value}");
    }
    let scientific = format!("{value:.5e}");
    let (digits, exponent) = scientific.split_once('e').expect("scientific notation");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let trimmed = |text: &str| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text.to_owned()
        }
    };
    if (-4..6).contains(&exponent) {
        trimmed(&format!("{value:.*}", (5 - exponent) as usize))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trimmed(digits), exponent.abs())
    }
}

fn quoted(names: &[&String]) -> String {
    names
        .iter()
        .map(|name| format!("'{name}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The fields of `object` that are not in `known`, sorted.
fn unknown_fields<'a>(
    object: &'a serde_json::Map<String, Value>,
    known: &[&str],
) -> Vec<&'a String> {
    let mut unknown: Vec<&String> = object
        .keys()
        .filter(|key| !known.contains(&key.as_str()))
        .collect();
    unknown.sort();
    unknown
}

/// `[a, b, ...]` with exactly `N` numbers.
fn row<const N: usize>(value: &Value) -> Option<[f64; N]> {
    let numbers: Option<Vec<f64>> = value.as_array()?.iter().map(Value::as_f64).collect();
    numbers?.try_into().ok()
}

/// A message starts with a capital letter (one that starts with a quoted field name stays).
fn capital(text: &str) -> String {
    let mut letters = text.chars();
    letters
        .next()
        .map_or_else(String::new, |c| c.to_uppercase().chain(letters).collect())
}

fn printable(name: &str) -> bool {
    name.chars()
        .all(|c| c == ' ' || !(c.is_control() || c.is_whitespace()))
}

impl TrackSpec {
    /// Parse the text of a track file. This checks types and fields only; `trackcheck` checks
    /// the geometry.
    pub fn from_json(text: &str) -> Result<Self, TrackFileError> {
        let data: Value = serde_json::from_str(text).map_err(|error| {
            TrackFileError::one(format!("JSON no válido o incompleto ({error})"))
        })?;
        let Some(data) = data.as_object() else {
            return Err(TrackFileError::one(
                "el fichero debe contener un objeto JSON { ... }",
            ));
        };
        let mut problems: Vec<String> = Vec::new();
        let unknown = unknown_fields(data, &KNOWN_FIELDS);
        if !unknown.is_empty() {
            problems.push(format!("campos desconocidos: {}", quoted(&unknown)));
        }

        let format = data.get("format").and_then(Value::as_i64);
        let no_crossings = data
            .get("crossings")
            .is_none_or(|v| v.is_null() || v.as_array().is_some_and(Vec::is_empty));
        match (data.get("format"), format) {
            (None, _) => problems.push("falta el campo 'format'".into()),
            (_, None) => problems.push("'format' debe ser un número entero".into()),
            (_, Some(PLAIN_FORMAT)) => {
                if data.contains_key("crossings") {
                    problems.push(format!(
                        "El formato {PLAIN_FORMAT} no admite 'crossings' (usa 'format': \
                         {CROSSINGS_FORMAT})"
                    ));
                }
                if data.contains_key("start") {
                    problems.push(format!(
                        "el campo 'start' solo existe en el formato {CROSSINGS_FORMAT}, el de \
                         los circuitos con cruces"
                    ));
                }
            }
            (_, Some(CROSSINGS_FORMAT)) => {
                if no_crossings {
                    problems.push(format!(
                        "formato {CROSSINGS_FORMAT} no soportado sin 'crossings': es el formato \
                         de los circuitos con cruces a nivel; si no tiene cruces usa 'format': \
                         {PLAIN_FORMAT}"
                    ));
                }
            }
            (_, Some(other)) => problems.push(format!(
                "formato {other} no soportado (esta versión lee el {PLAIN_FORMAT} y el \
                 {CROSSINGS_FORMAT})"
            )),
        }

        let name = data.get("name").and_then(Value::as_str).unwrap_or_default();
        if name.trim().is_empty() {
            problems.push("'name' debe ser un texto no vacío".into());
        } else if name.chars().count() > MAX_NAME || !printable(name) {
            problems.push(format!(
                "'name' debe tener como máximo {MAX_NAME} caracteres imprimibles"
            ));
        }
        let width = data.get("width").and_then(Value::as_f64);
        if width.is_none() {
            problems.push("'width' debe ser un número (metros)".into());
        }
        let seed = data
            .get("decoration_seed")
            .map_or(Some(0), Value::as_u64)
            .filter(|&seed| seed <= MAX_DECORATION_SEED);
        if seed.is_none() {
            problems.push(format!(
                "'decoration_seed' debe ser un entero entre 0 y {MAX_DECORATION_SEED}"
            ));
        }
        let mut corners = Vec::new();
        if let Some(list) = data.get("corners").and_then(Value::as_array) {
            for (i, corner) in list.iter().enumerate() {
                match row::<3>(corner) {
                    Some(corner) => corners.push(corner),
                    None => problems.push(format!(
                        "esquina {}: debe ser [x, y, radio] con tres números",
                        i + 1
                    )),
                }
            }
        } else {
            problems.push("'corners' debe ser una lista de esquinas [x, y, radio]".into());
        }
        let crossings = parse_crossings(data.get("crossings"), &mut problems);
        let start = data.get("start").and_then(|value| {
            let start = row::<2>(value);
            if start.is_none() {
                problems.push("'start' debe ser [x, y] con dos números (metros)".into());
            }
            start
        });
        let bridge = match data.get("bridge") {
            Some(_) if format == Some(PLAIN_FORMAT) => {
                problems.push(format!(
                    "el campo 'bridge' solo existe en el formato {CROSSINGS_FORMAT}, el de los \
                     circuitos con cruces"
                ));
                None
            }
            Some(raw) => parse_bridge(raw, crossings.len(), &mut problems),
            None => None,
        };
        match (width, seed) {
            (Some(width), Some(decoration_seed)) if problems.is_empty() => Ok(Self {
                name: name.trim().to_owned(),
                width,
                corners,
                decoration_seed,
                crossings,
                start,
                bridge,
            }),
            _ => Err(TrackFileError {
                problems: problems.iter().map(|p| capital(p)).collect(),
            }),
        }
    }

    /// Read a track file, with a clear message if it is missing, too large, not UTF-8, not
    /// JSON or structurally wrong.
    pub fn load(path: &Path) -> Result<Self, TrackFileError> {
        let unreadable = |error: io::Error| {
            TrackFileError::one(if error.kind() == io::ErrorKind::NotFound {
                "no existe el fichero".to_owned()
            } else {
                format!("no se puede leer ({error})")
            })
        };
        let read = || {
            if std::fs::metadata(path).map_err(unreadable)?.len() > MAX_FILE_BYTES {
                return Err(TrackFileError::one("el fichero es demasiado grande"));
            }
            let bytes = std::fs::read(path).map_err(unreadable)?;
            let text =
                String::from_utf8(bytes).map_err(|_| TrackFileError::one("no está en UTF-8"))?;
            // Some editors write a byte order mark; files are always written without one.
            Self::from_json(text.strip_prefix('\u{feff}').unwrap_or(&text))
        };
        read().map_err(|error: TrackFileError| error.in_file(path))
    }

    /// Readable JSON text: one corner per line, ending in a newline.
    pub fn to_json(&self) -> String {
        let row = |values: &[f64]| {
            values
                .iter()
                .map(|v| format!("{}", v + 0.0)) // no negative zero
                .collect::<Vec<_>>()
                .join(", ")
        };
        let lines = |rows: Vec<String>| {
            rows.iter()
                .map(|r| format!("    [{r}]"))
                .collect::<Vec<_>>()
                .join(",\n")
        };
        let crossed = !self.crossings.is_empty();
        let name = Value::from(self.name.as_str());
        let mut text = format!(
            "{{\n  \"format\": {},\n  \"name\": {name},\n  \"width\": {},\n  \
             \"decoration_seed\": {},\n  \"corners\": [\n{}\n  ]",
            if crossed {
                CROSSINGS_FORMAT
            } else {
                PLAIN_FORMAT
            },
            self.width,
            self.decoration_seed,
            lines(self.corners.iter().map(|c| row(c)).collect()),
        );
        if crossed {
            let points = lines(self.crossings.iter().map(|c| row(c)).collect());
            let _ = write!(text, ",\n  \"crossings\": [\n{points}\n  ]");
            if let Some(start) = self.start {
                let _ = write!(text, ",\n  \"start\": [{}]", row(&start));
            }
            if let Some(b) = self.bridge {
                let _ = write!(
                    text,
                    ",\n  \"bridge\": {{\"crossing\": {}, \"over\": \"{}\", \
                     \"deck_height\": {}, \"ramp\": {}}}",
                    b.crossing,
                    b.over.key(),
                    b.deck_height,
                    b.ramp
                );
            }
        }
        text + "\n}\n"
    }

    /// Write the file (UTF-8, LF line endings). Does not validate.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        write_atomic(path, self.to_json().as_bytes())
    }

    // -- existing tracks as editable designs -----------------------------------------------

    /// The corner design behind a generated track.
    ///
    /// It replays the generator's random draws up to the accepted attempt and applies the same
    /// scaling, rotation and driving direction to the corners. The rebuilt centerline follows
    /// the generated one, but it is not identical (corners are rounded to 1 mm).
    pub fn from_seed(seed: u64) -> Result<Self, String> {
        let params = TrackParams::default();
        let mut rng = Rng::new(seed);
        for _ in 0..MAX_ATTEMPTS {
            let (vertices, radii) = random_layout(&mut rng, &params);
            let rotation = rng.uniform(0.0, std::f64::consts::TAU);
            let clockwise = rng.integers(2) == 1;
            let (path, used) = filleted_polygon(&vertices, &radii);
            let fits = used.iter().all(|&radius| radius >= params.min_radius);
            let (width, length) = (params.width, Some(params.length));
            if !fits
                || finish_centerline(&path, width, params.min_radius, params.clearance, length)
                    .is_none()
            {
                continue;
            }
            let scale = params.length / closed_length(&path);
            let millimetres = |v: f64| (v * scale * 1000.0).round_ties_even() / 1000.0;
            let mut corners: Vec<[f64; 3]> = rotated(&vertices, rotation)
                .iter()
                .zip(&radii)
                .map(|(v, &radius)| [v[0], v[1], radius].map(millimetres))
                .collect();
            if clockwise {
                corners.reverse();
            }
            return Ok(Self {
                name: format!("Semilla {seed}"),
                width,
                corners,
                decoration_seed: seed % (MAX_DECORATION_SEED + 1),
                crossings: Vec::new(),
                start: None,
                bridge: None,
            });
        }
        Err(format!(
            "de la semilla {seed} no sale ningún circuito válido"
        ))
    }

    /// The hand-made showcase design `key`, if there is one.
    pub fn from_showcase(key: &str) -> Option<Self> {
        let design = SHOWCASE.iter().find(|design| design.key == key)?;
        Some(Self {
            name: design.name.to_owned(),
            width: design.width,
            corners: design.corners.to_vec(),
            decoration_seed: 0,
            crossings: Vec::new(),
            start: None,
            bridge: None,
        })
    }
}

fn parse_crossings(raw: Option<&Value>, problems: &mut Vec<String>) -> Vec<Point> {
    let Some(raw) = raw else { return Vec::new() };
    let Some(list) = raw.as_array() else {
        problems.push("'crossings' debe ser una lista de puntos [x, y]".into());
        return Vec::new();
    };
    if list.len() > MAX_CROSSINGS {
        problems.push(format!(
            "'crossings' admite como máximo {MAX_CROSSINGS} cruces"
        ));
    }
    let mut points = Vec::new();
    for (i, value) in list.iter().take(MAX_CROSSINGS).enumerate() {
        match row::<2>(value) {
            Some(point) => points.push(point),
            None => problems.push(format!("cruce {}: debe ser [x, y] con dos números", i + 1)),
        }
    }
    points
}

/// The `bridge` object: structure, types, ranges and the crossing it refers to.
fn parse_bridge(raw: &Value, crossings: usize, problems: &mut Vec<String>) -> Option<BridgeSpec> {
    let Some(data) = raw.as_object() else {
        problems.push("'bridge' debe ser un objeto { \"crossing\": N, ... }".into());
        return None;
    };
    let unknown = unknown_fields(data, &BRIDGE_FIELDS);
    if !unknown.is_empty() {
        problems.push(format!(
            "'bridge': campos desconocidos: {}",
            quoted(&unknown)
        ));
    }
    let before = problems.len();
    let index = data.get("crossing").and_then(Value::as_u64);
    match (data.get("crossing"), index) {
        (None, _) => problems
            .push("'bridge' necesita 'crossing': el índice del cruce que es un puente".into()),
        (_, None) => problems
            .push("'bridge.crossing' debe ser un entero desde 0 (índice en 'crossings')".into()),
        (_, Some(_)) if crossings == 0 => problems
            .push("'bridge' necesita 'crossings': no hay ningún cruce que sea un puente".into()),
        (_, Some(index)) if index >= crossings as u64 => problems.push(format!(
            "'bridge.crossing' es {index} pero 'crossings' solo declara {crossings} cruce(s) \
             (índices de 0 a {})",
            crossings - 1
        )),
        _ => {}
    }
    let over = data
        .get("over")
        .map_or(Some(Over::default()), |value| match value.as_str() {
            Some("first") => Some(Over::First),
            Some("second") => Some(Over::Second),
            _ => None,
        });
    if over.is_none() {
        problems.push(
            "'bridge.over' debe ser \"first\" o \"second\" (la rama que va por encima)".into(),
        );
    }
    let mut metres = |key: &str, default: f64, (low, high): (f64, f64), what: &str| {
        let value = data.get(key).map_or(Some(default), Value::as_f64);
        match value {
            None => problems.push(format!("'bridge.{key}' debe ser un número (metros)")),
            Some(value) if !(low..=high).contains(&value) => problems.push(format!(
                "'bridge.{key}' = {} fuera de rango: {what} va de {low} a {high} m",
                general(value)
            )),
            _ => {}
        }
        value
    };
    let deck_height = metres(
        "deck_height",
        DEFAULT_DECK_HEIGHT,
        DECK_HEIGHT_RANGE,
        "la altura del tablero",
    );
    let ramp = metres(
        "ramp",
        DEFAULT_RAMP,
        RAMP_RANGE,
        "la longitud de cada rampa",
    );
    if problems.len() > before {
        return None;
    }
    Some(BridgeSpec {
        crossing: index? as usize,
        over: over?,
        deck_height: deck_height?,
        ramp: ramp?,
    })
}

// -- building ------------------------------------------------------------------------------

/// Validate `spec` and build its track.
pub fn build_track(spec: &TrackSpec) -> Result<Arc<Track>, TrackFileError> {
    let analysis = analyze(spec, true);
    let points = match analysis.points {
        Some(points) if analysis.problems.is_empty() => points,
        _ => {
            let problems = analysis.problems.into_iter().map(|p| p.message).collect();
            return Err(TrackFileError { problems });
        }
    };
    let crossings = if spec.crossings.is_empty() {
        Vec::new()
    } else {
        find_crossings(&points)
    };
    let mut track = Track::new(points, spec.width, spec.name.as_str(), CLEARANCE);
    track.decoration_seed = spec.decoration_seed;
    if let Some(bridge) = spec.bridge {
        let which = match_declared(&crossings, &spec.crossings)[bridge.crossing]
            .expect("a valid bridge names a real crossing");
        track.levels = Some(Levels::new(&track, bridge, crossings[which]));
    }
    track.crossings = crossings;
    Ok(Arc::new(track))
}

/// Read, validate and build a track file: the only way a hand-made track gets loaded.
pub fn load_track_file(path: &Path) -> Result<Arc<Track>, TrackFileError> {
    build_track(&TrackSpec::load(path)?).map_err(|error| error.in_file(path))
}
