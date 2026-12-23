//! Time trial: the best lap of a track, saved to disk, and the live gap to it.
//!
//! While driving, [`TimeTrial`] samples the kart pose together with the lap time and the net
//! distance along the centerline. A lap completed in less time than the stored record replaces
//! it. The record is only poses, so it does not depend on how the lap was driven (drifting
//! included) and it never records inputs.
//!
//! Storage is one small JSON file per track in `records/`, the same files the first version
//! of the program wrote. Its key:
//!
//! - the file name holds the track identity: name, seed, width, sample count, length and
//!   bounding box (to the metre), hashed;
//! - inside, the record carries [`PHYSICS_VERSION`] and a signature of the centerline (64
//!   points, compared with a tolerance), so a moved finish line is noticed.
//!
//! A record whose key does not match, or that is corrupt, is not used: the player simply
//! starts without a record.

use std::f64::consts::{PI, TAU};
use std::fmt::Write;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::Value;

use crate::io::write_atomic;
use crate::kart::DT;
use crate::math::{argmin, modulo, round_to};
use crate::race::Racer;
use crate::track::Track;

/// Version of the driving physics, part of the key of every saved record: the same poses are
/// no longer a lap that can be driven if the kart handles differently. Bump it whenever a
/// change alters how a kart moves for the same inputs (`kart`, `drift`, `DT`, lap counting);
/// `physics_fingerprint` in the tests fails when that is forgotten.
pub const PHYSICS_VERSION: u32 = 3;

/// The ghost stays on the finish line this long after its lap (s).
pub const GHOST_HOLD: f64 = 1.0;

const FORMAT: &str = "kartlab-record";
const FORMAT_VERSION: u32 = 1;
/// One sample every so many physics steps (30 Hz); the end of the lap is always sampled.
const RECORD_EVERY: u32 = 2;
const SIGNATURE_POINTS: usize = 64;
/// Between a saved centerline point and the loaded one (m).
const SIGNATURE_TOLERANCE: f64 = 0.05;
const LENGTH_TOLERANCE: f64 = 0.01;
const MAX_SAMPLES: usize = 200_000;
const MAX_FILE_BYTES: u64 = 8_000_000;
/// Smoothing of the displayed gap (1/s).
const DELTA_RATE: f64 = 6.0;
/// The columns of a record file and the decimals each is saved with.
const COLUMNS: [(&str, usize); 5] = [("t", 5), ("x", 3), ("y", 3), ("heading", 4), ("d", 2)];

/// `np.round`: scale, round half to even, scale back.
fn rounded(value: f64, decimals: usize) -> f64 {
    let scale = 10f64.powi(decimals as i32);
    (value * scale).round_ties_even() / scale
}

/// What identifies the geometry of a track: counts, size and evenly spaced points.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Signature {
    pub name: String,
    pub seed: Option<u64>,
    pub width: f64,
    pub count: usize,
    pub length: f64,
    pub points: Vec<[f64; 2]>,
}

impl Signature {
    pub fn of(track: &Track) -> Self {
        Self {
            name: track.name.clone(),
            seed: track.seed,
            width: round_to(track.width, 6),
            count: track.len(),
            length: round_to(track.length, 3),
            points: (0..SIGNATURE_POINTS)
                .map(|i| track.points[i * track.len() / SIGNATURE_POINTS].map(|v| rounded(v, 2)))
                .collect(),
        }
    }

    /// The same track within tolerance: equal by identity, not by bytes.
    pub fn matches(&self, track: &Track) -> bool {
        let mine = Self::of(track);
        let close = |a: &[f64; 2], b: &[f64; 2]| {
            (a[0] - b[0]).abs() <= SIGNATURE_TOLERANCE && (a[1] - b[1]).abs() <= SIGNATURE_TOLERANCE
        };
        self.name == mine.name
            && self.seed == mine.seed
            && self.count == mine.count
            && (self.width - mine.width).abs() < 1e-6
            && (self.length - mine.length).abs() <= LENGTH_TOLERANCE
            && self.points.len() == mine.points.len()
            && self
                .points
                .iter()
                .zip(&mine.points)
                .all(|(a, b)| close(a, b))
    }

    /// Anything malformed becomes a signature that matches no track.
    fn parse(data: &serde_json::Map<String, Value>) -> Self {
        let read = || {
            let seed = match data.get("seed")? {
                Value::Null => None,
                seed => Some(seed.as_u64()?),
            };
            Some(Self {
                name: data.get("name")?.as_str()?.to_owned(),
                seed,
                width: data.get("width")?.as_f64()?,
                count: usize::try_from(data.get("count")?.as_u64()?).ok()?,
                length: data.get("length")?.as_f64()?,
                points: serde_json::from_value(data.get("points")?.clone()).ok()?,
            })
        };
        read().unwrap_or_default()
    }

    fn to_json(&self) -> String {
        let points: Vec<String> = self
            .points
            .iter()
            .map(|[x, y]| format!("[{},{}]", repr(*x), repr(*y)))
            .collect();
        format!(
            "{{\"name\":{},\"seed\":{},\"width\":{},\"count\":{},\"length\":{},\"points\":[{}]}}",
            Value::from(self.name.as_str()),
            self.seed.map_or("null".to_owned(), |seed| seed.to_string()),
            repr(self.width),
            self.count,
            repr(self.length),
            points.join(",")
        )
    }
}

/// A float as the record files write it: the shortest digits that read back the same,
/// always with a decimal point or an exponent.
fn repr(value: f64) -> String {
    if value == 0.0 || (1e-4..1e16).contains(&value.abs()) {
        let mut text = value.to_string();
        if !text.contains('.') {
            text.push_str(".0");
        }
        return text;
    }
    let text = format!("{value:e}");
    let (digits, exponent) = text.split_once('e').expect("scientific notation");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exponent.abs())
}

/// `<name>-<hash>.json`. The hash only uses values that are stable across platforms: length
/// and bounding box to the nearest metre do not change when the generator picks another
/// start sample. Tracks that only differ in shape get their own file.
pub fn record_filename(track: &Track) -> String {
    let mut ascii = String::new();
    for c in track.name.to_lowercase().chars() {
        ascii.push_str(plain(c));
    }
    let words: Vec<&str> = ascii
        .split(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit()))
        .filter(|word| !word.is_empty())
        .collect();
    let joined = words.join("-");
    let slug = match &joined[..joined.len().min(40)] {
        "" => "circuito",
        slug => slug,
    };

    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for point in &track.points {
        for k in 0..2 {
            low[k] = low[k].min(point[k]);
            high[k] = high[k].max(point[k]);
        }
    }
    let [low, high] = [low, high].map(|corner| corner.map(f64::round_ties_even));
    let seed = track
        .seed
        .map_or("None".to_owned(), |seed| seed.to_string());
    let identity = format!(
        "{}|{seed}|{:.3}|{}|{}|{:.0},{:.0}|{:.0},{:.0}",
        track.name,
        track.width,
        track.len(),
        track.length.round_ties_even() as i64,
        low[0],
        low[1],
        high[0],
        high[1],
    );
    format!("{slug}-{:08x}.json", sha1_prefix(identity.as_bytes()))
}

/// The ASCII letters behind a character (empty if it has none), so that "Cañón" is "canon".
fn plain(c: char) -> &'static str {
    const ACCENTED: [(&str, &str); 26] = [
        ("1", "¹"),
        ("12", "½"),
        ("14", "¼"),
        ("2", "²"),
        ("3", "³"),
        ("34", "¾"),
        ("a", "ªàáâãäåāăą"),
        ("c", "çćĉċč"),
        ("d", "ď"),
        ("e", "èéêëēĕėęě"),
        ("g", "ĝğġģ"),
        ("h", "ĥ"),
        ("i", "ìíîïĩīĭį"),
        ("ij", "ĳ"),
        ("j", "ĵ"),
        ("k", "ķ"),
        ("l", "ĺļľŀ"),
        ("n", "ñńņňŉ"),
        ("o", "ºòóôõöōŏő"),
        ("r", "ŕŗř"),
        ("s", "śŝşšſ"),
        ("t", "ţť"),
        ("u", "ùúûüũūŭůűų"),
        ("w", "ŵ"),
        ("y", "ýÿŷ"),
        ("z", "źżž"),
    ];
    const ASCII: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`\
                         abcdefghijklmnopqrstuvwxyz{|}~";
    if c.is_ascii() {
        return ASCII.find(c).map_or(" ", |at| &ASCII[at..=at]);
    }
    ACCENTED
        .iter()
        .find(|(_, accented)| accented.contains(c))
        .map_or("", |(plain, _)| plain)
}

/// The first 32 bits of the SHA-1 of `data`.
fn sha1_prefix(data: &[u8]) -> u32 {
    let mut state: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (i, word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..20 => ((b & c) | (!b & d), 0x5A82_7999),
                20..40 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..60 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(*word);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, next);
        }
        for (total, part) in state.iter_mut().zip([a, b, c, d, e]) {
            *total = total.wrapping_add(part);
        }
    }
    state[0]
}

/// One sample of a lap: the pose at a lap time, and the net distance along the centerline.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub t: f64,
    pub x: f64,
    pub y: f64,
    /// Unwrapped, so that it interpolates without jumps.
    pub heading: f64,
    pub d: f64,
}

impl Sample {
    fn values(&self) -> [f64; 5] {
        [self.t, self.x, self.y, self.heading, self.d]
    }
}

/// A lap: poses sampled over time.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub lap_time: f64,
    pub physics_version: i64,
    pub signature: Signature,
    samples: Vec<Sample>,
    /// `(distance, time)` at each new maximum distance: a strictly increasing curve, so the
    /// time at a distance is well defined even after standing still or reversing.
    curve: Vec<(f64, f64)>,
}

/// Linear interpolation over increasing `at(i).0`, clamped at both ends (`np.interp`).
fn interpolate(x: f64, n: usize, at: impl Fn(usize) -> (f64, f64)) -> f64 {
    // The last point not beyond x.
    let (mut low, mut high) = (0, n);
    while low < high {
        let mid = (low + high) / 2;
        if at(mid).0 <= x {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    if low == 0 {
        return at(0).1;
    }
    let (x0, y0) = at(low - 1);
    if low == n || x0 == x {
        return y0;
    }
    let (x1, y1) = at(low);
    (y1 - y0) / (x1 - x0) * (x - x0) + y0
}

impl Record {
    /// `samples` must not be empty and their times must not decrease.
    pub fn new(
        lap_time: f64,
        samples: Vec<Sample>,
        signature: Signature,
        physics_version: i64,
    ) -> Self {
        assert!(!samples.is_empty(), "a record has samples");
        let mut curve: Vec<(f64, f64)> = Vec::with_capacity(samples.len());
        for sample in &samples {
            if curve.last().is_none_or(|&(peak, _)| sample.d > peak) {
                curve.push((sample.d, sample.t));
            }
        }
        Self {
            lap_time,
            physics_version,
            signature,
            samples,
            curve,
        }
    }

    /// A record of this physics from raw samples, rounded as they are saved.
    pub fn from_samples(lap_time: f64, raw: &[Sample], signature: Signature) -> Self {
        let decimals = COLUMNS.map(|(_, decimals)| decimals);
        let mut samples: Vec<Sample> = raw
            .iter()
            .map(|s| {
                let [t, x, y, heading, d] =
                    std::array::from_fn(|k| rounded(s.values()[k], decimals[k]));
                Sample {
                    t,
                    x,
                    y,
                    heading,
                    d,
                }
            })
            .collect();
        // Unwrap the rounded headings, then round again.
        let mut correction = 0.0;
        let mut previous = samples.first().map_or(0.0, |s| s.heading);
        for sample in &mut samples {
            let step = sample.heading - previous;
            previous = sample.heading;
            if step.abs() >= PI {
                let mut wrapped = modulo(step + PI, TAU) - PI;
                if wrapped == -PI && step > 0.0 {
                    wrapped = PI;
                }
                correction += wrapped - step;
            }
            sample.heading = rounded(sample.heading + correction, decimals[3]);
        }
        Self::new(
            round_to(lap_time, 6),
            samples,
            signature,
            i64::from(PHYSICS_VERSION),
        )
    }

    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }

    /// Interpolated `(x, y, heading)` at a lap time (clamped to the lap).
    pub fn pose_at(&self, lap_time: f64) -> (f64, f64, f64) {
        let column = |value: fn(&Sample) -> f64| {
            interpolate(lap_time, self.samples.len(), |i| {
                (self.samples[i].t, value(&self.samples[i]))
            })
        };
        (column(|s| s.x), column(|s| s.y), column(|s| s.heading))
    }

    /// Lap time at which the record had driven `distance` metres (clamped).
    pub fn time_at(&self, distance: f64) -> f64 {
        interpolate(distance, self.curve.len(), |i| self.curve[i])
    }

    pub fn to_json(&self) -> String {
        let mut text = format!(
            "{{\n  \"format\": \"{FORMAT}\",\n  \"version\": {FORMAT_VERSION},\n  \
             \"physics_version\": {},\n  \"lap_time\": {},\n  \"track\": {}",
            self.physics_version,
            repr(self.lap_time),
            self.signature.to_json()
        );
        for (k, (name, decimals)) in COLUMNS.into_iter().enumerate() {
            write!(text, ",\n  \"{name}\": [").expect("writing to a string");
            for (i, sample) in self.samples.iter().enumerate() {
                let value = format!("{:.decimals$}", sample.values()[k]);
                if i > 0 {
                    text.push(',');
                }
                text.push_str(value.trim_end_matches('0').trim_end_matches('.'));
            }
            text.push(']');
        }
        text.push_str("\n}\n");
        text
    }

    /// Parse and validate a record file.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let data: Value =
            serde_json::from_str(text).map_err(|error| format!("JSON no válido: {error}"))?;
        if data.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err("no es un récord de KART LAB".into());
        }
        let version = data.get("version");
        if version.and_then(Value::as_f64) != Some(f64::from(FORMAT_VERSION)) {
            let found = version.map_or("None".to_owned(), Value::to_string);
            return Err(format!("versión de formato {found} no soportada"));
        }
        let physics = data
            .get("physics_version")
            .and_then(Value::as_i64)
            .ok_or("falta 'physics_version'")?;
        let lap_time = data
            .get("lap_time")
            .and_then(Value::as_f64)
            .ok_or("'lap_time' debe ser un número")?;
        if lap_time <= 0.0 {
            return Err("'lap_time' debe ser positivo".into());
        }
        let mut columns = Vec::with_capacity(COLUMNS.len());
        for (name, _) in COLUMNS {
            let values = data
                .get(name)
                .and_then(Value::as_array)
                .filter(|values| (2..=MAX_SAMPLES).contains(&values.len()))
                .ok_or_else(|| {
                    format!("'{name}' debe ser una lista de 2 a {MAX_SAMPLES} números")
                })?;
            let numbers: Option<Vec<f64>> = values.iter().map(Value::as_f64).collect();
            columns.push(
                numbers.ok_or_else(|| format!("'{name}' contiene valores que no son números"))?,
            );
        }
        let n = columns[0].len();
        if columns.iter().any(|column| column.len() != n) {
            return Err("las columnas tienen longitudes distintas".into());
        }
        let t = &columns[0];
        if t.windows(2).any(|w| w[1] < w[0]) || t[0] != 0.0 || (t[n - 1] - lap_time).abs() > 1e-3 {
            return Err("los tiempos no son crecientes o no coinciden con 'lap_time'".into());
        }
        let signature = data
            .get("track")
            .and_then(Value::as_object)
            .ok_or("falta la firma del circuito")?;
        let samples = (0..n)
            .map(|i| Sample {
                t: columns[0][i],
                x: columns[1][i],
                y: columns[2][i],
                heading: columns[3][i],
                d: columns[4][i],
            })
            .collect();
        Ok(Self::new(
            lap_time,
            samples,
            Signature::parse(signature),
            physics,
        ))
    }
}

/// Reads and writes the record of each track in a folder.
#[derive(Clone, Debug)]
pub struct RecordStore {
    pub directory: PathBuf,
}

impl RecordStore {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
        }
    }

    pub fn path_for(&self, track: &Track) -> PathBuf {
        self.directory.join(record_filename(track))
    }

    /// `track` with the finish line where its saved record had it, when that is the only
    /// difference between the two; otherwise `track` itself.
    ///
    /// Where several stretches are equally straight, the first version of the program put
    /// the line by rounding noise. Its records stay good if the track starts where they did,
    /// so show and drive the track this returns.
    pub fn with_record_line(&self, track: Arc<Track>) -> Arc<Track> {
        if !track.crossings.is_empty() {
            return track; // their line is declared in the file
        }
        let Some(record) = self.read(&track).ok().flatten() else {
            return track;
        };
        let Some(&[x, y]) = record.signature.points.first() else {
            return track;
        };
        if record.signature.matches(&track) {
            return track;
        }
        let first = argmin(track.points.iter().map(|p| (p[0] - x).hypot(p[1] - y)));
        let mut points = track.points.clone();
        points.rotate_left(first);
        let mut moved = Track::new(points, track.width, track.name.clone(), track.clearance);
        moved.seed = track.seed;
        moved.decoration_seed = track.decoration_seed;
        if record.signature.matches(&moved) {
            Arc::new(moved)
        } else {
            track
        }
    }

    /// The saved record of `track`, or `None` if there is none. The error says, for the
    /// player, why the file there is was not used.
    pub fn load(&self, track: &Track) -> Result<Option<Record>, String> {
        match self.read(track)? {
            Some(record) if !record.signature.matches(track) => {
                Err("Récord ignorado, el circuito ya no es el mismo".into())
            }
            record => Ok(record),
        }
    }

    /// The record in the file of `track`, of this physics, wherever its finish line is.
    fn read(&self, track: &Track) -> Result<Option<Record>, String> {
        let path = self.path_for(track);
        if !path.is_file() {
            return Ok(None);
        }
        let ignored = |reason: String| format!("Récord ignorado, {reason}");
        let damaged = |error: String| ignored(format!("fichero dañado ({error})"));
        let size = fs::metadata(&path).map_err(|error| damaged(error.to_string()))?;
        if size.len() > MAX_FILE_BYTES {
            return Err(damaged("fichero demasiado grande".into()));
        }
        let record = fs::read_to_string(&path)
            .map_err(|error| error.to_string())
            .and_then(|text| Record::from_json(&text))
            .map_err(damaged)?;
        if record.physics_version != i64::from(PHYSICS_VERSION) {
            return Err(ignored(format!(
                "física {}, la actual es la {PHYSICS_VERSION}",
                record.physics_version
            )));
        }
        Ok(Some(record))
    }

    pub fn save(&self, track: &Track, record: &Record) -> io::Result<PathBuf> {
        let path = self.path_for(track);
        write_atomic(&path, record.to_json().as_bytes())?;
        Ok(path)
    }
}

/// A lap was completed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LapEvent {
    pub lap_time: f64,
    /// It is the new best.
    pub record: bool,
    /// The record it had to beat.
    pub previous: Option<f64>,
    pub saved: bool,
    /// The lap could count at all: driven by hand from the line, a full lap of progress.
    pub valid: bool,
}

/// Records the current lap, keeps the best and measures the gap to it.
///
/// Call `begin` after every `Racer::reset` and `update` after every physics step.
pub struct TimeTrial {
    pub track: Arc<Track>,
    pub store: RecordStore,
    pub record: Option<Record>,
    /// Why the saved record of this track was not used.
    pub problem: Option<String>,
    pub last_lap: Option<f64>,
    /// Lap time minus the record's time at this point (s), smoothed for the screen.
    pub delta: Option<f64>,
    pub raw_delta: Option<f64>,
    samples: Vec<Sample>,
    valid: bool,
    base: f64,
    laps: u32,
    tick: u32,
}

impl TimeTrial {
    pub fn new(track: Arc<Track>, store: RecordStore) -> Self {
        let (record, problem) = match store.load(&track) {
            Ok(record) => (record, None),
            Err(problem) => (None, Some(problem)),
        };
        Self {
            track,
            store,
            record,
            problem,
            last_lap: None,
            delta: None,
            raw_delta: None,
            samples: Vec::new(),
            valid: false,
            base: 0.0,
            laps: 0,
            tick: 0,
        }
    }

    /// Start a fresh lap (after a reset): whatever was being recorded is dropped. A lap the
    /// autopilot drives (`manual` false) sets no record.
    pub fn begin(&mut self, racer: &Racer, manual: bool) {
        self.laps = racer.laps();
        self.base = f64::from(racer.laps()) * self.track.length;
        self.samples.clear();
        self.tick = 0;
        self.valid = manual;
        self.delta = None;
        self.raw_delta = None;
        self.sample(racer);
    }

    /// Account for one physics step.
    pub fn update(&mut self, racer: &Racer, manual: bool) -> Option<LapEvent> {
        if !manual {
            self.valid = false;
        }
        if racer.laps() > self.laps {
            let event = self.finish(racer);
            self.begin(racer, manual);
            return Some(event);
        }
        self.tick += 1;
        if self.tick.is_multiple_of(RECORD_EVERY) {
            self.sample(racer);
        }
        if let Some(record) = &self.record {
            let raw = racer.lap_time() - record.time_at(self.distance(racer));
            self.raw_delta = Some(raw);
            self.delta = Some(self.delta.map_or(raw, |delta| {
                delta + (raw - delta) * (1.0 - (-DELTA_RATE * DT).exp())
            }));
        }
        None
    }

    fn distance(&self, racer: &Racer) -> f64 {
        racer.progress.distance - self.base
    }

    fn sample(&mut self, racer: &Racer) {
        let kart = &racer.kart;
        self.samples.push(Sample {
            t: racer.lap_time(),
            x: kart.x,
            y: kart.y,
            heading: kart.heading,
            d: self.distance(racer),
        });
    }

    fn finish(&mut self, racer: &Racer) -> LapEvent {
        let lap_time = *racer.lap_times.last().expect("a lap was completed");
        self.last_lap = Some(lap_time);
        let previous = self.record.as_ref().map(|record| record.lap_time);
        let mut event = LapEvent {
            lap_time,
            record: false,
            previous,
            saved: true,
            valid: true,
        };
        // Only a clean lap counts: driven by hand from the start and, in net terms, a full
        // lap along the centerline (going back and forth over the line never adds up).
        if !(self.valid && self.distance(racer) >= self.track.length - 1e-6) {
            event.valid = false;
            return event;
        }
        if previous.is_some_and(|previous| lap_time >= previous) {
            return event;
        }
        // Another window may have saved a better one since this record was read.
        if let Ok(Some(saved)) = self.store.load(&self.track)
            && saved.lap_time <= lap_time
        {
            event.previous = Some(saved.lap_time);
            self.record = Some(saved);
            return event;
        }
        self.sample(racer);
        self.samples.last_mut().expect("just sampled").t = lap_time;
        let record = Record::from_samples(lap_time, &self.samples, Signature::of(&self.track));
        event.record = true;
        event.saved = self.store.save(&self.track, &record).is_ok();
        self.record = Some(record);
        event
    }

    /// The samples taken of the lap being driven.
    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }

    /// Where the record's kart is `lap_time` seconds into its lap (`None`: not shown). The
    /// ghost follows the clock of the current lap, so it starts again from the line with each
    /// one, and waits there briefly if it finishes first.
    pub fn ghost_pose(&self, lap_time: f64) -> Option<(f64, f64, f64)> {
        let record = self.record.as_ref()?;
        (lap_time <= record.lap_time + GHOST_HOLD).then(|| record.pose_at(lap_time))
    }
}
