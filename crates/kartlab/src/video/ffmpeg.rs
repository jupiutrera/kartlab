//! The external `ffmpeg` program, fed raw frames through a pipe: no frame ever touches the disk.

use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::thread::JoinHandle;

use kart_render::surface::Surface;
use kart_render::{CANVAS_H, CANVAS_W};

use super::{FPS, VIDEO_SIZE};

/// The environment variable that says which ffmpeg to use.
pub const FFMPEG_VARIABLE: &str = "KARTLAB_FFMPEG";
/// Lines of what ffmpeg said that are shown when it fails.
const LAST_WORDS: usize = 8;

/// The ffmpeg to use: `configured` (the value of [`FFMPEG_VARIABLE`]) or the one in the PATH.
/// Asked before loading anything, so that a missing program is said at once.
pub fn find_ffmpeg(configured: Option<&OsStr>) -> Result<OsString, String> {
    let configured = configured.filter(|value| !value.is_empty());
    let program = configured.unwrap_or(OsStr::new("ffmpeg")).to_owned();
    let answers = Command::new(&program)
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if answers {
        return Ok(program);
    }
    let install = if cfg!(windows) {
        "Instálalo con: winget install ffmpeg (y abre una consola nueva)"
    } else {
        "Instálalo con el gestor de paquetes de tu sistema (por ejemplo, apt install ffmpeg)"
    };
    let tried = match configured {
        Some(path) => format!(
            "{FFMPEG_VARIABLE} dice «{}», que no es un ffmpeg que funcione.",
            path.to_string_lossy()
        ),
        None => "No se encuentra ffmpeg, que hace falta para los vídeos.".to_owned(),
    };
    Err(format!(
        "{tried}\n{install}.\nSi ya lo tienes, pon su ruta en la variable {FFMPEG_VARIABLE}."
    ))
}

/// Encodes canvases into a 1080p60 H.264 video, each pixel a 6x6 block.
///
/// The file is written as `<name>.part.mp4` and renamed by [`finish`](Self::finish). Dropped
/// without it, ffmpeg is stopped and nothing is left behind.
pub struct VideoWriter {
    path: PathBuf,
    part: PathBuf,
    child: Child,
    input: Option<ChildStdin>,
    said: Option<JoinHandle<VecDeque<String>>>,
    bytes: Vec<u8>,
    frames: u64,
    /// The file has every frame: it is kept even if it cannot take its name.
    whole: bool,
}

impl VideoWriter {
    pub fn new(ffmpeg: &OsStr, path: &Path) -> Result<Self, String> {
        let cannot = |what: &dyn std::fmt::Display| {
            format!("no se puede escribir {}: {what}", path.display())
        };
        if let Some(folder) = path.parent().filter(|f| !f.as_os_str().is_empty()) {
            std::fs::create_dir_all(folder).map_err(|error| cannot(&error))?;
        }
        let part = part_of(path);
        let source = format!("{CANVAS_W}x{CANVAS_H}");
        // The magnification is ffmpeg's: piping 36 times fewer bytes is much faster and the
        // pictures are the same. The colour conversion comes after it, as a filter of its own.
        let (width, height) = VIDEO_SIZE;
        let filters = format!(
            "scale={width}:{height}:flags=neighbor,scale=out_color_matrix=bt709:out_range=tv"
        );
        let rate = FPS.to_string();
        let mut child = Command::new(ffmpeg)
            .args(["-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", &source])
            .args(["-pix_fmt", "bgr0", "-r", &rate, "-i", "-", "-an"])
            .args(["-vcodec", "libx264", "-pix_fmt", "yuv420p", "-v", "warning"])
            .args(["-crf", "18", "-preset", "medium", "-vf", &filters])
            .args(["-colorspace", "bt709", "-color_primaries", "bt709"])
            .args([
                "-color_trc",
                "bt709",
                "-r",
                &rate,
                "-movflags",
                "+faststart",
            ])
            .arg(&part)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| cannot(&format!("ffmpeg no arranca: {error}")))?;
        let input = child.stdin.take();
        let stderr = child.stderr.take().expect("stderr was piped");
        // Read as it comes: a full pipe would stop ffmpeg.
        let said = std::thread::spawn(move || last_lines(stderr));
        Ok(Self {
            path: path.to_owned(),
            part,
            child,
            input,
            said: Some(said),
            bytes: vec![0; (CANVAS_W * CANVAS_H * 4) as usize],
            frames: 0,
            whole: false,
        })
    }

    /// Frames written so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn write(&mut self, canvas: &Surface) -> Result<(), String> {
        if canvas.size() != (CANVAS_W, CANVAS_H) {
            return Err(format!(
                "el fotograma es de {:?} y el vídeo se hace con {CANVAS_W}x{CANVAS_H}",
                canvas.size()
            ));
        }
        for (bytes, pixel) in self
            .bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&canvas.pixels)
        {
            *bytes = pixel.to_le_bytes();
        }
        let Some(input) = &mut self.input else {
            return Err("el vídeo ya está cerrado".to_owned());
        };
        if input.write_all(&self.bytes).is_err() {
            return Err(self.failure());
        }
        self.frames += 1;
        Ok(())
    }

    /// Wait for ffmpeg and put the video under its name.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        self.input = None; // the end of the frames
        let done = self.child.wait().is_ok_and(|status| status.success());
        if !done {
            return Err(self.failure());
        }
        self.whole = true;
        std::fs::rename(&self.part, &self.path).map_err(|error| {
            format!(
                "no se puede guardar {}: {error}\nEl vídeo está en {}",
                self.path.display(),
                self.part.display()
            )
        })?;
        Ok(self.path.clone())
    }

    /// Why ffmpeg is not taking frames, with the last things it said.
    fn failure(&mut self) -> String {
        self.input = None;
        let status = self.child.wait().map(|status| status.to_string());
        let lines = self.said.take().and_then(|said| said.join().ok());
        let lines: Vec<String> = lines.into_iter().flatten().collect();
        format!(
            "ffmpeg ha fallado al escribir {} ({}):\n{}",
            self.path.display(),
            status.unwrap_or_else(|error| error.to_string()),
            lines.join("\n")
        )
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        self.input = None;
        // After `finish` or a failure there is no process left to stop and no part file.
        let _ = self.child.kill();
        let _ = self.child.wait();
        if !self.whole {
            let _ = std::fs::remove_file(&self.part);
        }
    }
}

/// `videos/race.mp4` is written as `videos/race.part.mp4`.
fn part_of(path: &Path) -> PathBuf {
    let mut name = path.file_stem().unwrap_or_default().to_owned();
    name.push(".part");
    if let Some(extension) = path.extension() {
        name.push(".");
        name.push(extension);
    }
    path.with_file_name(name)
}

fn last_lines(from: impl Read) -> VecDeque<String> {
    let mut lines = VecDeque::with_capacity(LAST_WORDS);
    let mut reader = BufReader::new(from);
    let mut line = Vec::new();
    while reader
        .read_until(b'\n', &mut line)
        .is_ok_and(|read| read > 0)
    {
        if lines.len() == LAST_WORDS {
            lines.pop_front();
        }
        lines.push_back(String::from_utf8_lossy(&line).trim_end().to_owned());
        line.clear();
    }
    lines
}
