//! Which file a name means, and how a path is shown.

use std::path::{Component, Path, PathBuf};

pub use super::slug::slugify;

/// The folder of the designs that are not valid yet, beside the circuits. Nothing is raced or
/// learned from there.
pub const DRAFTS: &str = "borradores";

/// The draft of the circuit in `file`.
pub fn draft_of(file: &Path) -> PathBuf {
    file.with_file_name(DRAFTS)
        .join(file.file_name().unwrap_or_default())
}

/// The circuit that `file` is a draft of; `None` if it is not a draft.
pub fn circuit_of(file: &Path) -> Option<PathBuf> {
    let folder = file.parent()?;
    let is_draft = folder.file_name()? == DRAFTS;
    is_draft.then(|| folder.with_file_name(file.file_name().unwrap_or_default()))
}

/// What already has the name of the circuit in `file`: itself or its draft.
pub fn taken(file: &Path) -> Option<PathBuf> {
    [file.to_owned(), draft_of(file)]
        .into_iter()
        .find(|taken| taken.exists())
}

/// The file a "save as" answer means: a bare name goes to `<root>/tracks/<slug>.json`;
/// anything with a folder or a `.json` ending is a path, relative to the project `root`.
///
/// A path that leaves the project is refused (with the message to show), so a typo such as
/// `../x` can never write elsewhere on the disk.
pub fn resolve_save_path(text: &str, root: &Path) -> Result<PathBuf, &'static str> {
    let text = text.trim();
    if !(text.contains(['/', '\\']) || text.to_lowercase().ends_with(".json")) {
        return Ok(root.join("tracks").join(format!("{}.json", slugify(text))));
    }
    let mut path = PathBuf::from(text);
    let bare_ending = path
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case(".json"));
    if text.ends_with(['/', '\\']) || bare_ending {
        return Err("Falta el nombre del fichero");
    }
    if path.extension().is_none() {
        path.set_extension("json");
    }
    let path = root.join(path);
    if !resolved(&path).starts_with(resolved(root)) {
        return Err("Solo se guarda dentro del proyecto");
    }
    Ok(path)
}

/// The path without `.`, `..` or links, whether or not the file exists.
fn resolved(path: &Path) -> PathBuf {
    let full = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut clean = PathBuf::new();
    for part in full.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other),
        }
    }
    // Links are followed in the part that is already on the disk.
    for existing in clean.ancestors() {
        if let Ok(real) = existing.canonicalize() {
            let rest = clean
                .strip_prefix(existing)
                .expect("an ancestor is a prefix");
            return real.components().chain(rest.components()).collect();
        }
    }
    clean
}

pub fn same_file(a: &Path, b: &Path) -> bool {
    resolved(a) == resolved(b)
}

/// The path inside the project, with `/`; `None` if it is outside.
fn inside(path: &Path, root: &Path) -> Option<String> {
    let path = resolved(path);
    let rest = path.strip_prefix(resolved(root)).ok()?;
    let parts: Vec<_> = rest
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect();
    Some(parts.join("/"))
}

/// The path as the panel shows it.
pub fn display_path(path: &Path, root: &Path) -> String {
    inside(path, root).unwrap_or_else(|| path.display().to_string())
}

/// The path as a message shows it: outside the project, just the file name.
pub fn short_path(path: &Path, root: &Path) -> String {
    inside(path, root).unwrap_or_else(|| {
        path.file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
    })
}
