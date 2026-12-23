//! Which file a name means, and how a path is shown.

use std::path::{Component, Path, PathBuf};

/// File name stem for a track name: `Bahía del Faro` -> `bahia-del-faro`.
pub fn slugify(name: &str) -> String {
    let stem: String = name
        .chars()
        .flat_map(char::to_lowercase)
        .filter_map(|c| {
            let c = unaccented(c);
            match c {
                _ if c.is_ascii_alphanumeric() => Some(c),
                _ if c.is_ascii() => Some('-'),
                // Signs with no plain form leave nothing behind.
                _ => None,
            }
        })
        .collect();
    let words: Vec<&str> = stem.split('-').filter(|word| !word.is_empty()).collect();
    if words.is_empty() {
        "circuito".to_owned()
    } else {
        words.join("-")
    }
}

/// The plain letter under an accent, for the letters of western European languages.
fn unaccented(letter: char) -> char {
    match letter {
        'á' | 'à' | 'ä' | 'â' | 'ã' | 'å' | 'ā' | 'ą' | 'ª' => 'a',
        'é' | 'è' | 'ë' | 'ê' | 'ē' | 'ę' | 'ě' => 'e',
        'í' | 'ì' | 'ï' | 'î' | 'ī' => 'i',
        'ó' | 'ò' | 'ö' | 'ô' | 'õ' | 'ō' | 'ő' | 'º' => 'o',
        'ú' | 'ù' | 'ü' | 'û' | 'ū' | 'ů' | 'ű' => 'u',
        'ñ' | 'ń' | 'ň' => 'n',
        'ç' | 'ć' | 'č' => 'c',
        'ý' | 'ÿ' => 'y',
        'ś' | 'š' => 's',
        'ź' | 'ż' | 'ž' => 'z',
        '\u{a0}' => ' ',
        other => other,
    }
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
