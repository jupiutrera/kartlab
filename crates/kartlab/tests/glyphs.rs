//! The pixel font has a glyph for every character the code may put on screen: a missing one
//! would show as a question mark.

use std::path::{Path, PathBuf};

use kart_render::font::has_glyph;

/// The folder whose text only reaches the terminal.
const TERMINAL: &str = "commands";
/// Turns accents into plain letters: nothing in it is shown.
const NOT_SHOWN: &str = "slug.rs";

/// The characters of every string and character literal, with their line.
fn literals(source: &str) -> Vec<(usize, char)> {
    let mut found = Vec::new();
    let mut chars = source.chars().peekable();
    let mut line = 1;
    let mut previous = ' ';
    while let Some(c) = chars.next() {
        match c {
            '\n' => line += 1,
            '/' if chars.peek() == Some(&'/') => while chars.next_if(|&c| c != '\n').is_some() {},
            '/' if chars.peek() == Some(&'*') => {
                let mut last = ' ';
                for c in chars.by_ref() {
                    line += usize::from(c == '\n');
                    if last == '*' && c == '/' {
                        break;
                    }
                    last = c;
                }
            }
            '"' => {
                let raw = previous == 'r' || previous == '#';
                while let Some(c) = chars.next() {
                    line += usize::from(c == '\n');
                    match c {
                        '"' => break,
                        '\\' if !raw => match chars.next() {
                            Some('u') => found.extend(escaped(&mut chars).map(|c| (line, c))),
                            Some('\n') => line += 1,
                            _ => {}
                        },
                        c => found.push((line, c)),
                    }
                }
            }
            '\'' => {
                // A character literal closes right after one character; a lifetime does not.
                let mut ahead = chars.clone();
                match (ahead.next(), ahead.next()) {
                    (Some('\\'), Some(kind)) => {
                        chars.next();
                        chars.next();
                        if kind == 'u' {
                            found.extend(escaped(&mut chars).map(|c| (line, c)));
                        }
                        chars.next();
                    }
                    (Some(c), Some('\'')) => {
                        found.push((line, c));
                        chars.next();
                        chars.next();
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        previous = c;
    }
    found
}

/// The character of a `{2212}` after `\u`.
fn escaped(chars: &mut impl Iterator<Item = char>) -> Option<char> {
    let code: String = chars.skip(1).take_while(|&c| c != '}').collect();
    u32::from_str_radix(&code, 16).ok().and_then(char::from_u32)
}

fn sources(folder: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(folder).expect("a source folder") {
        let path = entry.expect("a readable entry").path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|end| end == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn every_character_in_the_text_of_the_code_has_a_glyph() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    sources(&here.join("src"), &mut files);
    sources(&here.join("../kart-render/src"), &mut files);
    let mut missing = Vec::new();
    let mut seen = 0;
    for path in files {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let terminal = path.starts_with(here.join("src").join(TERMINAL));
        if terminal || name == NOT_SHOWN {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("a readable source file");
        for (line, c) in literals(&source) {
            seen += 1;
            // The mark some editors put at the start of a file is read, never drawn.
            if c > '~' && c != '\u{feff}' && !has_glyph(c) {
                missing.push(format!("{c:?} in {}:{line}", path.display()));
            }
        }
    }
    assert!(seen > 1000, "the scan found almost nothing: {seen}");
    assert!(
        missing.is_empty(),
        "characters without a glyph: {missing:#?}"
    );
}

#[test]
fn the_scan_reads_literals_and_skips_comments() {
    let source =
        "// \"no\"\nfn f<'a>(x: &'a str) { g(\"ñ\\u{2212}\", '←', '\\'', r#\"é\"#) } /* 'z' */";
    let text: String = literals(source).into_iter().map(|(_, c)| c).collect();
    assert_eq!(text, "ñ−←é");
}
