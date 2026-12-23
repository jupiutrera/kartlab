//! The interface font: a 5x7 bitmap, upper case, with two extra rows above for accents.
//!
//! Text is measured and wrapped here, so the layout of a screen is exact: the same string always
//! takes the same number of logical pixels, at any scale.
//!
//! - A glyph is 7 rows tall plus 2 rows above for the accents of Á É Í Ó Ú Ñ Ü ([`GLYPH_H`]).
//!   [`CAP_TOP`] is where the capital starts, and text is placed by the top of its capitals.
//! - One empty column separates two glyphs (multiplied by the scale, like everything else).
//! - Lower case is drawn as upper case: the font has one case, as the 16-bit consoles had.
//! - `tabular` gives every digit the same width, so a ticking clock does not jitter.

use std::collections::HashMap;
use std::sync::LazyLock;

/// Rows of a capital letter.
pub const CAP_H: i32 = 7;
/// Rows above the capital, for the accents.
pub const CAP_TOP: i32 = 2;
pub const GLYPH_H: i32 = CAP_H + CAP_TOP;
/// Cell of a tabular digit.
pub const DIGIT_W: i32 = 5;
/// Line pitch of wrapped text: capital, then room for the next line's accents.
pub const LINE: i32 = GLYPH_H;

/// Glyph grids, 7 rows each (the accent rows are added in [`build`]).
#[rustfmt::skip]
const GRIDS: &[(char, [&str; 7])] = &[
    ('A', [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"]),
    ('B', ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."]),
    ('C', [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."]),
    ('D', ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."]),
    ('Ç', [".###.", "#...#", "#....", "#....", "#...#", ".###.", "..#.."]),
    ('E', ["#####", "#....", "#....", "####.", "#....", "#....", "#####"]),
    ('F', ["#####", "#....", "#....", "####.", "#....", "#....", "#...."]),
    ('G', [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"]),
    ('H', ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"]),
    ('I', ["###", ".#.", ".#.", ".#.", ".#.", ".#.", "###"]),
    ('J', ["..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."]),
    ('K', ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"]),
    ('L', ["#....", "#....", "#....", "#....", "#....", "#....", "#####"]),
    ('M', ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"]),
    ('N', ["#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"]),
    ('O', [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."]),
    ('P', ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."]),
    ('Q', [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"]),
    ('R', ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"]),
    ('S', [".####", "#....", "#....", ".###.", "....#", "....#", "####."]),
    ('T', ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."]),
    ('U', ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."]),
    ('V', ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."]),
    ('W', ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#.#.#", ".#.#."]),
    ('X', ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"]),
    ('Y', ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."]),
    ('Z', ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"]),
    ('0', [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."]),
    ('1', [".#.", "##.", ".#.", ".#.", ".#.", ".#.", "###"]),
    ('2', [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"]),
    ('3', ["####.", "....#", "....#", ".###.", "....#", "....#", "####."]),
    ('4', ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."]),
    ('5', ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."]),
    ('6', [".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."]),
    ('7', ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."]),
    ('8', [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."]),
    ('9', [".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."]),
    (' ', ["...", "...", "...", "...", "...", "...", "..."]),
    ('.', [".", ".", ".", ".", ".", ".", "#"]),
    (',', ["..", "..", "..", "..", ".#", ".#", "#."]),
    (':', [".", "#", ".", ".", ".", "#", "."]),
    (';', ["..", ".#", "..", "..", ".#", ".#", "#."]),
    ('!', ["#", "#", "#", "#", "#", ".", "#"]),
    ('¡', ["#", ".", "#", "#", "#", "#", "#"]),
    ('?', [".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."]),
    ('¿', ["..#..", ".....", "..#..", ".#...", "#....", "#...#", ".###."]),
    ('%', ["##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"]),
    ('+', [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."]),
    ('-', ["...", "...", "...", "###", "...", "...", "..."]),
    ('±', ["..#..", "..#..", "#####", "..#..", "..#..", ".....", "#####"]),
    ('/', ["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."]),
    ('\\', ["#....", ".#...", ".#...", "..#..", "...#.", "...#.", "....#"]),
    ('(', [".#", "#.", "#.", "#.", "#.", "#.", ".#"]),
    (')', ["#.", ".#", ".#", ".#", ".#", ".#", "#."]),
    ('[', ["##", "#.", "#.", "#.", "#.", "#.", "##"]),
    (']', ["##", ".#", ".#", ".#", ".#", ".#", "##"]),
    ('{', [".##", ".#.", ".#.", "#..", ".#.", ".#.", ".##"]),
    ('}', ["##.", ".#.", ".#.", "..#", ".#.", ".#.", "##."]),
    ('<', ["...#", "..#.", ".#..", "#...", ".#..", "..#.", "...#"]),
    ('>', ["#...", ".#..", "..#.", "...#", "..#.", ".#..", "#..."]),
    ('=', [".....", ".....", "#####", ".....", "#####", ".....", "....."]),
    ('$', ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."]),
    ('*', [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."]),
    ('#', [".#.#.", "#####", ".#.#.", ".#.#.", ".#.#.", "#####", ".#.#."]),
    ('&', [".##..", "#..#.", "#.#..", ".#...", "#.#.#", "#..#.", ".##.#"]),
    ('@', [".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."]),
    ('|', ["#", "#", "#", "#", "#", "#", "#"]),
    ('_', [".....", ".....", ".....", ".....", ".....", ".....", "#####"]),
    ('^', ["..#..", ".#.#.", "#...#", ".....", ".....", ".....", "....."]),
    ('~', [".....", ".....", ".##.#", "#.##.", ".....", ".....", "....."]),
    ('\'', ["#", "#", ".", ".", ".", ".", "."]),
    ('"', ["#.#", "#.#", "...", "...", "...", "...", "..."]),
    ('`', ["#.", ".#", "..", "..", "..", "..", ".."]),
    ('×', [".....", ".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"]),
    ('·', [".", ".", ".", "#", ".", ".", "."]),
    ('°', [".#.", "#.#", ".#.", "...", "...", "...", "..."]),
    ('º', [".#.", "#.#", ".#.", "###", "...", "...", "..."]),
    ('ª', [".##", "#.#", ".##", "###", "...", "...", "..."]),
    ('«', [".....", "..#.#", ".#.#.", "#.#..", ".#.#.", "..#.#", "....."]),
    ('»', [".....", "#.#..", ".#.#.", "..#.#", ".#.#.", "#.#..", "....."]),
    ('…', [".....", ".....", ".....", ".....", ".....", ".....", "#.#.#"]),
    ('←', [".....", "..#..", ".#...", "#####", ".#...", "..#..", "....."]),
    ('→', [".....", "..#..", "...#.", "#####", "...#.", "..#..", "....."]),
    ('↑', ["..#..", ".###.", "#.#.#", "..#..", "..#..", "..#..", "....."]),
    ('↓', [".....", "..#..", "..#..", "..#..", "#.#.#", ".###.", "..#.."]),
    ('✓', [".....", "....#", "....#", "...#.", "#.#..", ".#...", "....."]),
    ('✗', [".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "....."]),
    ('■', [".....", ".....", ".###.", ".###.", ".###.", ".....", "....."]),
    ('▸', ["....", "#...", "##..", "###.", "##..", "#...", "...."]),
];

/// Characters drawn as another one (the proper minus sign, dashes).
const ALIASES: [(char, char); 4] = [('−', '-'), ('–', '-'), ('—', '-'), ('‑', '-')];

const ACUTE: [&str; 2] = ["...#.", "..#.."];
const TILDE: [&str; 2] = [".##.#", "#.##."];
const GRAVE: [&str; 2] = [".#...", "..#.."];
const ACCENTED: [(char, char, [&str; 2]); 13] = [
    ('À', 'A', GRAVE),
    ('È', 'E', GRAVE),
    ('Ì', 'I', ["#..", ".#."]),
    ('Ò', 'O', GRAVE),
    ('Ù', 'U', GRAVE),
    ('Ï', 'I', ["#.#", "..."]),
    ('Á', 'A', ACUTE),
    ('É', 'E', ACUTE),
    ('Í', 'I', ["..#", ".#."]),
    ('Ó', 'O', ACUTE),
    ('Ú', 'U', ACUTE),
    ('Ñ', 'N', TILDE),
    ('Ü', 'U', [".#.#.", "....."]),
];

/// A character: its width and one bit per column (bit 0 is the left one) for each row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glyph {
    pub width: i32,
    pub rows: [u8; GLYPH_H as usize],
}

fn bits(row: &str) -> u8 {
    row.bytes()
        .enumerate()
        .filter(|&(_, cell)| cell == b'#')
        .map(|(k, _)| 1 << k)
        .sum()
}

static GLYPHS: LazyLock<HashMap<char, Glyph>> = LazyLock::new(build);

fn build() -> HashMap<char, Glyph> {
    let mut glyphs = HashMap::new();
    for (letter, grid) in GRIDS {
        let mut glyph = Glyph {
            width: grid[0].len() as i32,
            ..Glyph::default()
        };
        for (row, line) in glyph.rows[CAP_TOP as usize..].iter_mut().zip(grid) {
            *row = bits(line);
        }
        glyphs.insert(*letter, glyph);
    }
    for (letter, base, marks) in ACCENTED {
        let mut glyph = glyphs[&base];
        glyph.rows[0] = bits(marks[0]);
        glyph.rows[1] = bits(marks[1]);
        glyphs.insert(letter, glyph);
    }
    for (letter, base) in ALIASES {
        glyphs.insert(letter, glyphs[&base]);
    }
    glyphs
}

/// Whether a character (in either case) has its own glyph and is not drawn as a question mark.
pub fn has_glyph(letter: char) -> bool {
    letter.to_uppercase().all(|c| GLYPHS.contains_key(&c))
}

/// The glyph of an upper case character; a tabular digit is centred in its cell.
pub fn glyph(letter: char, tabular: bool) -> Glyph {
    let mut glyph = GLYPHS.get(&letter).copied().unwrap_or_else(|| GLYPHS[&'?']);
    if tabular && letter.is_ascii_digit() && glyph.width < DIGIT_W {
        let left = (DIGIT_W - glyph.width) / 2;
        glyph.rows = glyph.rows.map(|row| row << left);
        glyph.width = DIGIT_W;
    }
    glyph
}

/// The glyphs of a text and the column each one starts at, in font pixels.
pub fn layout(text: &str, tabular: bool) -> impl Iterator<Item = (i32, Glyph)> {
    let mut column = 0;
    text.chars()
        .flat_map(char::to_uppercase)
        .map(move |letter| {
            let glyph = glyph(letter, tabular);
            let at = column;
            column += glyph.width + 1;
            (at, glyph)
        })
}

/// Width in logical pixels of `text` at an integer `scale`.
pub fn measure_at(text: &str, scale: i32, tabular: bool) -> i32 {
    layout(text, tabular)
        .last()
        .map_or(0, |(at, glyph)| (at + glyph.width) * scale)
}

/// Width in logical pixels of `text` at scale 1.
pub fn measure(text: &str) -> i32 {
    measure_at(text, 1, false)
}

/// Greedy word wrap into lines of at most `max_width` pixels. `\n` forces a break. A word wider
/// than the line (a path has no spaces) is cut.
pub fn wrap(text: &str, max_width: i32, scale: i32) -> Vec<String> {
    let fits = |text: &str| measure_at(text, scale, false) <= max_width;
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            let mut word = word;
            while !fits(word) && word.chars().count() > 1 {
                // The longest start that fits, or one letter.
                let cut = word
                    .char_indices()
                    .map(|(at, _)| at)
                    .skip(1)
                    .take_while(|&at| fits(&word[..at]))
                    .last()
                    .unwrap_or_else(|| word.chars().next().map_or(1, char::len_utf8));
                if !line.is_empty() {
                    lines.push(std::mem::take(&mut line));
                }
                lines.push(word[..cut].to_owned());
                word = &word[cut..];
            }
            let trial = if line.is_empty() {
                word.to_owned()
            } else {
                format!("{line} {word}")
            };
            if !line.is_empty() && !fits(&trial) {
                lines.push(std::mem::replace(&mut line, word.to_owned()));
            } else {
                line = trial;
            }
        }
        lines.push(line);
    }
    while lines.len() > 1 && lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// [`wrap`] into at most `max_lines` lines; what does not fit ends the last one in an ellipsis
/// (so a name is split in two or three lines before anything is cut off).
pub fn wrap_clip(text: &str, max_width: i32, max_lines: usize, scale: i32) -> Vec<String> {
    let mut lines = wrap(text, max_width, scale);
    if lines.len() > max_lines {
        lines.truncate(max_lines);
        if let Some(last) = lines.last_mut() {
            *last = ellipsize_at(&format!("{last} …"), max_width, scale);
        }
    }
    lines
}

/// `text` shortened with an ellipsis at the end to fit `max_width`.
pub fn ellipsize(text: &str, max_width: i32) -> String {
    ellipsize_at(text, max_width, 1)
}

pub fn ellipsize_at(text: &str, max_width: i32, scale: i32) -> String {
    let mut text = text.to_owned();
    if measure_at(&text, scale, false) <= max_width {
        return text;
    }
    while !text.is_empty() && measure_at(&format!("{text}…"), scale, false) > max_width {
        text.pop();
    }
    text.push('…');
    text
}

/// `text` shortened from the start, for paths: the file name matters most.
pub fn ellipsize_start(text: &str, max_width: i32) -> String {
    if measure(text) <= max_width {
        return text.to_owned();
    }
    let mut rest = text.chars();
    while !rest.as_str().is_empty() && measure(&format!("…{}", rest.as_str())) > max_width {
        rest.next();
    }
    format!("…{}", rest.as_str())
}
