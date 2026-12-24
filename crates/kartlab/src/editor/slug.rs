//! File names from the names of the tracks.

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
