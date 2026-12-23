//! A one-line text field over the editor (rename, save as).

/// What the accepted text is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    Rename,
    SaveAs,
}

#[derive(Clone, Debug)]
pub struct TextPrompt {
    pub purpose: Purpose,
    pub text: String,
    /// The prefilled text is selected: typing replaces it.
    pub selected: bool,
    max_chars: usize,
}

impl TextPrompt {
    pub fn new(purpose: Purpose, text: String, max_chars: usize) -> Self {
        Self {
            purpose,
            selected: !text.is_empty(),
            text,
            max_chars,
        }
    }

    pub fn label(&self) -> &'static str {
        match self.purpose {
            Purpose::Rename => "Nombre del circuito",
            Purpose::SaveAs => "Guardar como",
        }
    }

    pub fn max_chars(&self) -> usize {
        self.max_chars
    }

    pub fn is_full(&self) -> bool {
        self.text.chars().count() >= self.max_chars
    }

    pub fn insert(&mut self, typed: &str) {
        let typed: String = typed.chars().filter(|&c| is_printable(c)).collect();
        if typed.is_empty() {
            return;
        }
        if self.selected {
            self.text.clear();
            self.selected = false;
        }
        self.text.push_str(&typed);
        if let Some((end, _)) = self.text.char_indices().nth(self.max_chars) {
            self.text.truncate(end);
        }
    }

    /// Delete the last character; a selected text is edited as it is.
    pub fn backspace(&mut self) {
        self.selected = false;
        self.text.pop();
    }
}

pub fn is_printable(c: char) -> bool {
    c == ' ' || !(c.is_control() || c.is_whitespace())
}
