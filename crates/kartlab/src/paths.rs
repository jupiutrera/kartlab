//! Where the program reads and writes: one folder with everything in it.

use std::path::{Path, PathBuf};

/// The folder of the AI that comes with the game, which is its name too.
pub const BUILT_IN: &str = "de-serie";

/// The folders of the program. Tests point them to a temporary one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    pub root: PathBuf,
}

impl Paths {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The folder the player works in: the current one if it is a KART LAB folder, else the
    /// nearest one above the program (which lives in `target/release/` or next to the data), else
    /// the current one, where everything is created as it is needed.
    pub fn discover() -> Self {
        let here = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let program = std::env::current_exe().unwrap_or_default();
        let above = here.ancestors().chain(program.ancestors());
        let found = above
            .into_iter()
            .find(|folder| is_home(folder))
            .map(Path::to_owned);
        Self::new(found.unwrap_or(here))
    }

    pub fn configs(&self) -> PathBuf {
        self.root.join("configs")
    }

    pub fn tracks(&self) -> PathBuf {
        self.root.join("tracks")
    }

    pub fn runs(&self) -> PathBuf {
        self.root.join("runs")
    }

    pub fn records(&self) -> PathBuf {
        self.root.join("records")
    }

    pub fn logs(&self) -> PathBuf {
        self.root.join("logs")
    }

    pub fn videos(&self) -> PathBuf {
        self.root.join("videos")
    }

    pub fn captures(&self) -> PathBuf {
        self.root.join("capturas")
    }

    pub fn pilots(&self) -> PathBuf {
        self.root.join("pilots")
    }

    /// The AI that comes with the game: a run like those of [`Self::runs`].
    pub fn built_in_ai(&self) -> PathBuf {
        self.root.join("assets").join("ia").join(BUILT_IN)
    }

    pub fn settings(&self) -> PathBuf {
        self.root.join("settings.json")
    }

    /// A path as the player should read it: inside the folder, without the folder.
    pub fn shown(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .display()
            .to_string()
            .replace('\\', "/")
    }
}

fn is_home(folder: &Path) -> bool {
    folder.join("configs").is_dir() && folder.join("tracks").is_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_repository_is_found_from_the_program_and_paths_are_shown_short() {
        let paths = Paths::discover();
        assert!(paths.configs().join("random_tracks.yaml").is_file());
        assert_eq!(
            paths.shown(&paths.tracks().join("ocho.json")),
            "tracks/ocho.json"
        );
    }
}
