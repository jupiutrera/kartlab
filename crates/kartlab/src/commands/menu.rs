//! `kartlab` alone: the menu of the game.

use std::time::{SystemTime, UNIX_EPOCH};

use clap::Args;
use clap::builder::PossibleValuesParser;
use kartlab::app::Stage;
use kartlab::paths::Paths;
use kartlab::screens::menu::{MenuOptions, MenuScreen, entry_keys};

use super::show::{WindowOptions, show};

/// Frames the menu needs at most to have the game of `--open` on screen.
const OPENING_FRAMES: usize = 3;

#[derive(Args)]
pub struct Options {
    /// Abre directamente esta entrada, con el último kart y circuito elegidos
    #[arg(long, value_name = "ENTRADA", value_parser = PossibleValuesParser::new(entry_keys()))]
    pub open: Option<String>,
    /// Con --open: harbor, canyon, plateau, eval:N o un .json
    #[arg(long)]
    pub track: Option<String>,
    #[command(flatten)]
    pub window: WindowOptions,
}

pub fn run(options: &Options) -> Result<(), String> {
    let paths = Paths::discover();
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let menu = MenuScreen::new(
        paths.clone(),
        MenuOptions {
            open: options.open.clone(),
            track: options.track.clone(),
            scale: options.window.scale,
            fullscreen: options.window.fullscreen,
            seed: now.map_or(0, |since| since.as_nanos() as u64),
            ..MenuOptions::default()
        },
    );
    let Some(frames) = options.window.frames else {
        let settings = kartlab::play::settings::Settings::load(&paths.settings());
        let window = WindowOptions {
            scale: options.window.scale.or(settings.scale),
            fullscreen: options.window.fullscreen || settings.fullscreen,
            ..options.window.clone()
        };
        return show(Box::new(menu), &window);
    };
    // Without a window, the frames asked for with --open are those of what it opens.
    let mut stage = Stage::new(Box::new(menu), false);
    if options.open.is_some() {
        for _ in 0..OPENING_FRAMES {
            if stage.depth() != 1 {
                break;
            }
            stage.frames(1);
        }
    }
    stage.frames(frames);
    match &options.window.screenshot {
        Some(path) => stage
            .canvas
            .save_png(path)
            .map_err(|error| format!("No se pudo guardar {}: {error}", path.display())),
        None => Ok(()),
    }
}
