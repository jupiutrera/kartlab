//! `kartlab` alone: the menu of the game.

use clap::Args;

use super::show::WindowOptions;

#[derive(Args)]
pub struct Options {
    #[command(flatten)]
    pub window: WindowOptions,
}

pub fn run(_options: &Options) -> Result<(), String> {
    Err("todavía no está".to_owned())
}
