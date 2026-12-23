//! `kartlab live`: watch a training while it runs.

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
