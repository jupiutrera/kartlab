//! `kartlab video`: 1080p videos at 60 fps.

use clap::Args;

#[derive(Args)]
pub struct Options {}

pub fn run(_options: &Options) -> Result<(), String> {
    Err("todavía no está".to_owned())
}
