//! The `kartlab` program. Each subcommand lives in its own module.

mod bench;
mod track;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "kartlab", about = "KART LAB: un kart que aprende a conducir")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Circuitos en fichero JSON: validar y exportar
    #[command(subcommand)]
    Track(track::Command),
    /// Mide los pasos por segundo de la simulación
    Bench(bench::Options),
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Track(command) => track::run(command),
        Command::Bench(options) => bench::run(&options),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("ERROR {message}");
            ExitCode::FAILURE
        }
    }
}
