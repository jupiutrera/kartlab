//! The `kartlab` program. Each subcommand lives in its own module.

mod bench;
mod edit;
mod evaluate;
mod gallery;
mod track;
mod train;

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
    /// Editor de circuitos con ratón
    Editor(edit::Options),
    /// Entrena la IA con una configuración de configs/
    Train(train::Options),
    /// Evalúa un modelo entrenado en los circuitos reservados
    Evaluate(evaluate::Options),
    /// Mide los pasos por segundo de la simulación
    Bench(bench::Options),
    /// Dibuja una galería de circuitos en un PNG
    Gallery(gallery::Options),
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Track(command) => track::run(command),
        Command::Editor(options) => edit::run(options),
        Command::Train(options) => train::run(options),
        Command::Evaluate(options) => evaluate::run(&options),
        Command::Bench(options) => bench::run(&options),
        Command::Gallery(options) => gallery::run(&options),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("ERROR {message}");
            ExitCode::FAILURE
        }
    }
}
