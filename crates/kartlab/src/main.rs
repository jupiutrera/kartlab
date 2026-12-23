//! The `kartlab` program. Without a subcommand it opens the menu of the game.

mod commands;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

use commands::{
    bench, drive, editor, evaluate, gallery, learn, live, menu, render_bench, track, train, video,
    viewer,
};

#[derive(Parser)]
#[command(
    name = "kartlab",
    version,
    about = "KART LAB: un kart que aprende a conducir",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    menu: menu::Options,
}

#[derive(Subcommand)]
enum Command {
    /// Conducir a mano, con contrarreloj y fantasma
    Drive(drive::Options),
    /// Visor de exhibición: ver a la IA, carreras y progresión
    Viewer(viewer::Options),
    /// Un entrenamiento en directo
    Live(live::Options),
    /// La IA aprende un circuito desde cero y se ve cómo
    Learn(learn::Options),
    /// Editor de circuitos con ratón
    Editor(editor::Options),
    /// Vídeos de 1080p a 60 fps
    Video(video::Options),
    /// Entrena la IA con una configuración de configs/
    Train(train::Options),
    /// Evalúa un modelo entrenado en los circuitos reservados
    Evaluate(evaluate::Options),
    /// Circuitos en fichero JSON: validar y exportar
    #[command(subcommand)]
    Track(track::Command),
    /// Lámina PNG con circuitos aleatorios o los de exhibición
    Gallery(gallery::Options),
    /// Mide los pasos por segundo de la simulación
    Bench(bench::Options),
    /// Mide los milisegundos de cada parte de un fotograma
    RenderBench(render_bench::Options),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        None => menu::run(&cli.menu),
        Some(Command::Drive(options)) => drive::run(&options),
        Some(Command::Viewer(options)) => viewer::run(&options),
        Some(Command::Live(options)) => live::run(&options),
        Some(Command::Learn(options)) => learn::run(&options),
        Some(Command::Editor(options)) => editor::run(options),
        Some(Command::Video(options)) => video::run(&options),
        Some(Command::Train(options)) => train::run(options),
        Some(Command::Evaluate(options)) => evaluate::run(&options),
        Some(Command::Track(command)) => track::run(command),
        Some(Command::Gallery(options)) => gallery::run(&options),
        Some(Command::Bench(options)) => bench::run(&options),
        Some(Command::RenderBench(options)) => render_bench::run(&options),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("ERROR {message}");
            ExitCode::FAILURE
        }
    }
}
