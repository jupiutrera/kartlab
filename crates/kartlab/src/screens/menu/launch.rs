//! Opening what an entry leads to, on top of the menu. What cannot be opened is a message,
//! never a crash.

use std::path::Path;
use std::sync::Arc;

use kart_core::track::Track;
use kart_core::trackfile::TrackSpec;
use kart_render::camera::CameraKind;
use kart_train::run::RunPaths;

use super::MenuScreen;
use super::entries::{Flow, Launch};
use super::hub::{Hub, NO_RUN_REASON, Nav};
use super::tracks::{self, NEW};
use crate::app::Context;
use crate::editor::{EditorApp, EditorOptions, TestDriver, new_track};
use crate::paths::Paths;
use crate::play::duel::{Duel, DuelOptions};
use crate::play::pilots::Circuit;
use crate::play::settings::Settings;
use crate::play::standings::{RaceOptions, difficulty_of};
use crate::screens::drive::{DriveOptions, DriveScreen};
use crate::screens::learn::{LearnOptions, LearnScreen};
use crate::screens::live::{LiveOptions, LiveScreen};
use crate::screens::viewer::{Mode, ViewerOptions, ViewerScreen};

/// The title and the text of the message about something that cannot be opened.
type Refusal = (&'static str, String);

/// What waits for the loading notice to be on screen.
pub enum Pending {
    Entry(Flow),
    Live(RunPaths),
}

pub struct Deferred {
    pub what: Pending,
    /// The frame with the notice has been painted.
    pub shown: bool,
}

pub fn start(menu: &mut MenuScreen, what: Pending, ctx: &mut Context) {
    match what {
        Pending::Entry(flow) => {
            // Esc leads from the game back to the list, and from what the AI learns to the
            // training page. The race of another screen is not opened from anywhere else.
            if flow.entry.launch == Some(Launch::Learn) {
                menu.restart_flow(ctx);
            } else if flow.against.is_none() {
                menu.go_menu(ctx);
            }
            if let Some(launch) = flow.entry.launch {
                run(menu, launch, &flow, ctx);
            }
            if menu.hub.dialog.is_none() {
                menu.hub.remember(&flow);
            }
            menu.played = Some(flow);
        }
        // The live view goes back to the training page.
        Pending::Live(run) => live(&mut menu.hub, run, ctx),
    }
}

pub fn run(menu: &mut MenuScreen, launch: Launch, flow: &Flow, ctx: &mut Context) {
    let hub = &mut menu.hub;
    match launch {
        Launch::Quit => hub.nav = Some(Nav::Leave),
        Launch::Duel => duel(hub, flow, ctx),
        Launch::TimeTrial => drive(hub, flow, true, ctx),
        Launch::FreeDrive => drive(hub, flow, false, ctx),
        Launch::Watch => view(hub, flow, Mode::Watch, ctx),
        Launch::Race => view(hub, flow, Mode::Race, ctx),
        Launch::Progression => view(hub, flow, Mode::Progression, ctx),
        Launch::Versus => view(hub, flow, Mode::Versus, ctx),
        Launch::Editor => editor(hub, flow, ctx),
        Launch::Learn => learn(hub, flow, ctx),
    }
}

/// The circuit of the flow, or the message that says why there is none.
fn track(hub: &mut Hub, choice: &str) -> Result<Arc<Track>, Refusal> {
    tracks::resolve(choice, &hub.paths, &mut hub.random)
        .map_err(|error| ("Circuito no válido", error))
}

fn drive_options(hub: &mut Hub, flow: &Flow, time_trial: bool) -> Result<DriveOptions, Refusal> {
    let track = track(hub, &flow.track)?;
    Ok(DriveOptions {
        kart_ramp: hub.settings.kart_ramp,
        time_trial,
        camera: hub.settings.camera_kind().unwrap_or(CameraKind::Chase),
        variant: hub.settings.light,
        rival: hub.opponent(),
        tempo: hub.settings.tempo.factor(),
        shakes: hub.settings.shake,
        keys: hub.settings.keys,
        tips_done: hub.settings.tips_done,
        from_menu: true,
        ..DriveOptions::new(track)
    })
}

fn drive(hub: &mut Hub, flow: &Flow, time_trial: bool, ctx: &mut Context) {
    match drive_options(hub, flow, time_trial) {
        Ok(options) => ctx.open(Box::new(DriveScreen::new(&hub.paths, options))),
        Err((title, text)) => hub.say(title, text),
    }
}

fn viewer_options(hub: &mut Hub, flow: &Flow, mode: Mode) -> Result<ViewerOptions, Refusal> {
    let versus = mode == Mode::Versus;
    let against = flow.against.is_some();
    let (run, track) = if let Some(chosen) = flow.against.clone() {
        chosen
    } else {
        let run = if versus {
            hub.opponent()
        } else {
            hub.current_run()
        };
        let run = run.ok_or_else(|| ("Sin IA", format!("{NO_RUN_REASON}.")))?;
        let track = track(hub, &flow.track)?;
        if versus && track.flat_crossings() > 0 {
            let text = "La carrera no admite circuitos con cruces a nivel.";
            return Err(("Circuito no válido", text.to_owned()));
        }
        (run, track)
    };
    let settings = &hub.settings;
    let difficulty = difficulty_of(&settings.race_difficulty)
        .expect("the settings only hold difficulties that exist");
    Ok(ViewerOptions {
        mode: Some(mode),
        embedded: true,
        camera: settings.camera_kind(),
        variant: settings.light,
        versus: RaceOptions {
            laps: settings.race_laps,
            rivals: settings.race_rivals,
            difficulty,
            collisions: settings.race_collisions,
            kart_ramp: settings.kart_ramp,
        },
        pilots: (!against).then(|| hub.paths.clone()),
        home: Some(hub.paths.clone()),
        from_menu: !against,
        tempo: settings.tempo.factor(),
        shakes: settings.shake,
        keys: settings.keys,
        tips_done: settings.tips_done,
        ..ViewerOptions::new(run, track)
    })
}

fn view(hub: &mut Hub, flow: &Flow, mode: Mode, ctx: &mut Context) {
    let screen = viewer_options(hub, flow, mode)
        .and_then(|options| ViewerScreen::new(options).map_err(|error| ("Error", error)));
    match screen {
        Ok(screen) => ctx.open(Box::new(screen)),
        Err((title, text)) => hub.say(title, text),
    }
}

fn live(hub: &mut Hub, run: RunPaths, ctx: &mut Context) {
    let options = LiveOptions {
        camera: hub.settings.camera_kind().unwrap_or(CameraKind::Broadcast),
        variant: hub.settings.light,
        ..LiveOptions::new(run)
    };
    match LiveScreen::new(options) {
        Ok(screen) => ctx.open(Box::new(screen)),
        Err(error) => hub.say("Error", error),
    }
}

/// The circuit of the flow, for the AI to learn it.
fn circuit(hub: &Hub, flow: &Flow) -> Result<Circuit, String> {
    match flow.track.strip_prefix("random:") {
        Some(seed) => seed
            .parse()
            .map_err(|_| "No existe el circuito.".to_owned())
            .and_then(Circuit::from_seed),
        None => Circuit::from_choice(&hub.paths, &flow.track),
    }
}

/// Race against an AI that learns the circuit meanwhile.
fn duel(hub: &mut Hub, flow: &Flow, ctx: &mut Context) {
    let circuit = match circuit(hub, flow) {
        Ok(circuit) => circuit,
        Err(error) => return hub.say("Circuito no válido", error),
    };
    let options = DriveOptions {
        kart_ramp: hub.settings.kart_ramp,
        camera: hub.settings.camera_kind().unwrap_or(CameraKind::Chase),
        variant: hub.settings.light,
        tempo: hub.settings.tempo.factor(),
        shakes: hub.settings.shake,
        keys: hub.settings.keys,
        tips_done: hub.settings.tips_done,
        from_menu: true,
        ..DriveOptions::new(Arc::clone(&circuit.track))
    };
    let start = DuelOptions {
        veteran: hub.opponent(),
        ..DuelOptions::new(circuit, hub.trainer.clone())
    };
    match Duel::start(&hub.paths, &start) {
        Ok(duel) => ctx.open(Box::new(DriveScreen::with_duel(&hub.paths, options, duel))),
        Err(error) => hub.say("No se puede empezar", format!("{error}.")),
    }
}

/// Watch the AI learn a circuit.
fn learn(hub: &mut Hub, flow: &Flow, ctx: &mut Context) {
    match circuit(hub, flow) {
        Ok(circuit) => {
            let options = LearnOptions {
                program: hub.trainer.clone(),
                ..LearnOptions::new(circuit)
            };
            ctx.open(Box::new(LearnScreen::open(&hub.paths, options)));
        }
        Err(error) => hub.say("Circuito no válido", error),
    }
}

fn editor(hub: &mut Hub, flow: &Flow, ctx: &mut Context) {
    let (spec, path, new) = if flow.track == NEW {
        (new_track(), None, true)
    } else {
        let file = flow.track.strip_prefix("file:").unwrap_or(&flow.track);
        let path = hub.paths.root.join(file);
        match TrackSpec::load(&path) {
            Ok(spec) => (spec, Some(path), false),
            Err(error) => return hub.say("No se pudo abrir el circuito", error.to_string()),
        }
    };
    let usual = hub.opponent();
    let options = EditorOptions {
        new,
        ..editor_options(&hub.paths, &hub.trainer, usual)
    };
    ctx.open(Box::new(EditorApp::new(spec, path, options)));
}

/// An editor that can drive a design, and have the AI learn it, on top of itself. `usual` is
/// the AI that tries every design.
pub fn editor_options(paths: &Paths, trainer: &Path, usual: Option<RunPaths>) -> EditorOptions {
    let (drive, learn, trainer) = (paths.clone(), paths.clone(), trainer.to_owned());
    EditorOptions {
        new: false,
        root: paths.root.clone(),
        driver: Some(TestDriver {
            paths: paths.clone(),
            usual,
        }),
        try_out: Some(Box::new(move |_, track| {
            let settings = Settings::load(&drive.settings());
            let options = DriveOptions {
                kart_ramp: settings.kart_ramp,
                keys: settings.keys,
                tips_done: settings.tips_done,
                ..DriveOptions::new(track)
            };
            Box::new(DriveScreen::new(&drive, options))
        })),
        learn: Some(Box::new(move |spec, track| {
            let options = LearnOptions {
                program: trainer.clone(),
                ..LearnOptions::new(Circuit::new(spec, track))
            };
            Box::new(LearnScreen::open(&learn, options))
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::super::MenuOptions;
    use super::super::entries::ENTRIES;
    use super::*;

    fn hub() -> Hub {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
        Hub::new(Paths::new(root), MenuOptions::default())
    }

    fn flow(key: &str, track: &str) -> Flow {
        let entry = ENTRIES.iter().find(|entry| entry.key == key).unwrap();
        Flow {
            track: track.to_owned(),
            ..Flow::new(entry)
        }
    }

    #[test]
    fn a_game_gets_the_kart_the_circuit_and_the_settings() {
        let mut hub = hub();
        hub.settings.camera = "auto".to_owned();
        hub.settings.shake = false;
        hub.settings.kart_ramp = 4;
        let free = drive_options(&mut hub, &flow("conduccion", "canyon"), false).unwrap();
        assert_eq!((free.kart_ramp, free.time_trial), (4, false));
        assert!(!free.shakes);
        assert_eq!(
            (free.track.name.as_str(), free.camera),
            ("Cañón", CameraKind::Chase)
        );
        hub.settings.camera = "top".to_owned();
        let trial = drive_options(&mut hub, &flow("contrarreloj", "eval:20"), true).unwrap();
        assert!(trial.time_trial && trial.camera == CameraKind::Top);
        assert_eq!(trial.track.name, "Evaluación 20");
    }

    #[test]
    fn a_circuit_is_named_by_key_file_or_number_and_the_rest_is_refused() {
        let mut hub = hub();
        for choice in ["tracks/ejemplo.json", "file:tracks/ejemplo.json"] {
            assert_eq!(track(&mut hub, choice).unwrap().name, "Bahía del Faro");
        }
        assert_eq!(track(&mut hub, "eval:1").unwrap().name, "Evaluación 1");
        let seeded = track(&mut hub, "random:5").unwrap();
        assert_eq!(track(&mut hub, "random:5").unwrap().points, seeded.points);
        assert!(track(&mut hub, "random").is_ok());
        for bad in ["eval:0", "eval:21", "eval:-3", "no-existe", "file:no.json"] {
            let (title, _) = track(&mut hub, bad).unwrap_err();
            assert_eq!(title, "Circuito no válido", "{bad}");
        }
    }

    #[test]
    fn the_next_circuit_is_of_the_same_kind() {
        let folder = std::env::temp_dir().join(format!("kartlab-next-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("tracks")).unwrap();
        for file in ["ejemplo.json", "ocho.json"] {
            let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tracks");
            std::fs::copy(shipped.join(file), folder.join("tracks").join(file)).unwrap();
        }
        let mut hub = Hub::new(Paths::new(&folder), MenuOptions::default());
        let mut next = |entry: &str, track: &str| tracks::following(&mut hub, &flow(entry, track));
        assert_eq!(next("contrarreloj", "eval:7"), "eval:8");
        assert_eq!(next("contrarreloj", "eval:20"), "eval:1");
        let random = next("conduccion", "random:5");
        assert!(random.starts_with("random:") && random != "random:5");
        assert_eq!(next("contrarreloj", "harbor"), "canyon");
        assert_eq!(next("contrarreloj", "plateau"), "file:tracks/ejemplo.json");
        // The eight crosses itself: neither the race nor the duel take it.
        let last = "file:tracks/ejemplo.json";
        assert_eq!(next("contrarreloj", last), "file:tracks/ocho.json");
        assert_eq!(next("carrera", last), "harbor");
        assert_eq!(next("duelo", last), "harbor");
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_race_against_the_ai_takes_the_saved_choices() {
        let folder = std::env::temp_dir().join(format!("kartlab-launch-{}", std::process::id()));
        let run = folder.join("runs/2026-01-01_0000_ai");
        std::fs::create_dir_all(run.join("checkpoints")).unwrap();
        std::fs::write(run.join("config.yaml"), "name: ai\n").unwrap();
        std::fs::write(run.join("checkpoints/model_000000000000.json"), "").unwrap();
        let mut hub = Hub::new(Paths::new(&folder), MenuOptions::default());
        hub.settings.race_difficulty = "dificil".to_owned();
        (hub.settings.race_rivals, hub.settings.race_laps) = (3, 5);
        hub.settings.race_collisions = false;
        hub.settings.kart_ramp = 4;
        let race = viewer_options(&mut hub, &flow("carrera", "harbor"), Mode::Versus).unwrap();
        assert!(race.embedded && race.mode == Some(Mode::Versus) && race.run.root == run);
        let versus = race.versus;
        assert_eq!(
            (
                versus.difficulty.key,
                versus.rivals,
                versus.laps,
                versus.collisions,
                versus.kart_ramp
            ),
            ("dificil", 3, 5, false, 4)
        );
        let eight = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tracks/ocho.json");
        let refused = viewer_options(&mut hub, &flow("carrera", eight), Mode::Versus);
        assert!(refused.is_err_and(|(_, text)| text.contains("cruces a nivel")));
        std::fs::remove_dir_all(folder).unwrap();
    }
}
