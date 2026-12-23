//! The format of the time trial.

use kartlab::play::Banner;
use kartlab::play::session::{COUNTDOWN_FRAMES, Row, State, TRIAL_LAPS, TrialSession};

fn finished(laps: [f64; 3], record: Option<f64>, valid: bool) -> TrialSession {
    let mut session = TrialSession::default();
    for lap in laps {
        session.on_lap(lap, Some(lap) == record, valid);
    }
    session
}

#[test]
fn countdown_then_racing_then_finished() {
    let mut session = TrialSession::default();
    for _ in 0..COUNTDOWN_FRAMES {
        assert_eq!(session.advance(), State::Countdown);
    }
    assert_eq!(session.time(), 0.0);
    assert_eq!(session.advance(), State::Racing);
    assert!(session.time() > 0.0 && session.banner_age().is_none());
    session.on_lap(40.0, false, true);
    session.on_lap(41.0, false, true);
    assert_eq!(session.banner.unwrap().0, Banner::LastLap);
    assert_eq!(session.lap_number(), TRIAL_LAPS);
    session.on_lap(39.5, false, true);
    assert_eq!(session.banner.unwrap().0, Banner::Finish);
    assert_eq!(session.advance(), State::Finished);
    session.on_lap(30.0, true, true);
    assert_eq!(session.laps_done(), 3, "nothing counts after the finish");
    assert_eq!(session.total(), 120.5);
    assert!(session.results_age() < 0.0);
    for _ in 0..180 {
        session.advance();
    }
    assert!(session.results_age() > 0.0 && session.banner_age().unwrap() > 2.9);
}

#[test]
fn the_results_say_every_lap_the_total_and_the_record() {
    let rows = finished([40.0, 38.5, 39.0], Some(38.5), true).result_lines(Some(38.5));
    assert!(rows[0].0.starts_with("Vuelta 1"));
    assert!(rows[1].0.contains("0:38,50") && rows[1].1 == Row::Best);
    assert_eq!(rows[3], ("Total  1:57,50".to_owned(), Row::Total));
    assert_eq!(rows[4], ("Nuevo récord 0:38,50".to_owned(), Row::Record));

    let slower = finished([40.0, 41.0, 42.0], None, true);
    assert_eq!(slower.result_lines(Some(39.0))[4].0, "Récord 0:39,00");
    assert_eq!(slower.result_lines(None)[4].0, "Sin récord");
    let piloted = finished([40.0, 41.0, 42.0], None, false);
    assert!(
        piloted.result_lines(None)[4]
            .0
            .contains("piloto automático")
    );
}

#[test]
fn a_single_lap_has_no_last_lap_banner() {
    let mut session = TrialSession::new(1);
    session.on_lap(30.0, false, true);
    assert_eq!(session.banner.unwrap().0, Banner::Finish);
}
