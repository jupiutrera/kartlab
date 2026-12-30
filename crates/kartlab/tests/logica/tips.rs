//! What a player who has not done something yet is told while driving.

use kart_core::autopilot::Autopilot;
use kart_core::drift::DriftState;
use kart_core::race::{Racer, Start};
use kart_render::sparks::level_of;
use kartlab::app::Key;
use kartlab::paths::Paths;
use kartlab::play::keys::{Action, Keys};
use kartlab::play::settings::Settings;
use kartlab::play::tips::{Learned, Tip, Tips};

use super::{Folder, harbor};

/// A player at the wheel in the harbor.
struct Player {
    racer: Racer,
    drift: DriftState,
    tips: Tips,
    pilot: Autopilot,
}

impl Player {
    fn new(learned: Learned) -> Self {
        let racer = Racer::new(harbor(), Start::default());
        Self {
            pilot: Autopilot::new(&racer.track, &racer.params),
            racer,
            drift: DriftState::default(),
            tips: Tips::new(learned, Keys::default()),
        }
    }

    fn step(&mut self, steer: f64, throttle: f64, hold: bool) -> Option<Tip> {
        let before = self.drift;
        self.drift.hold = hold;
        self.racer.step_drifting(steer, throttle, &mut self.drift);
        self.tips
            .follow(&self.racer, throttle, &before, &self.drift);
        self.shown()
    }

    /// One step of somebody who knows the way and never drifts.
    fn follow_the_road(&mut self) -> Option<Tip> {
        let (steer, throttle) = self.pilot.act(&self.racer);
        self.step(steer, throttle, false)
    }

    fn shown(&self) -> Option<Tip> {
        self.tips.shown().map(|(tip, _)| tip)
    }

    fn says(&self) -> String {
        let text = self.tips.text().unwrap_or_default();
        text.into_iter().map(|(piece, _)| piece).collect()
    }
}

#[test]
fn each_thing_is_said_when_it_is_of_use_and_until_it_is_done() {
    let folder = Folder::new("tips");
    let paths = Paths::new(&folder.0);
    let saved = || Settings::load(&paths.settings()).tips_done;
    let mut player = Player::new(Learned::default());
    for _ in 0..60 {
        assert_eq!(player.step(0.0, 0.0, false), None, "there is no hurry");
    }
    for _ in 0..60 {
        player.step(0.0, 0.0, false);
    }
    assert_eq!(player.says(), "Acelera con W o ↑");
    while player.shown() == Some(Tip::Throttle) {
        player.follow_the_road();
        assert!(player.racer.time < 5.0);
    }
    player.tips.save(Some(&paths));
    assert!(saved().has(Tip::Throttle) && !saved().has(Tip::Drift));

    // The first bend of the harbor needs no more than the wheel at first.
    while player.shown().is_none() {
        player.follow_the_road();
        assert!(player.racer.time < 30.0);
    }
    assert_eq!(player.says(), "Mantén Mayús o Espacio y gira");
    let bend = |racer: &Racer| racer.track.curvature[racer.position.index];
    while bend(&player.racer).abs() < 0.03 {
        player.follow_the_road();
    }
    let side = bend(&player.racer).signum();
    while player.shown() == Some(Tip::Drift) {
        player.step(side, 1.0, true);
        assert!(player.racer.time < 40.0);
    }
    assert_eq!(player.says(), "Suelta en magenta: más turbo");
    // Too soon: there is a turbo, but not one worth waiting for.
    for _ in 0..30 {
        player.step(side, 1.0, true);
    }
    assert_eq!(level_of(player.drift.charge()), 1);
    player.step(side, 1.0, false);
    assert!(player.drift.pushing());
    assert_eq!(player.shown(), Some(Tip::Turbo));
    while level_of(player.drift.charge()) < 2 {
        player.step(side, 1.0, true);
        assert!(player.racer.time < 60.0);
    }
    player.step(side, 1.0, false);
    assert_eq!(player.shown(), None);
    player.tips.save(Some(&paths));
    assert!(saved().has(Tip::Turbo) && !saved().has(Tip::Launch));

    // The next time, the countdown has something else to say.
    player.tips.wait_for_the_start();
    assert_eq!(player.says(), "Acelera justo antes del ¡YA!");
    player.racer.reset(Start::default());
    player.drift = DriftState::default();
    let before = player.drift;
    player.drift.launch(0.3);
    player.racer.step_drifting(0.0, 1.0, &mut player.drift);
    player
        .tips
        .follow(&player.racer, 1.0, &before, &player.drift);
    assert_eq!(player.shown(), None);
    player.tips.save(Some(&paths));
    assert_eq!(saved(), Learned::ALL);
}

#[test]
fn who_already_knows_is_told_nothing_and_saves_nothing() {
    let folder = Folder::new("tips-known");
    let paths = Paths::new(&folder.0);
    let mut player = Player::new(Learned::ALL);
    player.tips.wait_for_the_start();
    for _ in 0..60 * 30 {
        assert_eq!(player.follow_the_road(), None);
    }
    player.tips.save(Some(&paths));
    assert!(!paths.settings().exists());
}

/// Who does not want to drift is not told at every bend for ever.
#[test]
fn a_tip_can_be_read_and_comes_up_four_times_at_most() {
    let mut player = Player::new(Learned::default());
    let mut lengths = Vec::new();
    let mut since = None;
    while player.racer.laps() < 3 {
        let time = player.racer.time;
        match (player.follow_the_road(), since) {
            (Some(tip), None) => {
                assert_eq!(tip, Tip::Drift);
                since = Some(time);
            }
            (None, Some(start)) => {
                lengths.push(time - start);
                since = None;
            }
            _ => {}
        }
    }
    assert_eq!(lengths.len(), 4, "{lengths:?}");
    assert!(lengths.iter().all(|&length| length > 2.9), "{lengths:?}");
}

/// Before the start there is nothing else to look at.
#[test]
fn the_countdown_says_how_to_go_with_the_keys_of_the_player() {
    let mut player = Player::new(Learned::default());
    player
        .tips
        .keys
        .assign(Action::Accelerate, Key::Char('z'))
        .unwrap();
    player.tips.keys.assign(Action::Drift, Key::Ctrl).unwrap();
    for _ in 0..180 {
        player.tips.wait_for_the_start();
    }
    assert_eq!(player.says(), "Acelera con Z o ↑");
    // Still there if nothing is pressed.
    assert_eq!(player.step(0.0, 0.0, false), Some(Tip::Throttle));
    player.tips.restart();
    assert_eq!(player.shown(), None);
    while player.shown() != Some(Tip::Drift) {
        player.follow_the_road();
    }
    assert_eq!(player.says(), "Mantén Ctrl o Espacio y gira");
}
