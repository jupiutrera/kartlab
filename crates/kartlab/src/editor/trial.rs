//! An AI tries the design each time it is left alone: the lap it does, or where it stops.

use kart_core::trackfile::{TrackSpec, build_track};
use kart_train::run::RunPaths;

use crate::paths::Paths;
use crate::play::aitimes::{AiTimes, Answer};

/// Who tries the designs: the AI that races on any circuit, or the one that has learned the
/// circuit being edited if it is faster there.
pub struct TestDriver {
    pub paths: Paths,
    pub usual: Option<RunPaths>,
}

pub(super) struct Trial {
    driver: TestDriver,
    times: AiTimes,
    /// The last design tried, and the question about it. `None` in it: there is no AI at all.
    asked: Option<(TrackSpec, Option<usize>)>,
}

impl Trial {
    pub fn new(driver: TestDriver) -> Self {
        Self {
            driver,
            times: AiTimes::default(),
            asked: None,
        }
    }

    /// Ask again about the same design: someone may have learned it meanwhile.
    pub fn forget(&mut self) {
        self.asked = None;
    }

    /// What the AI does on `spec`, a valid design. A new one is only tried once it is `settled`.
    /// Without a player it is known at once.
    pub fn follow(&mut self, spec: &TrackSpec, settled: bool, interactive: bool) -> Option<Answer> {
        let index = match &self.asked {
            Some((design, index)) if same_road(design, spec) => *index,
            Some((_, None)) if !settled => None,
            _ if !settled => return Some(Answer::Pending),
            _ => {
                let track = build_track(spec).ok()?;
                let usual = self.driver.usual.as_ref();
                let index = self.times.ask(&self.driver.paths, &track, usual);
                self.asked = Some((spec.clone(), index));
                index
            }
        }?;
        if !interactive {
            self.times.wait();
        }
        Some(self.times.answer(index))
    }
}

/// Whether they are the same circuit for a driver: the scenery does not count.
fn same_road(a: &TrackSpec, b: &TrackSpec) -> bool {
    (&a.name, a.width, &a.corners, a.start) == (&b.name, b.width, &b.corners, b.start)
        && (&a.crossings, a.bridge) == (&b.crossings, b.bridge)
}
