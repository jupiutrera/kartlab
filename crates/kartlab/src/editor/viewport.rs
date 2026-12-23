//! The camera of the editor: world metres (y up) to canvas pixels (y down).

/// Pixels per metre.
pub const ZOOM_MIN: f64 = 0.03;
pub const ZOOM_MAX: f64 = 6.0;
/// Canvas pixels left around the design when it is fitted.
const FIT_MARGIN: f64 = 14.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// The world point in the middle of the view.
    pub cx: f64,
    pub cy: f64,
    /// Pixels per metre.
    pub zoom: f64,
    pub size: (i32, i32),
}

impl Viewport {
    pub fn new(size: (i32, i32)) -> Self {
        Self {
            cx: 0.0,
            cy: 0.0,
            zoom: 1.0,
            size,
        }
    }

    fn half(&self) -> (f64, f64) {
        (f64::from(self.size.0) / 2.0, f64::from(self.size.1) / 2.0)
    }

    pub fn to_screen(&self, [x, y]: [f64; 2]) -> (f64, f64) {
        let (w, h) = self.half();
        ((x - self.cx) * self.zoom + w, h - (y - self.cy) * self.zoom)
    }

    pub fn to_world(&self, (sx, sy): (f64, f64)) -> [f64; 2] {
        let (w, h) = self.half();
        [
            self.cx + (sx - w) / self.zoom,
            self.cy + (h - sy) / self.zoom,
        ]
    }

    /// Zoom keeping the world point under `pos` where it is.
    pub fn zoom_at(&mut self, pos: (f64, f64), factor: f64) {
        let [wx, wy] = self.to_world(pos);
        self.zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        let (w, h) = self.half();
        self.cx = wx - (pos.0 - w) / self.zoom;
        self.cy = wy - (h - pos.1) / self.zoom;
    }

    /// Move the view by a mouse displacement in pixels.
    pub fn pan(&mut self, dx: f64, dy: f64) {
        self.cx -= dx / self.zoom;
        self.cy += dy / self.zoom;
    }

    /// Show a box of the world, `[xmin, ymin, xmax, ymax]`, as big as it fits.
    pub fn fit(&mut self, [xmin, ymin, xmax, ymax]: [f64; 4]) {
        let (span_x, span_y) = ((xmax - xmin).max(20.0), (ymax - ymin).max(20.0));
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        self.zoom = ((w - 2.0 * FIT_MARGIN) / span_x)
            .min((h - 2.0 * FIT_MARGIN) / span_y)
            .clamp(ZOOM_MIN, ZOOM_MAX);
        (self.cx, self.cy) = ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0);
    }
}
