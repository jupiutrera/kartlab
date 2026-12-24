//! Integer rectangles.

/// A rectangle of pixels: top left corner and size. The right and bottom edges are outside.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    /// A `w` x `h` rectangle centred on a point (an even size leans to the top left).
    pub const fn centered(center: (i32, i32), w: i32, h: i32) -> Self {
        Self::new(center.0 - w / 2, center.1 - h / 2, w, h)
    }

    pub const fn right(&self) -> i32 {
        self.x + self.w
    }

    pub const fn bottom(&self) -> i32 {
        self.y + self.h
    }

    pub const fn center_x(&self) -> i32 {
        self.x + self.w / 2
    }

    pub const fn center_y(&self) -> i32 {
        self.y + self.h / 2
    }

    pub const fn center(&self) -> (i32, i32) {
        (self.center_x(), self.center_y())
    }

    pub const fn size(&self) -> (i32, i32) {
        (self.w, self.h)
    }

    pub const fn is_empty(&self) -> bool {
        self.w <= 0 || self.h <= 0
    }

    pub const fn area(&self) -> i32 {
        self.w * self.h
    }

    pub const fn contains(&self, point: (i32, i32)) -> bool {
        point.0 >= self.x && point.0 < self.right() && point.1 >= self.y && point.1 < self.bottom()
    }

    pub const fn moved(&self, dx: i32, dy: i32) -> Self {
        Self::new(self.x + dx, self.y + dy, self.w, self.h)
    }

    /// Grow (or shrink, with negative numbers) around the centre by `dx`, `dy` in total.
    pub const fn inflated(&self, dx: i32, dy: i32) -> Self {
        Self::new(self.x - dx / 2, self.y - dy / 2, self.w + dx, self.h + dy)
    }

    /// Whether two rectangles share a pixel.
    pub const fn overlaps(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.x < other.right()
            && other.x < self.right()
            && self.y < other.bottom()
            && other.y < self.bottom()
    }

    /// The part inside `other`; empty (at this rectangle's corner) if they do not touch.
    pub fn clip(&self, other: &Self) -> Self {
        let (x0, y0) = (self.x.max(other.x), self.y.max(other.y));
        let (x1, y1) = (
            self.right().min(other.right()),
            self.bottom().min(other.bottom()),
        );
        if x1 <= x0 || y1 <= y0 {
            Self::new(self.x, self.y, 0, 0)
        } else {
            Self::new(x0, y0, x1 - x0, y1 - y0)
        }
    }

    /// Moved the least that puts it inside `outer`; centred on it along a side that does not fit.
    pub fn clamped(&self, outer: &Self) -> Self {
        let axis = |at: i32, size: i32, start: i32, room: i32| {
            if size >= room {
                start + (room - size) / 2
            } else {
                at.clamp(start, start + room - size)
            }
        };
        Self::new(
            axis(self.x, self.w, outer.x, outer.w),
            axis(self.y, self.h, outer.y, outer.h),
            self.w,
            self.h,
        )
    }

    /// The smallest rectangle that holds both.
    pub fn union(&self, other: &Self) -> Self {
        let (x0, y0) = (self.x.min(other.x), self.y.min(other.y));
        let (x1, y1) = (
            self.right().max(other.right()),
            self.bottom().max(other.bottom()),
        );
        Self::new(x0, y0, x1 - x0, y1 - y0)
    }
}
