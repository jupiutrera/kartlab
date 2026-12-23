# ruff: noqa: E402
"""Record what the Python editor shows after a few sessions, for the Rust tests to repeat.

Run from the root of the repository:

    uv run python crates/kartlab/tests/golden/generate_editor.py

Each scenario is a list of input events in canvas pixels. ``editor/scenarios.json`` keeps the
events and what they left (the design, the message), and ``editor/<name>.png`` the canvas.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

HERE = Path(__file__).parent
REPO = HERE.parents[3]
OUT = HERE / "editor"
sys.path.insert(0, str(REPO / "src"))

# The shared generator makes the start line fall where the Rust version puts it.
_shared = importlib.util.spec_from_file_location(
    "render_golden", REPO / "crates" / "kart-render" / "tests" / "golden" / "generate.py"
)
_shared.loader.exec_module(importlib.util.module_from_spec(_shared))

from kartlab.show import editor as ed
from kartlab.sim.trackfile import load_spec, spec_to_json

FRAME = 1 / 60
MODS = {"": 0, "shift": pygame.KMOD_SHIFT, "ctrl": pygame.KMOD_CTRL}
MODS["ctrl+shift"] = MODS["ctrl"] | MODS["shift"]
KEYS = {
    "space": pygame.K_SPACE,
    "escape": pygame.K_ESCAPE,
    "enter": pygame.K_RETURN,
    "backspace": pygame.K_BACKSPACE,
    "delete": pygame.K_DELETE,
    "left": pygame.K_LEFT,
    "right": pygame.K_RIGHT,
    "up": pygame.K_UP,
    "down": pygame.K_DOWN,
    "pageup": pygame.K_PAGEUP,
    "pagedown": pygame.K_PAGEDOWN,
    "f2": pygame.K_F2,
    "+": pygame.K_PLUS,
    "-": pygame.K_MINUS,
}

clock = [0.0]
ed.time = types.SimpleNamespace(perf_counter=lambda: clock[0])


class Session:
    """An editor on a copy of a circuit, recording every event it is given."""

    def __init__(self, root: Path, source) -> None:
        clock[0] = 0.0
        ed.REPO_ROOT = root
        self.ops: list = []
        self.file = self.text = None
        if source is None:
            spec, path, new = ed.NEW_SPEC, None, True
        else:
            if isinstance(source, str):
                self.file = source
                text = (REPO / "tracks" / f"{source}.json").read_text(encoding="utf-8")
            else:
                self.file = "design"
                text = self.text = spec_to_json(source)
            path = root / "tracks" / f"{self.file}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            spec, new = load_spec(path), False
        self.app = ed.EditorApp(
            spec,
            path,
            new=new,
            size=(1280, 800),
            tracks_dir=root / "tracks",
            root=root,
            background=False,
        )

    # events

    def key(self, name: str, mods: str = "") -> None:
        self.ops.append(["key", name, mods])
        self.app.on_key(KEYS.get(name) or pygame.key.key_code(name), MODS[mods])

    def hold_space(self, held: bool) -> None:
        self.ops.append(["space", held])
        kind = pygame.KEYDOWN if held else pygame.KEYUP
        self.app.handle_event(pygame.event.Event(kind, key=pygame.K_SPACE, mod=0))

    def down(self, pos, button: int = 1) -> None:
        self.ops.append(["down", list(pos), button])
        self.app.on_mouse_down(tuple(pos), button, 0)

    def move(self, pos, mods: str = "") -> None:
        self.ops.append(["move", list(pos), mods])
        self.app.on_mouse_motion(tuple(pos), MODS[mods])

    def up(self, pos, button: int = 1) -> None:
        self.ops.append(["up", list(pos), button])
        self.app.on_mouse_up(tuple(pos), button)

    def wheel(self, pos, notches: int, mods: str = "") -> None:
        self.ops.append(["wheel", list(pos), notches, mods])
        self.app.on_wheel(tuple(pos), notches, MODS[mods])

    def text_input(self, text: str) -> None:
        self.ops.append(["text", text])
        self.app.handle_event(pygame.event.Event(pygame.TEXTINPUT, text=text))

    def wait(self, seconds: float) -> None:
        self.ops.append(["wait", seconds])
        clock[0] += seconds
        self.app.update(clock[0])

    # gestures

    def px(self, x: float, y: float) -> tuple[int, int]:
        sx, sy = self.app.view.to_screen(x, y)
        return round(sx), round(sy)

    def corner(self, index: int) -> tuple[int, int]:
        x, y, _ = self.app.spec.corners[index]
        return self.px(x, y)

    def click(self, pos, button: int = 1) -> None:
        self.move(pos)
        self.down(pos, button)
        self.up(pos, button)

    def drag(self, start, end, button: int = 1, mods: str = "", release: bool = True) -> None:
        self.move(start)
        self.down(start, button)
        for k in range(1, 5):
            pos = tuple(round(a + (b - a) * k / 4) for a, b in zip(start, end, strict=True))
            self.move(pos, mods)
        if release:
            self.up(end, button)

    def finish(self, name: str) -> dict:
        clock[0] += FRAME
        self.app.update(clock[0])
        self.app.settle()
        self.app.draw()
        pygame.image.save(self.app.surface, str(OUT / f"{name}.png"))
        app = self.app
        result = {
            "name": name,
            "file": self.file,
            "design": self.text,
            "ops": self.ops,
            "spec": spec_to_json(app.spec),
            "message": app.message,
            "selected": app.selected,
            "crossing": app.sel_cross,
            "dirty": app.model.dirty,
        }
        app.close()
        return result


# -- the sessions ----------------------------------------------------------------------------


def draw_eight(s: Session) -> None:
    """A figure eight from the new-track template: one corner out, five dragged."""
    s.click(s.corner(5), 3)
    s.key("-")
    s.key("-")
    target = load_spec(REPO / "tracks" / "ocho_puente.json").corners
    for i, (x, y, _) in enumerate(target):
        s.drag(s.corner(i), s.px(x, y))
    s.move((5, 90))
    s.app.settle()


def quiet(s: Session) -> None:
    """Long enough for the messages to go away."""
    s.wait(10.0)


def opened(s: Session) -> None:
    pass


def corner_selected(s: Session) -> None:
    s.click(s.corner(3))


def edge_hover(s: Session) -> None:
    quiet(s)
    a, b = s.corner(0), s.corner(1)
    s.move(((a[0] + b[0]) // 2 + 1, (a[1] + b[1]) // 2 + 1))


def dragging(s: Session) -> None:
    quiet(s)
    start = s.corner(5)
    s.drag(start, (start[0] + 11, start[1] - 7), release=False)


def snapped(s: Session) -> None:
    start = s.corner(1)
    s.drag(start, (start[0] + 9, start[1] + 13), mods="ctrl")


def inserted(s: Session) -> None:
    a, b = s.corner(1), s.corner(2)
    mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
    s.drag(mid, (mid[0] + 8, mid[1] + 10))


def invalid(s: Session) -> None:
    quiet(s)
    s.drag(s.corner(0), s.px(330, 250))
    s.move((5, 90))


def invalid_many(s: Session) -> None:
    quiet(s)
    s.drag(s.corner(1), s.corner(0))
    s.move((260, 80))


def invalid_focused(s: Session) -> None:
    s.drag(s.corner(1), s.corner(0))
    s.app.settle()
    s.app.draw()
    row, _ = s.app._issue_rows[0]
    s.wait(0.1)
    s.click(row.center)


def refused_save(s: Session) -> None:
    s.drag(s.corner(0), s.px(330, 250))
    s.key("s", "ctrl")


def radius_wheel(s: Session) -> None:
    pos = s.corner(3)
    s.move(pos)
    s.wheel(pos, 1)
    s.wheel(pos, 1, "shift")


def huge_radius(s: Session) -> None:
    pos = s.corner(3)
    s.move(pos)
    for _ in range(30):
        s.wheel(pos, 1, "shift")
    s.move((5, 90))


def too_short_sides(s: Session) -> None:
    s.drag(s.corner(3), s.corner(2))
    s.move((5, 90))


def broken_zoomed(s: Session) -> None:
    """No road: the polygon as wide as the road, which zooming in makes thick."""
    s.drag(s.corner(0), s.px(330, 250))
    s.wheel(s.px(200, 120), 9)
    s.move((5, 90))


def rings_small(s: Session) -> None:
    """The other half of the pulse of the rings, with no message left."""
    s.drag(s.corner(0), s.px(330, 250))
    s.move((5, 90))
    s.wait(10.7)


def panned(s: Session) -> None:
    quiet(s)
    s.drag((100, 90), (140, 60), button=2)
    s.wheel((60, 50), 3)
    s.hold_space(True)
    s.drag((80, 80), (70, 92))
    s.hold_space(False)


def zoomed_in(s: Session) -> None:
    s.wheel((110, 90), 12)
    s.drag((100, 90), (200, 170), button=2)


def zoomed_out(s: Session) -> None:
    s.wheel((110, 90), -20)


def nudged(s: Session) -> None:
    s.click(s.corner(4))
    s.key("up", "shift")
    s.key("right")
    s.key("pageup")
    s.key("d")


def panel_buttons(s: Session) -> None:
    # "-" of the width, "+" of the scenery twice, and hovering one of them
    buttons = s.app.buttons
    s.click(buttons["width-"].center)
    s.click(buttons["seed+"].center)
    s.click(buttons["seed+"].center)


def saved(s: Session) -> None:
    s.key("pagedown")
    s.key("s", "ctrl")


def undone(s: Session) -> None:
    s.key("pagedown")
    s.key("z", "ctrl")


def help_shown(s: Session) -> None:
    s.key("h")


def renaming(s: Session) -> None:
    s.key("f2")


def renaming_typed(s: Session) -> None:
    s.key("f2")
    s.text_input("Valle del Ñandú")


def renaming_full(s: Session) -> None:
    s.key("f2")
    s.key("backspace")
    s.text_input(" y una cola larguísima que no cabe entera")


def saving_as(s: Session) -> None:
    s.key("s", "ctrl+shift")


def saving_outside(s: Session) -> None:
    s.key("s", "ctrl+shift")
    s.text_input("../fuera")
    s.key("enter")


def quit_warning(s: Session) -> None:
    s.key("pageup")
    s.key("escape")


def cut(s: Session) -> None:
    draw_eight(s)


def cut_notice_hover(s: Session) -> None:
    draw_eight(s)
    s.app.draw()
    row, _ = s.app._issue_rows[0]
    s.move(row.center)
    s.wait(10.0)


def cut_made(s: Session) -> None:
    draw_eight(s)
    s.key("c")


def cut_made_bridge(s: Session) -> None:
    draw_eight(s)
    s.key("c")
    s.key("b")
    s.key("o")


def cross_chosen(s: Session) -> None:
    s.click(s.px(*s.app.spec.crossings[0]))


def cross_bridged(s: Session) -> None:
    cross_chosen(s)
    s.key("b")


def bridge_chosen(s: Session) -> None:
    quiet(s)
    cross_chosen(s)
    s.move((5, 90))


def bridge_flipped(s: Session) -> None:
    cross_chosen(s)
    s.key("o")


def bridge_zoomed(s: Session) -> None:
    quiet(s)
    s.wheel(s.px(*s.app.spec.crossings[0]), 8)


def bridge_broken(s: Session) -> None:
    quiet(s)
    cross_chosen(s)
    s.drag(s.corner(2), s.corner(3))
    s.move((5, 90))


def crossing_gone(s: Session) -> None:
    s.drag(s.corner(0), s.px(40, 60))
    s.move((5, 90))


def two_crossings(s: Session) -> None:
    s.wait(10.0)


EIGHT = load_spec(REPO / "tracks" / "ocho.json")
SCENARIOS = [
    ("example", "ejemplo", opened),
    ("eight", "ocho", opened),
    ("eight_bridge", "ocho_puente", opened),
    ("new_track", None, opened),
    ("corner_selected", "ejemplo", corner_selected),
    ("edge_hover", "ejemplo", edge_hover),
    ("dragging", "ejemplo", dragging),
    ("snapped", "ejemplo", snapped),
    ("inserted", "ejemplo", inserted),
    ("invalid", "ejemplo", invalid),
    ("invalid_many", "ejemplo", invalid_many),
    ("invalid_focused", "ejemplo", invalid_focused),
    ("refused_save", "ejemplo", refused_save),
    ("radius_wheel", "ejemplo", radius_wheel),
    ("huge_radius", "ejemplo", huge_radius),
    ("broken_zoomed", "ejemplo", broken_zoomed),
    ("rings_small", "ejemplo", rings_small),
    ("too_short_sides", "ejemplo", too_short_sides),
    ("panned", "ejemplo", panned),
    ("zoomed_in", "ejemplo", zoomed_in),
    ("zoomed_out", "ejemplo", zoomed_out),
    ("nudged", "ejemplo", nudged),
    ("panel_buttons", "ejemplo", panel_buttons),
    ("saved", "ejemplo", saved),
    ("undone", "ejemplo", undone),
    ("help", "ejemplo", help_shown),
    ("renaming", "ejemplo", renaming),
    ("renaming_typed", "ejemplo", renaming_typed),
    ("renaming_full", "ejemplo", renaming_full),
    ("saving_as", "ejemplo", saving_as),
    ("saving_outside", "ejemplo", saving_outside),
    ("quit_warning", "ejemplo", quit_warning),
    ("cut", None, cut),
    ("cut_notice_hover", None, cut_notice_hover),
    ("cut_made", None, cut_made),
    ("cut_made_bridge", None, cut_made_bridge),
    ("cross_chosen", "ocho", cross_chosen),
    ("cross_bridged", "ocho", cross_bridged),
    ("bridge_chosen", "ocho_puente", bridge_chosen),
    ("bridge_flipped", "ocho_puente", bridge_flipped),
    ("bridge_zoomed", "ocho_puente", bridge_zoomed),
    ("bridge_broken", "ocho_puente", bridge_broken),
    ("crossing_gone", "ocho", crossing_gone),
    (
        "two_crossings",
        replace(EIGHT, crossings=((0.0, 0.0), (400.0, 0.0)), start=None),
        two_crossings,
    ),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pygame.display.init()
    os.chdir(REPO)
    results = []
    for name, source, script in SCENARIOS:
        root = Path(tempfile.mkdtemp(prefix="kartlab-golden-"))
        try:
            session = Session(root, source)
            script(session)
            results.append(session.finish(name))
        finally:
            shutil.rmtree(root, ignore_errors=True)
        print(name)
    text = json.dumps(results, ensure_ascii=False, separators=(",", ":"))
    (OUT / "scenarios.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
