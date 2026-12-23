"""Crossings and bridges in the track editor, driven headless with synthetic events."""

import json
import random
from dataclasses import replace
from pathlib import Path

import pygame
import pytest

from kartlab.show import editor as ed
from kartlab.show.editor import EditorApp
from kartlab.sim.trackfile import (
    TrackFileError,
    build_track,
    load_spec,
    load_track_file,
    spec_to_dict,
    spec_to_json,
    validate_spec,
)
from kartlab.sim.trackissues import Issue, analyze

EIGHT = Path("tracks/ocho.json")
BRIDGE = Path("tracks/ocho_puente.json")
NO_MODS = 0
TARGET = load_spec(BRIDGE).corners  # a figure eight: five corners


class FakeProcess:
    def poll(self):
        return None


@pytest.fixture
def launched():
    return []


@pytest.fixture
def make_app(tmp_path, launched):
    apps = []

    def spawn(command):
        launched.append(list(command))
        return FakeProcess()

    def make(source, **kwargs):
        spec, path = (load_spec(source), source) if isinstance(source, Path) else (source, None)
        kwargs.setdefault("path", path)
        kwargs.setdefault("background", False)
        app = EditorApp(
            spec,
            size=(1280, 800),
            spawn=spawn,
            tracks_dir=tmp_path / "tracks",
            root=tmp_path,
            **kwargs,
        )
        apps.append(app)
        return app

    yield make
    for app in apps:
        app.close()
    pygame.quit()


# -- helpers ---------------------------------------------------------------------------------


def px(app, x, y):
    sx, sy = app.view.to_screen(x, y)
    return round(sx), round(sy)


def corner_px(app, index):
    x, y = app.corner_screen(index)
    return round(x), round(y)


def drag(app, start, end, steps=8):
    app.on_mouse_down(start, 1, NO_MODS)
    for k in range(1, steps + 1):
        pos = (
            round(start[0] + (end[0] - start[0]) * k / steps),
            round(start[1] + (end[1] - start[1]) * k / steps),
        )
        app.on_mouse_motion(pos, NO_MODS)
        app.update()
    app.on_mouse_up(end, 1)


def click(app, pos):
    app.on_mouse_down(pos, 1, NO_MODS)
    app.on_mouse_up(pos, 1)


def key(app, k, mods=NO_MODS):
    app.on_key(k, mods)


def codes(app):
    return [issue.code for issue in app.analysis.issues]


def drawn_eight(make_app):
    """A figure eight drawn from the new-track template: one corner out, five dragged."""
    app = make_app(ed.NEW_SPEC, new=True)
    app.delete_corner(5)
    app.view.fit((-250, -200, 300, 250))
    for i, (x, y, _) in enumerate(TARGET):
        drag(app, corner_px(app, i), px(app, x, y))
    app.mouse = None  # the pointer is not over any corner
    app._update_hover()
    app.settle()
    return app


# -- drawing a figure eight and making the crossing ---------------------------------------------


def test_a_drawn_figure_eight_offers_to_make_the_crossing(make_app):
    app = drawn_eight(make_app)
    assert app.verdict == "invalid"
    assert codes(app) == ["polygon_cross"]
    (issue,) = app.analysis.issues
    assert issue.is_cut and issue.points
    assert app._hints()[0].startswith("C ")  # the panel says which key makes it
    app.draw()  # the notice and the hint draw without trouble


def test_c_declares_the_cut_and_the_design_becomes_format_2(make_app):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    app.settle()
    assert len(app.spec.crossings) == 1 and app.spec.start is not None
    assert app.sel_cross == 0
    assert app.verdict == "valid", [i.message for i in app.analysis.issues]
    assert app.analysis.report.crossings == 1
    assert app.model.dirty
    app.draw()


def test_a_click_on_the_notice_makes_the_crossing_too(make_app):
    app = drawn_eight(make_app)
    app.draw()
    (row, _) = app._issue_rows[0]
    app.on_mouse_down(row.center, 1, NO_MODS)
    assert len(app.spec.crossings) == 1
    app.settle()
    assert app.verdict == "valid"


def test_c_with_nothing_to_declare_only_says_so(make_app):
    app = make_app(Path("tracks/ejemplo.json"))
    before = app.spec
    key(app, pygame.K_c)
    assert app.spec == before and app.message


def test_c_is_one_undo_step(make_app):
    app = drawn_eight(make_app)
    before = app.spec
    key(app, pygame.K_c)
    assert app.spec != before
    app.undo()
    assert app.spec == before
    app.redo()
    assert len(app.spec.crossings) == 1


def test_the_made_crossing_saves_and_loads_as_a_track_with_a_crossing(make_app, tmp_path):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    target = tmp_path / "tracks" / "mi-ocho.json"
    assert app.save(target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["format"] == 2 and data["crossings"] and "start" in data and "bridge" not in data
    track = load_track_file(target)
    assert len(track.crossings) == 1 and track.levels is None
    assert load_spec(target) == app.spec
    assert target.read_text(encoding="utf-8") == spec_to_json(app.spec)


# -- choosing a crossing, bridge, branch over, removal ------------------------------------------


def test_a_click_on_the_x_chooses_the_crossing_and_elsewhere_clears_it(make_app):
    app = make_app(EIGHT)
    app.settle()
    x, y = app.spec.crossings[0]
    click(app, px(app, x, y))
    assert app.sel_cross == 0 and app.selected is None
    click(app, corner_px(app, 0))  # a corner replaces the crossing as the selection
    assert app.sel_cross is None and app.selected == 0
    click(app, px(app, x, y))
    click(app, (10, 10))  # empty ground
    assert app.sel_cross is None and app.selected is None


def test_b_makes_the_bridge_and_o_swaps_the_branch_over(make_app, tmp_path):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    key(app, pygame.K_b)
    assert app.spec.bridge is not None and app.spec.bridge.crossing == 0
    assert app.spec.bridge.over == "second"
    app.settle()  # the panel is one line only while there are problems
    assert app._crossing_note() == ["CRUCE 1: PUENTE", "ARRIBA: RAMA 2"]
    key(app, pygame.K_o)
    assert app.spec.bridge.over == "first"
    assert app._crossing_note()[1] == "ARRIBA: RAMA 1"
    app.settle()
    assert app.verdict == "valid", [i.message for i in app.analysis.issues]
    app.draw()
    target = tmp_path / "tracks" / "mi-puente.json"
    assert app.save(target)
    track = load_track_file(target)
    assert track.levels is not None and track.levels.over_first
    assert json.loads(target.read_text(encoding="utf-8"))["bridge"]["over"] == "first"
    key(app, pygame.K_b)  # back to a level crossing
    assert app.spec.bridge is None
    assert app._crossing_note() == ["CRUCE 1: A NIVEL"]


def test_o_on_a_level_crossing_and_b_without_a_crossing_only_warn(make_app):
    app = make_app(EIGHT)
    key(app, pygame.K_b)  # nothing chosen
    assert app.spec == load_spec(EIGHT) and app.message
    app.sel_cross = 0
    key(app, pygame.K_o)  # not a bridge
    assert app.spec == load_spec(EIGHT) and "nivel" in app.message


def test_there_is_at_most_one_bridge(make_app):
    two = replace(load_spec(EIGHT), crossings=((0.0, 0.0), (400.0, 0.0)), start=None)
    app = make_app(two)
    app.sel_cross = 0
    key(app, pygame.K_b)
    assert app.spec.bridge.crossing == 0
    app.sel_cross = 1
    key(app, pygame.K_b)
    assert app.spec.bridge.crossing == 0  # still the first one
    assert "cruce 1" in app.message.lower()


def test_supr_removes_the_chosen_crossing_and_the_file_is_format_1_again(make_app):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    key(app, pygame.K_b)
    key(app, pygame.K_DELETE)
    spec = app.spec
    assert spec.crossings == () and spec.start is None and spec.bridge is None
    assert spec_to_dict(spec)["format"] == 1
    data = json.loads(spec_to_json(spec))
    assert "start" not in data and "bridge" not in data and "crossings" not in data
    app.settle()
    assert codes(app) == ["polygon_cross"]  # it still cuts itself: an error again
    assert app.sel_cross is None


def test_a_figure_eight_untangled_after_removing_its_crossing_saves_as_format_1(make_app, tmp_path):
    app = make_app(EIGHT)
    key(app, pygame.K_c)  # nothing to declare: no change
    app.sel_cross = 0
    key(app, pygame.K_DELETE)
    assert app.spec.crossings == ()
    # swap two corners so the polygon no longer cuts itself
    corners = list(app.spec.corners)
    corners[2], corners[3] = corners[3], corners[2]
    app.model.apply(replace(app.spec, corners=tuple(corners)))
    app.changed()
    app.settle()
    if app.verdict == "valid":
        target = tmp_path / "tracks" / "x.json"
        assert app.save(target)
        assert json.loads(target.read_text(encoding="utf-8"))["format"] == 1


def test_supr_over_a_corner_still_deletes_the_corner(make_app):
    app = make_app(EIGHT)
    app.sel_cross = 0
    app.mouse = corner_px(app, 1)
    app._update_hover()
    key(app, pygame.K_DELETE)
    assert len(app.spec.corners) == len(load_spec(EIGHT).corners) - 1
    assert len(app.spec.crossings) == 1


def test_a_right_click_on_the_x_removes_the_crossing(make_app):
    app = make_app(EIGHT)
    corners = app.spec.corners
    app.on_mouse_down(px(app, *app.spec.crossings[0]), 3, NO_MODS)
    assert app.spec.crossings == () and app.spec.corners == corners


def test_supr_over_the_x_removes_the_crossing_not_the_chosen_corner(make_app):
    app = make_app(EIGHT)
    corners = app.spec.corners
    click(app, corner_px(app, 1))
    app.on_mouse_motion(px(app, *app.spec.crossings[0]), NO_MODS)
    key(app, pygame.K_DELETE)
    assert app.spec.crossings == () and app.spec.corners == corners


def test_c_does_not_say_there_is_no_cut_when_there_is_one(make_app):
    done = make_app(EIGHT)  # its only cut is declared
    key(done, pygame.K_c)
    assert done.message == "Todos los cortes ya son cruces"
    broken = drawn_eight(make_app)  # it cuts itself, but no road can be built to say where
    broken.model.set_radius(0, 500.0)
    broken.model.move_corner(1, *broken.spec.corners[0][:2])
    broken.changed()
    broken.settle()
    assert broken.analysis.points is None
    key(broken, pygame.K_c)
    assert broken.message == "Corrige antes los otros problemas"


# -- moving corners ------------------------------------------------------------------------------


def test_dragging_a_corner_moves_the_crossing_with_the_real_cut(make_app):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    app.settle()
    before = app.spec.crossings[0]
    x, y, _ = app.spec.corners[1]
    drag(app, corner_px(app, 1), px(app, x + 25.0, y + 15.0))
    app.settle()
    assert app.spec.crossings[0] != before
    assert "crossing_missing" not in codes(app)
    assert app.verdict == "valid", [i.message for i in app.analysis.issues]
    real = build_track(app.spec).crossings[0]
    assert abs(real.x - app.spec.crossings[0][0]) < 0.6
    assert abs(real.y - app.spec.crossings[0][1]) < 0.6


def test_a_whole_drag_is_one_undo_step_with_the_crossing_in_it(make_app):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    before = app.spec
    x, y, _ = app.spec.corners[1]
    drag(app, corner_px(app, 1), px(app, x + 25.0, y + 15.0))
    app.undo()
    assert app.spec == before


def test_when_the_cut_disappears_the_crossing_stays_and_is_red_with_its_reason(make_app):
    app = make_app(EIGHT)
    app.model.move_corner(0, 40.0, 60.0)
    app.changed()
    app.settle()
    assert app.spec.crossings  # not removed on its own
    assert app.verdict == "invalid"
    bad = [i for i in app.analysis.issues if i.code == "crossing_missing"]
    assert bad and bad[0].crossing == 0 and bad[0].points
    app.draw()


def test_an_oblique_crossing_is_red_with_the_angle(make_app):
    oblique = replace(
        load_spec(EIGHT),
        corners=(
            (-300.0, -150.0, 40.0),
            (-300.0, 150.0, 40.0),
            (300.0, -150.0, 40.0),
            (300.0, 150.0, 40.0),
        ),
        crossings=((0.0, 0.0),),
        start=None,
    )
    app = make_app(oblique)
    app.settle()
    (issue,) = app.analysis.issues
    assert issue.code == "crossing_oblique" and issue.crossing == 0
    assert "60°" in issue.message
    assert not issue.corners  # the X is to blame, not a corner
    app.draw()
    app.on_mouse_down(app._issue_rows[0][0].center, 1, NO_MODS)
    assert app.sel_cross == 0  # clicking the reason chooses its crossing


# -- the bridge's own reasons --------------------------------------------------------------------


def test_the_bridge_reasons_come_with_the_crossing(make_app, monkeypatch):
    from kartlab.sim import trackfile

    monkeypatch.setattr(trackfile, "MIN_LENGTH_RATIO", 50.0)
    app = make_app(BRIDGE)
    app.settle()
    (issue,) = app.analysis.issues
    assert issue.code == "bridge_too_short" and issue.crossing == 0
    assert "al menos 50 veces" in issue.message


@pytest.mark.parametrize("chosen", [None, 0], ids=["no crossing chosen", "crossing chosen"])
@pytest.mark.parametrize("reasons", [1, 3])
def test_a_design_with_a_bridge_still_shows_why_it_is_invalid(make_app, chosen, reasons):
    app = make_app(BRIDGE)
    app.settle()
    long = "El puente en (0, 0) mide 77 m con las rampas: el circuito debe ser mucho más largo"
    issues = tuple(Issue(long, crossing=0, code="bridge_too_short") for _ in range(reasons))
    app.analysis = replace(app.analysis, issues=issues)
    app.sel_cross = chosen
    app.draw()
    assert app._issue_rows, "no reason is listed"
    hints_top = app.panel_rect.bottom - len(app._hints()) * ed.ROW - 3
    assert all(row.bottom <= hints_top for row, _ in app._issue_rows)
    assert app._issue_rows[0][0].height >= 3 * ed.ui.LINE  # enough to read what it is about
    app.on_mouse_down(app._issue_rows[0][0].center, 1, NO_MODS)
    assert app.message == long  # the click shows it whole


# -- test drive and files ------------------------------------------------------------------------


def test_f5_drives_the_bridge_from_a_temporary_copy(make_app, launched, tmp_path):
    app = drawn_eight(make_app)
    key(app, pygame.K_c)
    key(app, pygame.K_b)
    key(app, pygame.K_F5)
    (command,) = launched
    copy = Path(command[-1])
    assert copy.exists() and not (tmp_path / "tracks").exists()  # nothing written to tracks/
    track = load_track_file(copy)
    assert track.levels is not None
    assert not list(Path("tracks").glob("nuevo-circuito*"))


@pytest.mark.parametrize("name", ["ocho.json", "ocho_puente.json"])
def test_opening_and_saving_the_shipped_eights_without_changes_is_byte_identical(
    make_app, tmp_path, name
):
    source = Path("tracks") / name
    app = make_app(source)
    app.settle()
    assert app.verdict == "valid"
    copy = tmp_path / name
    assert app.save(copy)
    assert copy.read_bytes() == source.read_bytes()


def test_the_help_lists_the_new_keys_and_the_texts_fit(make_app):
    app = make_app(EIGHT)
    keys = {k for k, _ in ed.HELP_ROWS}
    assert {"C", "B", "O", "Clic en una X"} <= keys
    assert len(ed.HELP_ROWS) <= 17  # what fits below the title on the 320x180 grid
    text = " ".join(f"{k} {d}" for k, d in ed.HELP_ROWS).lower()
    assert "mario" not in text and "nintendo" not in text
    app.show_help = True
    app.draw()


# -- the verdict is the loader's, for designs with crossings and bridges --------------------------


def loads(spec, tmp_path):
    path = tmp_path / "design.json"
    path.write_text(spec_to_json(spec), encoding="utf-8", newline="\n")
    try:
        load_track_file(path)
    except TrackFileError:
        return False
    return True


def random_design(rng, base):
    corners = list(base.corners)
    for _ in range(rng.randint(0, 3)):
        i = rng.randrange(len(corners))
        x, y, r = corners[i]
        roll = rng.random()
        if roll < 0.6:
            corners[i] = (x + rng.uniform(-60, 60), y + rng.uniform(-60, 60), r)
        elif roll < 0.8:
            corners[i] = (x, y, rng.choice([5, 20, 45, 60, 120]))
        elif roll < 0.9 and len(corners) > 3:
            del corners[i]
        else:
            corners.insert(i, (x + rng.uniform(-40, 40), y + rng.uniform(-40, 40), r))
    spec = replace(base, corners=tuple(corners), width=rng.choice([8, 12, 13, 18, 25]))
    if spec.crossings and rng.random() < 0.3:
        spec = replace(spec, crossings=((rng.uniform(-50, 50), rng.uniform(-50, 50)),))
    if spec.crossings and rng.random() < 0.2:
        spec = replace(spec, crossings=(*spec.crossings, (rng.uniform(-200, 200), 0.0)))
    if spec.bridge and rng.random() < 0.3:
        spec = replace(spec, bridge=replace(spec.bridge, ramp=rng.choice([15.0, 30.0, 50.0])))
    return spec


def test_the_editors_verdict_is_the_validators_for_designs_with_crossings_and_bridges(tmp_path):
    rng = random.Random(2024)
    bases = [load_spec(EIGHT), load_spec(BRIDGE), load_spec("tracks/ejemplo.json")]
    seen = {"valid": 0, "invalid": 0, "bridge": 0}
    for n in range(110):
        spec = random_design(rng, rng.choice(bases))
        report = validate_spec(spec)
        analysis = analyze(spec)
        assert [i.message for i in analysis.issues] == list(report.problems)
        assert [i.code for i in analysis.issues] == [i.code for i in report.issues]
        assert analysis.ok == report.ok
        try:
            build_track(spec)
            built = True
        except TrackFileError:
            built = False
        assert built == report.ok
        if n % 10 == 0:  # through the file, as the game loads it
            assert loads(spec, tmp_path) == report.ok
        seen["valid" if report.ok else "invalid"] += 1
        seen["bridge"] += bool(report.ok and spec.bridge)
        # the quick level never invents a problem the complete one does not report
        quick = {i.message for i in analyze(spec, full=False).issues}
        assert quick <= {i.message for i in analysis.issues}
    assert seen["valid"] >= 10 and seen["invalid"] >= 10 and seen["bridge"] >= 3, seen


def test_designs_made_with_the_editors_own_operations_are_judged_like_the_loader(tmp_path):
    rng = random.Random(77)
    base = load_spec(BRIDGE)
    app_ops = ("declare", "bridge", "flip", "remove", "move", "radius")
    spec = replace(base, crossings=(), start=None, bridge=None)
    model = ed.EditorModel(spec)
    for _ in range(30):
        op = rng.choice(app_ops)
        if op == "declare":
            model.declare_crossing()
        elif op == "bridge" and model.spec.crossings:
            model.toggle_bridge(0)
        elif op == "flip" and model.spec.bridge:
            model.flip_over(0)
        elif op == "remove" and model.spec.crossings:
            model.remove_crossing(rng.randrange(len(model.spec.crossings)))
        elif op == "move":
            i = rng.randrange(len(model.spec.corners))
            x, y, _ = model.spec.corners[i]
            model.move_corner(i, x + rng.uniform(-30, 30), y + rng.uniform(-30, 30))
        elif op == "radius":
            i = rng.randrange(len(model.spec.corners))
            model.set_radius(i, rng.choice([20.0, 45.0, 70.0]))
        current = model.spec
        report = validate_spec(current)
        analysis = analyze(current)
        assert [i.message for i in analysis.issues] == list(report.problems)
        assert analysis.ok == report.ok
        assert (current.crossings == ()) == (spec_to_dict(current)["format"] == 1)
        if current.bridge:
            assert current.crossings and current.bridge.crossing < len(current.crossings)
        if report.ok:
            assert loads(current, tmp_path)


def test_the_bridges_complete_validation_never_runs_on_the_interface_thread(make_app, monkeypatch):
    import threading
    import time

    ran_on = []
    real = ed.analyze

    def spy(spec, full=True):
        if full:
            ran_on.append(threading.current_thread().name)
        return real(spec, full)

    monkeypatch.setattr(ed, "analyze", spy)
    app = make_app(BRIDGE, background=True)
    ran_on.clear()  # the opening settles once, on purpose
    started = time.perf_counter()
    app.model.move_corner(3, 252.0, 22.0)  # follows the crossing: builds the road, but no more
    app.changed()
    app.update(app._last_change)  # the quick analysis
    assert time.perf_counter() - started < 0.5
    app.update(app._last_change + ed.FULL_DEBOUNCE + 0.01)
    assert not app.analysis.complete  # handed to the worker
    deadline = time.perf_counter() + 20
    while not app.analysis.complete and time.perf_counter() < deadline:
        app.update()
        time.sleep(0.005)
    assert app.analysis.complete and ran_on == ["editor-validator"]
