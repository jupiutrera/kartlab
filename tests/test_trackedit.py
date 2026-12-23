"""Declaring, following, bridging and removing crossings on a ``TrackSpec`` (no window)."""

import math
from dataclasses import replace

import pytest

from kartlab.sim import trackedit
from kartlab.sim.levels import BridgeSpec
from kartlab.sim.track import find_crossings
from kartlab.sim.trackedit import (
    centerline,
    declare_crossing,
    flip_over,
    follow_crossings,
    free_crossings,
    remove_crossing,
    toggle_bridge,
)
from kartlab.sim.trackfile import (
    MAX_CROSSINGS,
    build_track,
    load_spec,
    spec_to_dict,
    spec_to_json,
    validate_spec,
)

EIGHT = load_spec("tracks/ocho.json")
BRIDGE = load_spec("tracks/ocho_puente.json")


def plain(spec):
    """The design as a format 1 one: the corners only, as drawn before any crossing."""
    return replace(spec, crossings=(), start=None, bridge=None)


@pytest.fixture(scope="module", params=[EIGHT, BRIDGE], ids=["ocho", "ocho_puente"])
def drawn(request):
    return plain(request.param)


def moved(spec, index, dx, dy):
    corners = list(spec.corners)
    x, y, r = corners[index]
    corners[index] = (x + dx, y + dy, r)
    return replace(spec, corners=tuple(corners))


def test_a_drawn_figure_eight_is_a_self_crossing_error(drawn):
    codes = [i.code for i in validate_spec(drawn).issues]
    assert codes == ["polygon_cross"]


def test_declaring_the_cut_makes_a_valid_format_2_design(drawn):
    spec = declare_crossing(drawn)
    assert spec is not None
    assert len(spec.crossings) == 1 and spec.start is not None
    assert math.hypot(*spec.crossings[0]) < 15.0  # the figure eight crosses near the origin
    assert validate_spec(spec).ok, validate_spec(spec).problems
    track = build_track(spec)
    assert len(track.crossings) == 1
    assert spec_to_dict(spec)["format"] == 2
    assert declare_crossing(drawn) == spec  # deterministic


def test_the_declared_point_is_the_real_cut_and_the_start_is_far_from_it(drawn):
    spec = declare_crossing(drawn)
    track = build_track(spec)
    (crossing,) = track.crossings
    assert math.hypot(crossing.x - spec.crossings[0][0], crossing.y - spec.crossings[0][1]) < 0.1
    assert math.hypot(track.points[0, 0] - crossing.x, track.points[0, 1] - crossing.y) > 100.0
    assert math.hypot(track.points[0, 0] - spec.start[0], track.points[0, 1] - spec.start[1]) < 0.1


def test_declare_keeps_a_start_that_is_already_there():
    with_start = replace(plain(EIGHT), start=EIGHT.start)
    assert declare_crossing(with_start).start == EIGHT.start


def test_there_is_nothing_to_declare_on_a_track_without_cuts_or_with_all_declared():
    example = load_spec("tracks/ejemplo.json")
    assert declare_crossing(example) is None
    assert free_crossings(example) == []
    assert declare_crossing(EIGHT) is None
    assert free_crossings(EIGHT) == []


def test_the_nearest_free_crossing_is_the_one_declared():
    spec = declare_crossing(plain(EIGHT), near=(500.0, 500.0))
    assert spec is not None
    assert declare_crossing(plain(EIGHT), near=(0.0, 0.0)) == spec  # only one cut exists


def test_no_more_than_the_formats_limit_of_crossings():
    full = replace(plain(EIGHT), crossings=((1.0, 1.0),) * MAX_CROSSINGS)
    assert declare_crossing(full) is None


def test_removing_the_last_crossing_goes_back_to_format_1(drawn):
    spec = declare_crossing(drawn)
    spec = replace(spec, bridge=BridgeSpec(0))
    back = remove_crossing(spec, 0)
    assert back.crossings == () and back.start is None and back.bridge is None
    assert back == drawn
    assert spec_to_dict(back)["format"] == 1
    assert "start" not in spec_to_dict(back) and "bridge" not in spec_to_dict(back)


def test_removing_a_crossing_renumbers_the_bridge():
    spec = replace(
        EIGHT,
        crossings=((0.0, 0.0), (50.0, 50.0), (90.0, 90.0)),
        bridge=BridgeSpec(2, "first", 4.0, 20.0),
    )
    assert remove_crossing(spec, 0).bridge == BridgeSpec(1, "first", 4.0, 20.0)
    assert remove_crossing(spec, 1).bridge == BridgeSpec(1, "first", 4.0, 20.0)
    assert remove_crossing(spec, 2).bridge is None
    assert remove_crossing(spec, 2).crossings == ((0.0, 0.0), (50.0, 50.0))
    assert remove_crossing(spec, 0).start == spec.start  # still crossings: the start stays


def test_the_bridge_toggles_and_there_is_at_most_one():
    level = EIGHT
    bridged = toggle_bridge(level, 0)
    assert bridged.bridge == BridgeSpec(0)
    assert toggle_bridge(bridged, 0).bridge is None
    two = replace(level, crossings=((0.0, 0.0), (80.0, 80.0)))
    one = toggle_bridge(two, 0)
    assert toggle_bridge(one, 1) is None  # another crossing is the bridge already
    assert toggle_bridge(one, 0).bridge is None


def test_the_branch_over_flips_only_for_the_bridge():
    bridged = toggle_bridge(EIGHT, 0)
    assert bridged.bridge.over == "second"
    assert flip_over(bridged, 0).bridge.over == "first"
    assert flip_over(flip_over(bridged, 0), 0) == bridged
    assert flip_over(EIGHT, 0) is None
    assert flip_over(bridged, 1) is None


def test_the_round_trip_of_an_edited_design_through_json_is_identical(tmp_path):
    from kartlab.sim.trackfile import load_spec as read
    from kartlab.sim.trackfile import save_spec

    spec = toggle_bridge(declare_crossing(plain(BRIDGE)), 0)
    path = tmp_path / "x.json"
    save_spec(path, spec)
    assert read(path) == spec
    assert path.read_text(encoding="utf-8") == spec_to_json(spec)


def test_a_crossing_follows_the_cut_when_a_corner_moves():
    shifted = moved(EIGHT, 0, 20.0, 15.0)
    followed = follow_crossings(shifted)
    assert followed.crossings != EIGHT.crossings
    (real,) = build_track(replace(followed, start=EIGHT.start)).crossings
    assert math.hypot(real.x - followed.crossings[0][0], real.y - followed.crossings[0][1]) < 0.6


def test_following_survives_a_jump_that_would_lose_the_crossing_without_it():
    # Four steps of a drag move the cut by 10 m in all: with the declared point staying put the
    # design loses its crossing, and a declared point that follows keeps a valid design.
    spec = fixed = EIGHT
    for _ in range(4):
        spec = follow_crossings(moved(spec, 1, 10.0, 6.0))
        fixed = moved(fixed, 1, 10.0, 6.0)
    assert math.hypot(*spec.crossings[0]) > 10.0
    assert validate_spec(spec).ok
    assert "crossing_missing" in [i.code for i in validate_spec(fixed).issues]


def test_an_edit_far_from_the_crossing_does_not_nudge_it():
    far = follow_crossings(moved(EIGHT, 3, 0.0, 1.0), EIGHT)
    assert far.crossings == EIGHT.crossings  # the file's approximate (0, 0), untouched
    assert far.start == EIGHT.start


def test_many_tiny_steps_do_not_leave_the_declared_point_behind():
    spec = EIGHT
    for _ in range(60):  # a slow drag: each step moves the cut by a fraction of a metre
        spec = follow_crossings(moved(spec, 1, 0.5, 0.3), spec)
    (real,) = (
        build_track(replace(spec, start=EIGHT.start)).crossings
        if validate_spec(replace(spec, start=EIGHT.start)).ok
        else (None,)
    )
    assert math.hypot(*spec.crossings[0]) > 8.0
    assert "crossing_missing" not in [i.code for i in validate_spec(spec).issues]


def test_when_the_cut_disappears_the_crossing_stays_and_is_a_problem():
    gone = follow_crossings(moved(EIGHT, 0, 200.0, 200.0))
    assert gone.crossings == EIGHT.crossings  # not removed on its own
    assert "crossing_missing" in [i.code for i in validate_spec(gone).issues]


def test_the_start_follows_the_road_it_was_on():
    shifted = moved(BRIDGE, 3, 6.0, 0.0)  # moves the road near the start (206.6, -54.3)
    followed = follow_crossings(shifted)
    assert followed.start != BRIDGE.start
    report = validate_spec(followed)
    assert "start_off_track" not in [i.code for i in report.issues]


def test_a_design_without_crossings_is_returned_as_it_is():
    example = load_spec("tracks/ejemplo.json")
    assert follow_crossings(example) is example


def test_the_centerline_of_a_broken_design_is_none_not_an_error():
    example = load_spec("tracks/ejemplo.json")
    assert centerline(replace(example, corners=example.corners[:2])) is None
    close = (*example.corners[:1], (example.corners[0][0] + 1, example.corners[0][1], 20.0))
    assert centerline(replace(example, corners=close + example.corners[1:])) is None
    assert trackedit.centerline(example) is not None


@pytest.mark.parametrize("step", [(40.0, 0.0), (-40.0, 0.0), (0.0, 40.0), (0.0, -40.0)])
def test_one_big_move_does_not_lose_the_crossing(step):
    """A fast drag is one mouse event of tens of metres: the cut ends farther from the
    declared point than the validator matches, and it must follow it anyway."""
    after = follow_crossings(moved(EIGHT, 0, *step), EIGHT)
    (cut,) = find_crossings(centerline(after))
    assert math.dist((cut.x, cut.y), after.crossings[0]) < 0.1
