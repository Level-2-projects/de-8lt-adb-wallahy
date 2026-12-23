"""Unit tests for the core logic of ExamGuard.

Run from the repository root::

    python -m pytest tests/ -v

Two source files are exercised without being changed:

* ``app.py``  - ``head_offset()``, ``inside()`` and the incident
  de-duplication rule (app.py applies that rule inline in its frame loop).
* ``main.py`` - ``head_offset()`` and ``head_status()``.

Neither file can be imported the ordinary way: ``app.py`` renders a Streamlit
page at import time and ``main.py`` opens a camera and starts a capture loop at
import time. So:

* ``app.py`` is executed with ``streamlit.stop()`` patched, which stops it at
  the "Monitoring is off" branch - after the helper functions are defined and
  before any camera or model is touched. ``streamlit``, ``cv2`` and
  ``ultralytics`` are replaced by inert stubs only when they are not installed,
  so the file also runs on a bare Python + NumPy environment.
* ``main.py`` is parsed with ``ast`` and only its constants, its state
  dictionaries and the two functions are compiled and executed. The camera
  loop is never run.

Test ids (TC-xx) match the test-case table in
``docs/uml/ExamGuard_UML_Diagrams_and_Test_Cases.pdf``.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
import types
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PY = REPO_ROOT / "app.py"
MAIN_PY = REPO_ROOT / "main.py"


# --------------------------------------------------------------------------- #
# Loading the two modules without running their top-level side effects
# --------------------------------------------------------------------------- #
class _PageStop(Exception):
    """Raised by the patched streamlit.stop() to end app.py's import."""


class _Inert:
    """Stands in for anything: callable, iterable, context manager, falsy."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Inert()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Inert()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def __bool__(self):
        return False

    def __iter__(self):
        return iter((_Inert(), _Inert()))


class _StubModule(types.ModuleType):
    """A module that answers any attribute with an inert object."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _Inert()
        setattr(self, name, value)
        return value


def _install_stub(name, **extra):
    module = _StubModule(name)
    module.__dict__.update(extra)
    sys.modules[name] = module
    return module


def _stub_streamlit():
    module = _install_stub("streamlit")
    module.cache_resource = lambda func=None, **kw: func if func is not None else (lambda f: f)
    module.cache_data = module.cache_resource
    return module


def _ensure_importable(name, stub_factory, sentinel=None):
    """Import the real module, or install the stub when it is absent or fake.

    ``sentinel`` guards against the repository's own ``streamlit/`` folder being
    imported as a namespace package when pytest runs from the repository root.
    """
    try:
        module = importlib.import_module(name)
    except Exception:
        return stub_factory()
    if sentinel is not None and not hasattr(module, sentinel):
        return stub_factory()
    return module


@pytest.fixture(scope="session")
def app():
    """The real app.py module, stopped just after its helper functions."""
    _ensure_importable("streamlit", _stub_streamlit, sentinel="set_page_config")
    # cv2 and ultralytics are only used inside the frame loop; the pure
    # functions under test never call them, so inert stubs keep this fast.
    _install_stub("cv2")
    _install_stub("ultralytics", YOLO=_Inert)

    streamlit = sys.modules["streamlit"]
    original_stop = getattr(streamlit, "stop", None)
    streamlit.stop = lambda *a, **k: (_ for _ in ()).throw(_PageStop())

    spec = importlib.util.spec_from_file_location("examguard_app_under_test", APP_PY)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except _PageStop:
        pass
    except Exception:
        if not hasattr(module, "head_offset"):
            raise
    finally:
        if original_stop is None:
            del streamlit.stop
        else:
            streamlit.stop = original_stop

    assert hasattr(module, "inside"), "app.py stopped before defining inside()"
    return module


_MAIN_STATE_NAMES = {
    "CALIB_SECONDS",
    "MIN_SAMPLES",
    "MIN_STD",
    "DEV_THRESH",
    "WINDOW",
    "RATIO",
    "first_seen",
    "calib",
    "baseline",
    "std",
    "recent",
    "phone_hist",
}
_MAIN_FUNCTION_NAMES = {"head_offset", "head_status"}


def _assigned_names(target):
    """Every name bound by an assignment target, including tuple targets."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names = set()
        for element in target.elts:
            names |= _assigned_names(element)
        return names
    return set()


def load_main_namespace():
    """Compile main.py's constants, state and functions into a fresh namespace."""
    tree = ast.parse(MAIN_PY.read_text(encoding="utf-8"), filename=str(MAIN_PY))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _MAIN_FUNCTION_NAMES:
            body.append(node)
        elif isinstance(node, ast.Assign):
            targets = set()
            for target in node.targets:
                targets |= _assigned_names(target)
            if targets & _MAIN_STATE_NAMES:
                body.append(node)
    namespace = {
        "__name__": "examguard_main_under_test",
        "np": np,
        "defaultdict": defaultdict,
        "deque": deque,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MAIN_PY), "exec"), namespace)
    return namespace


@pytest.fixture()
def main_ns():
    """Fresh copy of main.py's state and functions for each test."""
    return load_main_namespace()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def keypoints(nose_x, nose_y, eye_a=(0.0, 0.0), eye_b=(10.0, 0.0)):
    return np.array([(nose_x, nose_y), eye_a, eye_b], dtype=float)


def confidences(value=0.9):
    return np.array([value, value, value], dtype=float)


def calibrate(ns, pid=1, value=0.0, start=1000.0, samples=100, step=0.1):
    """Drive head_status through a complete, successful calibration."""
    head_status = ns["head_status"]
    for index in range(samples):
        head_status(pid, value, start + index * step)
    head_status(pid, value, start + ns["CALIB_SECONDS"])
    assert pid in ns["baseline"], "calibration helper did not finish"
    return ns["baseline"][pid], ns["std"][pid]


def push(ns, pid, offsets, start=2000.0, step=0.1):
    """Feed offsets through head_status after calibration; return the last status."""
    status = ("ok", None)
    for index, offset in enumerate(offsets):
        status = ns["head_status"](pid, offset, start + index * step)
    return status


# --------------------------------------------------------------------------- #
# head_offset()  (app.py)                                            TC-01..10
# --------------------------------------------------------------------------- #
def test_tc01_head_offset_centred_head_is_zero(app):
    offset = app.head_offset(keypoints(5.0, 20.0), confidences())
    assert offset == pytest.approx(0.0)


def test_tc02_head_offset_turn_to_the_right_is_positive(app):
    offset = app.head_offset(keypoints(15.0, 20.0), confidences())
    assert offset == pytest.approx(1.0)


def test_tc03_head_offset_turn_to_the_left_is_negative(app):
    offset = app.head_offset(keypoints(-5.0, 20.0), confidences())
    assert offset == pytest.approx(-1.0)


def test_tc04_head_offset_low_confidence_returns_none(app):
    offset = app.head_offset(keypoints(15.0, 20.0), np.array([0.9, 0.49, 0.9]))
    assert offset is None


def test_tc05_head_offset_confidence_exactly_at_threshold_is_accepted(app):
    offset = app.head_offset(keypoints(15.0, 20.0), np.array([0.5, 0.5, 0.5]))
    assert offset == pytest.approx(1.0)


def test_tc06_head_offset_one_bad_keypoint_is_enough_to_return_none(app):
    for bad_index in range(3):
        cf = np.array([0.9, 0.9, 0.9])
        cf[bad_index] = 0.1
        assert app.head_offset(keypoints(15.0, 20.0), cf) is None


def test_tc07_head_offset_ignores_vertical_nose_position(app):
    low = app.head_offset(keypoints(5.0, 5.0), confidences())
    high = app.head_offset(keypoints(5.0, 500.0), confidences())
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(low)


def test_tc08_head_offset_is_scale_invariant(app):
    small = app.head_offset(keypoints(7.5, 10.0, (0.0, 0.0), (5.0, 0.0)), confidences())
    large = app.head_offset(keypoints(75.0, 100.0, (0.0, 0.0), (50.0, 0.0)), confidences())
    assert small == pytest.approx(large)
    assert small == pytest.approx(1.0)


def test_tc09_head_offset_zero_eye_distance_stays_finite(app):
    # Degenerate keypoints must not raise ZeroDivisionError; the 1e-6 guard
    # keeps the result finite (very large, and filtered out by the deviation test).
    offset = app.head_offset(keypoints(3.0, 0.0, (5.0, 5.0), (5.0, 5.0)), confidences())
    assert offset is not None
    assert np.isfinite(offset)
    assert offset == pytest.approx(-2_000_000.0)


def test_tc10_head_offset_returns_a_python_float(app):
    offset = app.head_offset(keypoints(15.0, 20.0), confidences())
    assert type(offset) is float


# --------------------------------------------------------------------------- #
# inside()  (app.py)                                                 TC-11..17
# --------------------------------------------------------------------------- #
ZONE = (0.0, 0.0, 100.0, 100.0)


def test_tc11_inside_box_centre_inside_zone(app):
    assert app.inside((10, 10, 30, 30), ZONE) is True


def test_tc12_inside_box_centre_on_zone_border_counts_as_inside(app):
    assert app.inside((-10, 40, 10, 60), ZONE) is True       # centre x = 0
    assert app.inside((90, 40, 110, 60), ZONE) is True       # centre x = 100


def test_tc13_inside_box_centre_outside_zone(app):
    assert app.inside((110, 40, 130, 60), ZONE) is False


def test_tc14_inside_uses_the_centre_not_the_corners(app):
    assert app.inside((0, 0, 10, 10), (4, 4, 6, 6)) is True


def test_tc15_inside_accepts_a_zone_of_floats(app):
    zone = (12.5, 20.0, 87.5, 95.5)
    assert app.inside((40, 40, 50, 50), zone) is True
    assert app.inside((0, 0, 20, 20), zone) is False


def test_tc16_inside_whole_frame_zone_contains_every_box(app):
    frame = (0.0, 0.0, 1920.0, 1080.0)
    assert app.inside((0, 0, 10, 10), frame) is True
    assert app.inside((1900, 1060, 1920, 1080), frame) is True


def test_tc17_inside_box_straddling_the_zone_edge(app):
    assert app.inside((90, 40, 130, 60), (0, 0, 100, 100)) is False   # centre x = 110 -> outside
    assert app.inside((60, 40, 100, 60), (0, 0, 100, 100)) is True    # centre x = 80  -> inside


# --------------------------------------------------------------------------- #
# head_status(): calibration stage  (main.py)                        TC-18..26
# --------------------------------------------------------------------------- #
def test_tc18_first_call_returns_calib_and_records_first_seen(main_ns):
    status, dev = main_ns["head_status"](7, 0.1, 500.0)
    assert status == "calib"
    assert dev is None
    assert main_ns["first_seen"][7] == 500.0


def test_tc19_calibration_never_reports_a_deviation(main_ns):
    for index in range(5):
        status, dev = main_ns["head_status"](1, 0.3, 100.0 + index)
        assert (status, dev) == ("calib", None)


def test_tc20_calibration_collects_the_offsets_it_is_given(main_ns):
    main_ns["head_status"](1, 0.2, 100.0)
    main_ns["head_status"](1, 0.4, 101.0)
    assert main_ns["calib"][1] == [0.2, 0.4]


def test_tc21_calibration_skips_missing_offsets(main_ns):
    main_ns["head_status"](1, None, 100.0)
    main_ns["head_status"](1, 0.2, 101.0)
    assert main_ns["calib"][1] == [0.2]


def test_tc22_baseline_is_ready_after_calib_seconds(main_ns):
    calibrate(main_ns, pid=3, value=0.4)
    assert 3 in main_ns["baseline"]
    assert main_ns["baseline"][3] == pytest.approx(0.4)


def test_tc23_baseline_is_the_median_not_the_mean(main_ns):
    head_status = main_ns["head_status"]
    values = [0.0] * 98 + [10.0, 20.0]          # mean is skewed, median is not
    for index, value in enumerate(values):
        head_status(9, value, 1000.0 + index * 0.1)
    head_status(9, 0.0, 1000.0 + main_ns["CALIB_SECONDS"])
    assert main_ns["baseline"][9] == pytest.approx(0.0)


def test_tc24_std_never_drops_below_min_std(main_ns):
    _, std = calibrate(main_ns, pid=4, value=0.5)
    assert std == pytest.approx(main_ns["MIN_STD"])


def test_tc25_std_uses_the_measured_spread_when_it_is_larger(main_ns):
    head_status = main_ns["head_status"]
    values = [0.0, 0.4] * 50                    # standard deviation 0.2
    for index, value in enumerate(values):
        head_status(5, value, 1000.0 + index * 0.1)
    head_status(5, 0.2, 1000.0 + main_ns["CALIB_SECONDS"])
    assert main_ns["std"][5] == pytest.approx(0.2, abs=0.002)
    assert main_ns["std"][5] > main_ns["MIN_STD"]


def test_tc26_too_few_samples_restarts_the_calibration(main_ns):
    head_status = main_ns["head_status"]
    for index in range(10):
        head_status(6, 0.1, 1000.0 + index)
    assert 6 not in main_ns["baseline"]
    head_status(6, 0.1, 1000.0 + main_ns["CALIB_SECONDS"])
    assert 6 not in main_ns["baseline"]
    assert main_ns["calib"][6] == []
    assert main_ns["first_seen"][6] == 1000.0 + main_ns["CALIB_SECONDS"]


def test_tc27_calibration_continues_until_calib_seconds_have_passed(main_ns):
    head_status = main_ns["head_status"]
    for index in range(200):
        status, _ = head_status(8, 0.1, 1000.0 + index * 0.1)   # 20 s of samples
    assert status == "calib"
    assert 8 not in main_ns["baseline"]


# --------------------------------------------------------------------------- #
# head_status(): monitoring stage  (main.py)                         TC-28..40
# --------------------------------------------------------------------------- #
def test_tc28_missing_offset_after_calibration_reports_ok(main_ns):
    calibrate(main_ns, pid=1, value=0.2)
    status, dev = main_ns["head_status"](1, None, 2000.0)
    assert (status, dev) == ("ok", None)
    assert len(main_ns["recent"][1]) == 0


def test_tc29_deviation_is_measured_in_units_of_std(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    status, dev = main_ns["head_status"](1, baseline + 3 * std, 2000.0)
    assert dev == pytest.approx(3.0)
    assert status == "ok"


def test_tc30_small_deviation_does_not_enter_the_window(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    main_ns["head_status"](1, baseline + 0.5 * std, 2000.0)
    assert list(main_ns["recent"][1]) == [False]


def test_tc31_large_deviation_enters_the_window_as_true(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    main_ns["head_status"](1, baseline + 4 * std, 2000.0)
    assert list(main_ns["recent"][1]) == [True]


def test_tc32_a_single_bad_frame_is_not_flagged(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    status, _ = main_ns["head_status"](1, baseline + 10 * std, 2000.0)
    assert status == "ok"


def test_tc33_window_not_yet_full_is_not_flagged(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    offsets = [baseline + 10 * std] * 29
    status, _ = push(main_ns, 1, offsets)
    assert len(main_ns["recent"][1]) == 29
    assert status == "ok"


def test_tc34_share_equal_to_ratio_is_not_flagged(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    offsets = [baseline + 10 * std] * 21 + [baseline] * 9       # 21/30 = 0.70
    status, _ = push(main_ns, 1, offsets)
    assert len(main_ns["recent"][1]) == 30
    assert status == "ok"


def test_tc35_share_above_ratio_is_flagged(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    offsets = [baseline + 10 * std] * 22 + [baseline] * 8       # 22/30 = 0.73
    status, _ = push(main_ns, 1, offsets)
    assert status == "flag"


def test_tc36_flag_reports_the_current_deviation(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    offsets = [baseline + 10 * std] * 30
    status, dev = push(main_ns, 1, offsets)
    assert status == "flag"
    assert dev == pytest.approx(10.0)


def test_tc37_flag_clears_when_the_window_rolls_back_to_ok(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    status, _ = push(main_ns, 1, [baseline + 10 * std] * 30)
    assert status == "flag"
    status, _ = push(main_ns, 1, [baseline] * 30, start=3000.0)
    assert status == "ok"


def test_tc38_window_keeps_only_the_last_thirty_frames(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    push(main_ns, 1, [baseline + 10 * std] * 40)
    assert len(main_ns["recent"][1]) == main_ns["WINDOW"]


def test_tc39_two_students_keep_independent_state(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    main_ns["head_status"](2, 0.9, 2000.0)
    status_one, dev_one = main_ns["head_status"](1, baseline + 5 * std, 2000.0)
    assert status_one == "ok"
    assert dev_one == pytest.approx(5.0)
    assert 2 not in main_ns["baseline"]
    assert main_ns["calib"][2] == [0.9]


def test_tc40_negative_deviation_counts_like_positive(main_ns):
    baseline, std = calibrate(main_ns, pid=1, value=0.2)
    offsets = [baseline - 10 * std] * 22 + [baseline] * 8
    status, _ = push(main_ns, 1, offsets)
    assert status == "flag"


# --------------------------------------------------------------------------- #
# Incident de-duplication  (app.py frame loop)                       TC-41..47
# --------------------------------------------------------------------------- #
COOLDOWN_SECONDS = 10.0


def should_log(now, last_event, key, cooldown=COOLDOWN_SECONDS):
    """Mirror of the rule app.py applies inline in its frame loop::

        for kind, who in events:
            key = (kind, who)
            if now - last_event.get(key, 0) > 10:
                last_event[key] = now
                ...
    """
    return now - last_event.get(key, 0) > cooldown


def log_incident(now, last_event, key):
    if should_log(now, last_event, key):
        last_event[key] = now
        return True
    return False


def test_tc41_first_incident_is_always_logged():
    last_event = {}
    assert log_incident(1000.0, last_event, ("HEAD", "Student ID1")) is True
    assert last_event[("HEAD", "Student ID1")] == 1000.0


def test_tc42_same_incident_inside_the_cooldown_is_skipped():
    last_event = {("HEAD", "Student ID1"): 1000.0}
    assert log_incident(1005.0, last_event, ("HEAD", "Student ID1")) is False
    assert last_event[("HEAD", "Student ID1")] == 1000.0


def test_tc43_same_incident_after_the_cooldown_is_logged_again():
    last_event = {("HEAD", "Student ID1"): 1000.0}
    assert log_incident(1010.5, last_event, ("HEAD", "Student ID1")) is True
    assert last_event[("HEAD", "Student ID1")] == 1010.5


def test_tc44_exactly_ten_seconds_still_counts_as_inside_the_cooldown():
    last_event = {("HEAD", "Student ID1"): 1000.0}
    assert log_incident(1010.0, last_event, ("HEAD", "Student ID1")) is False


def test_tc45_different_incidents_do_not_block_each_other():
    last_event = {}
    assert log_incident(1000.0, last_event, ("HEAD", "Student ID1")) is True
    assert log_incident(1000.0, last_event, ("PHONE", "Phone in room")) is True
    assert log_incident(1000.0, last_event, ("HEAD", "Student ID2")) is True


def test_tc46_one_students_head_flag_does_not_mute_anothers():
    last_event = {("HEAD", "Student ID1"): 1000.0}
    assert log_incident(1001.0, last_event, ("HEAD", "Student ID1")) is False
    assert log_incident(1001.0, last_event, ("HEAD", "Student ID2")) is True


def test_tc47_the_cooldown_rule_is_still_inline_in_app_source():
    source = APP_PY.read_text(encoding="utf-8")
    assert "now - last_event.get(key, 0) > 10" in source
    assert "last_event[key] = now" in source


# --------------------------------------------------------------------------- #
# The two copies of head_offset() must stay identical              TC-48
# --------------------------------------------------------------------------- #
def test_tc48_head_offset_identical_in_app_and_main(app, main_ns):
    kp = keypoints(12.5, 30.0, (0.0, 0.0), (8.0, 4.0))
    cf = np.array([0.8, 0.7, 0.6])
    assert app.head_offset(kp, cf) == pytest.approx(main_ns["head_offset"](kp, cf))
