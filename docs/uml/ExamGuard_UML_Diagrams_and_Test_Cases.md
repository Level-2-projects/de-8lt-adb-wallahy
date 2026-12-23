---
title: "ExamGuard: UML Diagrams and Test Cases"
subtitle: "Automated proctoring assistant, repository de-8lt-adb-wallahy"
date: "23 December 2026"
---

# 1. What this document covers

ExamGuard is an exam monitoring system built with YOLOv8 pose estimation and a Streamlit dashboard. It watches a camera feed or a recorded video, tracks every student in the frame, learns each student's normal head position during a calibration window, and raises an incident when the head stays turned away or when a phone is detected in the exam area.

This document has two parts:

* **Section 3** holds five UML diagrams of the system as it is actually built: a use case diagram, a class and module diagram, an activity diagram, a sequence diagram and a state machine.
* **Section 4** holds 58 test cases, one row each, covering the four pieces of logic that carry the risk: `head_offset()`, `inside()`, `head_status()` and the incident de-duplication rule. The 48 cases marked **Auto** are implemented in `tests/test_examguard.py` and run with pytest. The 10 marked **Manual** are checked in the running app because they need a camera, a video file or the Streamlit page.

Everything here was read from the code at commit `ebeb479` of `app.py` and `main.py`. Nothing is designed on paper that the code does not do. Where the code does something questionable, the diagram or the test row says so.

## 1.1 The two files

| File | Role | What it contains |
| ---- | ------ | --------- |
| `app.py` | The Streamlit dashboard, and the version that is actually used in a session | Page layout, sidebar controls, the frame loop, `head_offset()`, `inside()`, `draw()`, `banner()`, `cards_html()`, `log_html()`, `header()`, and the incident de-duplication rule |
| `main.py` | A standalone OpenCV window with the same detection logic, no dashboard | Model loading, `head_offset()`, `head_status()`, and a plain `while True` capture loop |

The logic is written as functions, not classes. The class diagram in Figure 2 therefore shows two modules drawn as classes, with their real signatures and constants, plus the session state that `app.py` keeps in dictionaries.

## 1.2 The numbers that drive every decision

| Constant | Value | Where | What it does |
| ---- | ------ | ------ | --------- |
| `CALIB_SECONDS` | 30 s | `main.py` | How long a student is watched before their baseline is fixed |
| `calib_s` | 5 to 60 s, default 30 | `app.py` sidebar | The same value, made adjustable from the page |
| `MIN_SAMPLES` | 100 | both | Fewer valid readings than this and calibration restarts |
| `MIN_STD` | 0.05 | both | Floor for the standard deviation, so the threshold cannot become hyper-sensitive |
| `DEV_THRESH` | 3.0 | `main.py` (slider 1.0 to 8.0, default 3.0 in `app.py`) | A frame counts as a deviation at more than this many standard deviations |
| `WINDOW` | 30 frames | both | The sliding window a decision is made over |
| `RATIO` | 0.7 | both | Share of the window that must be deviating before a head flag is raised |
| cooldown | 10 s | `app.py` frame loop | Minimum gap between two logged incidents of the same kind and person |

# 2. How to read the diagrams

Each diagram answers one question, and each one is traceable to specific lines of code.

| Figure | Question it answers | Source in the code |
| ---- | ------ | --------- |
| 1. Use case | Who uses the system, and for what? | Sidebar controls and page branches in `app.py` |
| 2. Class and module | What are the parts, and what do they expose? | Function definitions and module constants in both files |
| 3. Activity | What happens, in what order, in one session? | The `while cap.isOpened()` loop in `app.py` |
| 4. Sequence | What is called, and in what order, inside one frame? | The body of that loop, call by call |
| 5. State machine | What states can one student's head tracking be in? | `head_status()` in `main.py` |

# 3. UML diagrams

## Figure 1. Use case diagram

![Figure 1. Use case diagram for ExamGuard.](ExamGuard_UseCase.png){width=9in}

Two actors only. The proctor or lecturer drives the session through the sidebar: choosing the source, setting the three detection sliders, entering proctor IDs, and optionally limiting detection to a student zone. The camera or video file is the second actor, because it is the thing that supplies the tracked people. Students are not actors: they have no account and no interface, which matches the roles table in `docs/requirements.md`.

The `include` and `extend` links follow the code. Tracking a student always runs calibration (UC7), and calibration is what makes head detection (UC8) meaningful. Logging an incident (UC10) extends both detection use cases rather than being called by them, because a detection only produces an incident when the window and the cooldown both allow it.

## Figure 2. Class and module diagram

![Figure 2. Class and module diagram.](ExamGuard_Class.png){width=9in}

The diagram is deliberately a module view, not an invented object model. `AppHelpers` lists the functions `app.py` really defines, with their real signatures, including the `float | None` return of `head_offset()` when a keypoint confidence is too low. `SessionState` lists the dictionaries and deques that `app.py` creates before the loop: `first_seen`, `baseline`, `std`, `calib`, `recent`, `phone_hist`, `log` and `last_event`.

`MainLoop` carries the same detection logic in a second copy, and one extra function: `head_status()`, which packages the calibration and monitoring decisions so the standalone runner can call them per frame. Because `head_offset()` exists twice, TC-48 asserts that the two copies still agree.

## Figure 3. Activity diagram

![Figure 3. Activity diagram of a monitored session.](ExamGuard_Activity.png){height=6in}

The session starts with configuration, and stops immediately at the IDLE branch if "Run monitoring" is off. With monitoring on, the loop runs one frame at a time: build the zone, track the people, decide per person, then check phones, then log events, then show the frame. Three details in this diagram are easy to miss when reading the code:

* The proctor check comes before anything else for a person. A proctor, or anyone whose box centre falls outside the zone, is drawn in grey and is also added to an `ignored` list, which the phone stage then uses to skip phones held by that person.
* A student who has not finished calibration cannot be flagged. Their first 30 seconds only collect readings, and if fewer than 100 valid readings arrive, the calibration restarts instead of producing a weak baseline.
* The phone decision is made on the room, not per person. `phone_hist` is a single 30 frame window, so any phone in the zone counts toward the same alert.

## Figure 4. Sequence diagram

![Figure 4. Sequence diagram for one frame.](ExamGuard_Sequence.png){height=6.2in}

This is the same loop as Figure 3, seen as calls. The pose model returns IDs, keypoints, confidences and boxes; `head_offset()` turns three keypoints into a single number; `head_status()` turns that number into `calib`, `ok` or `flag`. The incident log is only reached through the 10 second cooldown, and the snapshot is written to `flags/` only when the cooldown allows the incident through.

The nested `alt` blocks around the head logic are the two failure paths that matter: a low confidence keypoint produces `None` and no decision at all, and a missing offset after calibration leaves the window untouched rather than counting as a good frame.

## Figure 5. State machine for one student

![Figure 5. State diagram for head tracking of one student.](ExamGuard_HeadState.png){height=5.2in}

`head_status()` has exactly three outcomes, and this diagram shows how a student moves between them. Calibration ends in one of two ways: with enough samples it produces a baseline (the median) and a spread (the standard deviation, floored at 0.05), and without enough samples it throws the readings away and starts the timer again.

In monitoring, every frame with a valid offset updates the 30 frame window and the status is recomputed from the window, not from the last frame alone. A flag therefore needs 22 of the last 30 frames to deviate. It clears the same way, which is why the diagram shows a transition back from Flagged to OK.

# 4. Test cases

58 test cases in six groups. The `Auto` column gives the pytest function name, so a reader can jump from a row to the code that checks it.

## 4.1 `head_offset()` in `app.py` and `main.py`

`head_offset()` returns `(nose_x - midpoint_of_eyes_x) / distance_between_eyes`, and `None` when any of the three keypoint confidences is below 0.5. The division by eye distance is what makes the number comparable between a student near the camera and one at the back of the hall.

| ID | Test case | Input | Expected result | Auto |
| --- | -------- | ------ | ------ | -------- |
| TC-01 | Centred head gives a zero offset | Nose at x=5, eyes at x=0 and x=10, all confidences 0.9 | `0.0` | `test_tc01_head_offset_centred_head_is_zero` |
| TC-02 | Turning to the right gives a positive offset | Nose at x=15, same eyes | `1.0` | `test_tc02_head_offset_turn_to_the_right_is_positive` |
| TC-03 | Turning to the left gives a negative offset | Nose at x=-5, same eyes | `-1.0` | `test_tc03_head_offset_turn_to_the_left_is_negative` |
| TC-04 | A low confidence keypoint returns no reading | Confidences 0.9, 0.49, 0.9 | `None` | `test_tc04_head_offset_low_confidence_returns_none` |
| TC-05 | Confidence exactly at the 0.5 threshold is accepted | Confidences 0.5, 0.5, 0.5 | `1.0`, not `None` | `test_tc05_head_offset_confidence_exactly_at_threshold_is_accepted` |
| TC-06 | Any one bad keypoint is enough to return no reading | Each of the three confidences set to 0.1 in turn | `None` in all three cases | `test_tc06_head_offset_one_bad_keypoint_is_enough_to_return_none` |
| TC-07 | Vertical nose position is ignored | Nose y=5, then nose y=500 | `0.0` both times | `test_tc07_head_offset_ignores_vertical_nose_position` |
| TC-08 | The offset does not depend on image scale | Eyes 5 px apart, then 50 px apart, nose proportionally placed | `1.0` both times | `test_tc08_head_offset_is_scale_invariant` |
| TC-09 | Degenerate keypoints do not crash | Both eyes at the same point | Finite value, no `ZeroDivisionError` | `test_tc09_head_offset_zero_eye_distance_stays_finite` |
| TC-10 | The result is a plain Python float | Normal keypoints | `type(offset) is float` | `test_tc10_head_offset_returns_a_python_float` |
| TC-48 | The two copies of the function agree | The same keypoints and confidences through `app.py` and `main.py` | Identical result | `test_tc48_head_offset_identical_in_app_and_main` |

## 4.2 `inside()` in `app.py`

`inside(b, z)` answers one question: is the centre of a bounding box inside the zone rectangle? It uses the centre, not the corners, so a student half out of the zone is still counted if their body centre is in it.

| ID | Test case | Input | Expected result | Auto |
| --- | -------- | ------ | ------ | -------- |
| TC-11 | Box centre inside the zone | Box centre (20, 20), zone 0 to 100 | `True` | `test_tc11_inside_box_centre_inside_zone` |
| TC-12 | Box centre exactly on the zone border | Centre x = 0, then centre x = 100 | `True` both times, the comparison is inclusive | `test_tc12_inside_box_centre_on_zone_border_counts_as_inside` |
| TC-13 | Box centre outside the zone | Centre x = 120 | `False` | `test_tc13_inside_box_centre_outside_zone` |
| TC-14 | The centre decides, not the corners | Box 0 to 10 in a zone 4 to 6 | `True`, all four corners are outside | `test_tc14_inside_uses_the_centre_not_the_corners` |
| TC-15 | A zone built from slider percentages | Zone (12.5, 20.0, 87.5, 95.5) | Inside and outside boxes both decided correctly | `test_tc15_inside_accepts_a_zone_of_floats` |
| TC-16 | The whole frame as a zone | Zone 0 to 1920 by 0 to 1080 | Every box inside | `test_tc16_inside_whole_frame_zone_contains_every_box` |
| TC-17 | A box straddling the zone edge | Centre x = 110, then centre x = 80, zone ending at 100 | `False`, then `True` | `test_tc17_inside_box_straddling_the_zone_edge` |

## 4.3 `head_status()` calibration stage in `main.py`

`head_status(pid, off, now)` returns `("calib", None)` until the student has a baseline, then `("ok" | "flag", dev)`. These cases pin the calibration half.

| ID | Test case | Input | Expected result | Auto |
| --- | -------- | ------ | ------ | -------- |
| TC-18 | First call starts calibration | One offset at t=500 | `("calib", None)`, `first_seen[7] = 500` | `test_tc18_first_call_returns_calib_and_records_first_seen` |
| TC-19 | Calibration never reports a deviation | Five calls inside the window | `("calib", None)` every time | `test_tc19_calibration_never_reports_a_deviation` |
| TC-20 | Calibration keeps the offsets it is given | Offsets 0.2 then 0.4 | `calib[1] == [0.2, 0.4]` | `test_tc20_calibration_collects_the_offsets_it_is_given` |
| TC-21 | A missing offset is not collected | `None`, then 0.2 | `calib[1] == [0.2]` | `test_tc21_calibration_skips_missing_offsets` |
| TC-22 | The baseline is ready after `CALIB_SECONDS` | 100 readings of 0.4, then a call at t+30 | `baseline[3] == 0.4` | `test_tc22_baseline_is_ready_after_calib_seconds` |
| TC-23 | The baseline is the median, not the mean | 98 readings of 0.0, two outliers of 10.0 and 20.0 | `baseline[9] == 0.0` | `test_tc23_baseline_is_the_median_not_the_mean` |
| TC-24 | The spread never drops below `MIN_STD` | 100 identical readings | `std[4] == 0.05` | `test_tc24_std_never_drops_below_min_std` |
| TC-25 | A wider measured spread is used instead of the floor | Alternating 0.0 and 0.4 | `std[5]` about 0.2, above the floor | `test_tc25_std_uses_the_measured_spread_when_it_is_larger` |
| TC-26 | Too few readings restart the calibration | 10 readings, then a call at t+30 | No baseline, `calib[6]` emptied, timer reset | `test_tc26_too_few_samples_restarts_the_calibration` |
| TC-27 | Calibration does not end before `CALIB_SECONDS` | 200 readings spread over 20 s | Still `"calib"`, no baseline | `test_tc27_calibration_continues_until_calib_seconds_have_passed` |

## 4.4 `head_status()` monitoring stage in `main.py`

After calibration, each frame appends `abs(dev) > DEV_THRESH` to a 30 frame window, and a flag needs the window full and more than 70 percent of it deviating. These cases pin that rule, including its two strict comparisons.

| ID | Test case | Input | Expected result | Auto |
| --- | -------- | ------ | ------ | -------- |
| TC-28 | A missing offset after calibration is not a deviation | `None` after calibration | `("ok", None)`, window untouched | `test_tc28_missing_offset_after_calibration_reports_ok` |
| TC-29 | The deviation is measured in standard deviations | Offset = baseline + 3 std | `dev == 3.0`, status `ok` | `test_tc29_deviation_is_measured_in_units_of_std` |
| TC-30 | A small deviation enters the window as False | Offset = baseline + 0.5 std | Window `[False]` | `test_tc30_small_deviation_does_not_enter_the_window` |
| TC-31 | A large deviation enters the window as True | Offset = baseline + 4 std | Window `[True]` | `test_tc31_large_deviation_enters_the_window_as_true` |
| TC-32 | One bad frame does not raise a flag | A single offset at baseline + 10 std | `"ok"` | `test_tc32_a_single_bad_frame_is_not_flagged` |
| TC-33 | A window that is not full cannot flag | 29 deviating frames | Window length 29, status `ok` | `test_tc33_window_not_yet_full_is_not_flagged` |
| TC-34 | A share equal to 70 percent is not enough | 21 deviating frames and 9 normal ones | `ok`, the comparison is strict | `test_tc34_share_equal_to_ratio_is_not_flagged` |
| TC-35 | A share above 70 percent raises the flag | 22 deviating frames and 8 normal ones | `flag` | `test_tc35_share_above_ratio_is_flagged` |
| TC-36 | The flag reports the current deviation | 30 frames at baseline + 10 std | `("flag", 10.0)` | `test_tc36_flag_reports_the_current_deviation` |
| TC-37 | The flag clears when the window recovers | 30 bad frames, then 30 normal ones | `flag`, then `ok` | `test_tc37_flag_clears_when_the_window_rolls_back_to_ok` |
| TC-38 | The window keeps only the last 30 frames | 40 deviating frames | Window length 30 | `test_tc38_window_keeps_only_the_last_thirty_frames` |
| TC-39 | Two students keep separate state | Student 2 appears while student 1 is monitored | Student 2 calibrates, student 1 keeps its own baseline | `test_tc39_two_students_keep_independent_state` |
| TC-40 | A deviation to the left counts the same as one to the right | 22 frames at baseline minus 10 std | `flag` | `test_tc40_negative_deviation_counts_like_positive` |

## 4.5 Incident de-duplication in `app.py`

The rule is four lines inside the frame loop: `key = (kind, who)`, then `if now - last_event.get(key, 0) > 10`. It is not a function, so the tests call a small mirror of the rule (`should_log()` in the test file) and one further test asserts that the exact expression is still present in `app.py`, so the mirror cannot silently drift away from the code.

| ID | Test case | Input | Expected result | Auto |
| --- | -------- | ------ | ------ | -------- |
| TC-41 | The first incident of a session is logged | Empty `last_event` | Logged, timestamp stored | `test_tc41_first_incident_is_always_logged` |
| TC-42 | A repeat inside the cooldown is skipped | Same key 5 s later | Not logged, timestamp unchanged | `test_tc42_same_incident_inside_the_cooldown_is_skipped` |
| TC-43 | A repeat after the cooldown is logged again | Same key 10.5 s later | Logged, timestamp updated | `test_tc43_same_incident_after_the_cooldown_is_logged_again` |
| TC-44 | Exactly 10 s still counts as inside the cooldown | Same key 10.0 s later | Not logged, the comparison is strict | `test_tc44_exactly_ten_seconds_still_counts_as_inside_the_cooldown` |
| TC-45 | Different kinds of incident do not block each other | Head flag, phone alert, second student, all at the same instant | All three logged | `test_tc45_different_incidents_do_not_block_each_other` |
| TC-46 | One student's head flag does not mute another's | Student 1 flagged, student 2 flagged 1 s later | Student 2 logged | `test_tc46_one_students_head_flag_does_not_mute_anothers` |
| TC-47 | The rule is still written the same way in the code | Read `app.py` | The cooldown expression is present | `test_tc47_the_cooldown_rule_is_still_inline_in_app_source` |

## 4.6 Manual and integration cases

These need the running app, a camera or a video file, so they are not in the pytest suite. Run them once per release.

| ID | Test case | Steps | Expected result |
| ---- | ------ | ------ | --------- |
| TC-49 | The page opens in the idle state | Start the app, do not touch the toggle | IDLE pill, zeroed metric cards, "Monitoring is off" panel, empty incident panel |
| TC-50 | Video file source needs a file | Choose "Video file", toggle Run monitoring without uploading | A warning "Upload a video first." and no camera access |
| TC-51 | A registered proctor is left out | Enter a tracking ID shown on screen into Proctor IDs | That person is drawn grey with a PROCTOR label, is not counted in Students tracked, and their phone is ignored |
| TC-52 | The student zone limits detection | Enable "Limit to student zone" and shrink the sliders | Only boxes whose centre is inside the drawn rectangle are tracked, counted or checked for phones |
| TC-53 | The calibration countdown is visible | Start a session with a student in frame | Amber box with "calibrating Ns", counting down from the slider value, then teal |
| TC-54 | An incident saves a snapshot | Trigger a head flag or a phone alert | A JPEG appears in `flags/` named with the time, the kind and the person, and the same entry appears at the top of the panel |
| TC-55 | The incident panel shows the newest first and stops at 12 | Trigger more than 12 incidents | The 12 most recent entries, newest at the top |
| TC-56 | The metric cards refresh every 8 frames | Run a session | Students, head flags, phone alerts and FPS update about every 8 frames, not every frame |
| TC-57 | An empty log reads clearly | Open the app before any incident | "No incidents yet" instead of an empty panel |
| TC-58 | Repeated phone alerts are rate limited | Keep a phone in view for a minute | One "PHONE DETECTED" banner per 10 s at most, matching TC-41 to TC-44 in the running app |

# 5. Running the tests

The suite needs Python 3.10 or newer, NumPy and pytest. It does not need Streamlit, OpenCV or the YOLO models, because it never starts a page, a camera or a model.

```
pip install pytest numpy
python -m pytest tests/ -v
```

Result on 23 December 2026 at commit `ebeb479` plus this suite: **48 passed**.

Two details of how the suite loads the code are worth knowing, because both files run code at import time:

* `app.py` renders its page as soon as it is imported. The test file patches `streamlit.stop()` and executes the module, which ends it at the "Monitoring is off" branch after the helper functions are defined and before any model is loaded. Streamlit, OpenCV and ultralytics are replaced with inert stubs when they are not installed, so the suite runs on a bare machine.
* `main.py` opens a camera and enters its capture loop as soon as it is imported. The test file parses it with `ast` and compiles only its constants, its state dictionaries and the two functions, so the loop is never run.

# 6. What these tests do not cover

Being explicit about the gaps matters more than the count.

* The YOLO models themselves. Every case works on synthetic keypoints, so the tests say nothing about detection accuracy on a real exam hall.
* The frame loop as a whole. There is no test that drives a video file through `app.py` and checks the rendered page; those paths are the manual cases in 4.6.
* The de-duplication rule is tested through a mirror, not by calling the code, because it is written inline rather than as a function. TC-47 guards the mirror, but the clean fix is to lift those four lines into a function in a later version.
* Threading and the Streamlit rerun model. The page re-renders placeholders inside the loop, which behaves differently under a real `streamlit run` than in a test process.
* Evidence retention and access control. Snapshots are written to `flags/` with no expiry and no permission check, which is where US-12 in `docs/requirements.md` is not yet met.
