# ExamGuard

An automated proctoring assistant for exam halls. It reads a webcam or a recorded video, tracks every student with a YOLO pose model, learns each student's normal head position during a calibration window, and raises an incident when a head stays turned away or when a phone appears in the exam area. Incidents show up on a live Streamlit dashboard and each one is saved as a snapshot.

## What it does

- Tracks people with persistent IDs and draws them on the frame.
- Calibrates each student for the first 30 seconds (adjustable), then measures head turn as a deviation from that student's own baseline, in units of their own standard deviation.
- Flags a head turn only when more than 70 percent of a 30 frame window deviates, so a single glance away is not an incident.
- Flags a phone when more than 70 percent of a 30 frame window contains one, inside the student zone.
- Keeps proctors and anyone outside the zone out of the count and out of the phone check.
- Logs each incident with time, type and person, saves a JPEG snapshot in `flags/`, and rate limits repeats of the same incident to one per 10 seconds.

## Repository layout

| Path | What it is |
| --- | --- |
| `app.py` | The Streamlit dashboard and the frame loop that is used in a real session |
| `main.py` | A standalone OpenCV window with the same detection logic and no dashboard |
| `models/best.pt` | YOLO model for phone detection |
| `yolo11n-pose.pt` | YOLO pose model for people and keypoints |
| `streamlit/config.toml` | Streamlit theme settings |
| `docs/requirements.md` | Requirements: roles, user stories, acceptance criteria |
| `docs/uml/` | UML diagrams, the design document, and the PlantUML sources |
| `tests/` | pytest suite for the detection logic |

## Run it

```
pip install streamlit opencv-python ultralytics numpy
streamlit run app.py
```

Pick a source in the sidebar, adjust the calibration time, the head turn threshold and the phone confidence, enter the tracking IDs of any proctors on screen, then switch on **Run monitoring**.

`python main.py` runs the same detection without the dashboard, in a plain OpenCV window. Press `q` to quit.

## Documentation

- [docs/requirements.md](docs/requirements.md): roles, user stories US-01 to US-12, and acceptance criteria.
- [docs/uml/](docs/uml/): five UML diagrams (use case, class and module, activity, sequence, state machine) with their PlantUML sources, plus [ExamGuard_UML_Diagrams_and_Test_Cases.pdf](docs/uml/ExamGuard_UML_Diagrams_and_Test_Cases.pdf) and the same document as [DOCX](docs/uml/ExamGuard_UML_Diagrams_and_Test_Cases.docx). That document also holds 58 test cases: 48 automated and 10 manual.

## Tests

```
pip install pytest numpy
python -m pytest tests/ -v
```

48 tests, covering `head_offset()`, `inside()`, `head_status()` and the incident de-duplication rule. The suite needs only Python, NumPy and pytest: it loads `app.py` and `main.py` without starting the Streamlit page, the camera or the models. See [docs/uml/](docs/uml/) for the full test case table.
