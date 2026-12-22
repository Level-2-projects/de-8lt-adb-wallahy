# Requirements — ExamGuard (Exam Monitoring System)

ExamGuard is an automated proctoring assistant for exam halls. It reads a camera feed or a recorded video, tracks each student with a YOLO pose model, learns that student's normal head position during a calibration window, and raises an incident when the head stays turned away or when a phone is detected in the exam area. Incidents appear on a live Streamlit dashboard and a snapshot of each one is saved as evidence. The code in this repository (`app.py` for the dashboard, `main.py` for the standalone OpenCV loop) is the source of this document.

Issue links: user stories are #5–#16, non-functional requirements are #1–#4.

## 1. Roles

| Role | Who | What they do with the system |
| --- | --- | --- |
| Exam Invigilator (proctor) | The person supervising the hall during the exam | Chooses the camera or video source, starts and watches the session, reads the live alerts and the incidents panel, and reacts in the hall. Main user of the app. |
| Exam Coordinator | Course instructor or exam committee member | Sets up the session before the exam (student zone, sensitivity, proctor IDs), then reviews the incidents and the saved evidence afterwards. |
| System Administrator | The person who owns the machine and the deployment | Installs Python, Streamlit and the two YOLO models, checks the reference device performance, manages accounts and roles, and controls how long evidence is kept. |
| Student (exam candidate) | The person taking the exam | Not a user of the app. They are the monitored party: they have no account, no screen, and no access to the incidents or the evidence. |

## 2. User stories

| ID | User story | Priority | Issue |
| --- | --- | --- | --- |
| US-01 | As an exam invigilator, I want to start a monitoring session by choosing a camera or a video file and switching monitoring on, so that I can begin supervising an exam in under a minute without touching any code. | Must | [#5](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/5) |
| US-02 | As an exam invigilator, I want a live view that draws every student with an ID and keeps up with the room, so that I can see who is being monitored and spot anything unusual at a glance. | Must | [#6](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/6) |
| US-03 | As an exam invigilator, I want the app to warn me when the camera disconnects and keep trying to reconnect, so that monitoring does not stop silently in the middle of an exam. | Should | [#7](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/7) |
| US-04 | As an exam invigilator, I want the app to flag a student whose head stays turned away from their own baseline, so that I can check repeated looking away without watching every student all the time. | Must | [#8](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/8) |
| US-05 | As an exam invigilator, I want the app to flag a phone detected in the exam area, so that I can intervene before it is used, without scanning the room myself. | Must | [#9](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/9) |
| US-06 | As an exam invigilator, I want every student to be calibrated automatically at the start of the session, so that flags are based on their own normal head position and not on the seat they sit in. | Must | [#10](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/10) |
| US-07 | As an exam invigilator, I want to enter the proctors' tracking IDs so they are left out of monitoring, so that invigilators walking around the room do not create false alerts. | Should | [#11](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/11) |
| US-08 | As an exam coordinator, I want to limit detection to a rectangle that covers the students' area, so that people outside the exam area are not monitored. | Could | [#12](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/12) |
| US-09 | As an exam invigilator, I want status colours and error messages I can read at a glance, so that I react to the right thing and can fix a problem without guessing. | Should | [#13](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/13) |
| US-10 | As an exam coordinator, I want a snapshot saved for every incident, so that I have evidence to review after the exam instead of relying on memory. | Must | [#14](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/14) |
| US-11 | As an exam invigilator, I want a running list of incidents with time, type and who, so that I can see what happened during the session without rewinding the video. | Must | [#15](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/15) |
| US-12 | As an exam coordinator, I want only authorised roles to open the saved evidence, so that students' images are not seen by people who have no reason to see them. | Should | [#16](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/16) |

Priority follows MoSCoW: **Must** for the MVP, **Should** for the next increment, **Could** for a later refinement.

## 3. Acceptance criteria for the top five

The top five are US-01, US-02, US-04, US-05 and US-10: together they cover the loop the system exists for — start a session, see the room, flag a turned head, flag a phone, keep the evidence. Each one has a happy path and a failure path.

### US-01 — Start a monitoring session

```gherkin
Feature: Start a monitoring session

  Scenario: Start with the laptop camera
    Given the app is open and no session is running
    When I choose "Webcam" as the source and switch "Run monitoring" on
    Then the live view opens and shows the "LIVE" pill
    And the cards for students tracked, head flags, phone alerts and FPS are visible

  Scenario: Start with a recorded video
    Given the app is open and no session is running
    When I choose "Video file", upload "exam_sample.mp4" and switch monitoring on
    Then the video plays with the same boxes and alerts as the camera
    And no camera is needed

  Scenario: Failure - monitoring does not start without a video file
    Given I choose "Video file" as the source
    When I switch "Run monitoring" on without uploading a file
    Then the app shows "Upload a video first."
    And no session starts and no incident is logged
```

### US-02 — Live view with every student tracked

```gherkin
Feature: Live annotated monitoring view

  Scenario: Track the students in frame
    Given monitoring is running with 12 students in the exam area
    When the pose model processes a frame
    Then each student is drawn with a box and an "ID<number>" label
    And the "Students tracked" card shows 12
    And processing stays at or above 10 FPS

  Scenario: Failure - an empty frame does not stop the session
    Given monitoring is running
    When a frame contains no detectable person
    Then the "Students tracked" card shows 0
    And the app keeps running and raises no head flag
```

### US-04 — Flag sustained head turns

```gherkin
Feature: Head turn flag

  Scenario: A sustained head turn is flagged
    Given student ID7 has finished calibration and their baseline is saved
    When their head offset stays more than 3 standard deviations from the baseline in more than 70% of the last 30 frames
    Then their box turns red
    And a "HEAD" incident appears in the incidents panel with the time and "Student ID7"

  Scenario: Failure - a short head turn is not flagged
    Given student ID7 is calibrated
    When they turn their head for 10 frames and then look back
    Then no HEAD incident is logged
    And their box stays in the OK colour
```

### US-05 — Flag phone use in the exam room

```gherkin
Feature: Phone detection

  Scenario: A phone in the exam area is flagged
    Given monitoring is running with phone confidence 0.4
    When a phone is detected inside the student zone in more than 70% of the last 30 frames
    Then a red "PHONE DETECTED" banner shows on the frame
    And a "PHONE" incident is logged with the time

  Scenario: Failure - a phone that appears briefly is not flagged
    Given monitoring is running
    When a phone is detected in only 5 of the last 30 frames
    Then no PHONE incident is logged
    And no banner is shown
```

### US-10 — Save a snapshot for every incident

```gherkin
Feature: Evidence snapshot per incident

  Scenario: A snapshot is saved with the incident
    Given a HEAD or PHONE incident is raised
    When the incident is recorded
    Then a JPEG of that frame is saved in the flags folder
    And its name carries the time, the kind and the student ID

  Scenario: Failure - no duplicate snapshot inside the cooldown
    Given a HEAD incident was just recorded for student ID7
    When the same condition is still true 4 seconds later
    Then no second snapshot is saved and no second row is added
    And a new incident can be recorded after 10 seconds
```

Every other user story has its own acceptance criteria in its issue.

## 4. Non-functional requirements

| ID | Requirement | Key measurable target | Priority | Issue |
| --- | --- | --- | --- | --- |
| NFR-01 | Performance: alerts must arrive fast enough for the invigilator to act | ≥ 10 FPS with both models on the reference device (30 students in frame), alert shown ≤ 1 second after the triggering frame, RAM ≤ 4 GB over a two-hour session | Must | [#1](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/1) |
| NFR-02 | Security: exam video and evidence images must not leak | Evidence stored on the local device only, zero external network calls during a session, sign-in for the incidents screen, role separation between invigilator and coordinator, evidence deleted after 30 days | Should | [#2](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/2) |
| NFR-03 | Usability: a new invigilator can run a session without training | Start a session in ≤ 3 clicks and ≤ 30 seconds, 4 of 5 first-time users succeed unaided, colour-coded and readable alerts, error messages that name the fix | Should | [#3](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/3) |
| NFR-04 | Availability: the session survives the exam | ≥ 99% availability over a 3-hour exam (≤ 1.8 minutes of downtime), camera reconnect retried every 5 seconds for 60 seconds, recovery within 60 seconds without losing evidence already saved | Must | [#4](https://github.com/Level-2-projects/de-8lt-adb-wallahy/issues/4) |

The measurement method for each NFR is written in its issue.

## 5. MVP scope

**In the MVP (Must):** US-01, US-02, US-04, US-05, US-06, US-10, US-11, with NFR-01 and NFR-04.

**Why:** the system has one job — watch the hall, flag the two behaviours the exam rules care about (a head turned away for a sustained time, and a phone in the room), and keep proof of each flag. US-06 (calibration) is inside the MVP because the head flag is meaningless without each student's own baseline: without it the app would flag whoever sits at an angle. US-11 is inside the MVP because an alert the invigilator cannot read back in order is not usable during a live exam. Everything else can be added without changing that core loop.

**Next increment (Should):** US-03 (camera disconnect handling), US-07 (proctor exclusion), US-09 (readable alerts and clear errors), US-12 (role-based access to evidence), with NFR-02 and NFR-03. These make the MVP safe to run in a real hall, but the MVP can be demonstrated without them.

**Later (Could):** US-08 (student zone limit) — a refinement for halls where the camera also sees people who are not sitting the exam.

**Out of scope for this release:** face recognition or identifying a student by name, multi-camera halls, remote or cloud viewing, recording and exporting the full video, automatic sanctions, exam scheduling, a mobile app.

**Assumptions** (correct these if they are wrong):

1. One camera covers the hall, and every student's face is visible to it for the whole exam.
2. The exam is held on one machine that the invigilator controls, with the models already installed, and the session runs offline.
3. The invigilator, the exam coordinator and the system administrator are three different people.
4. Evidence is reviewed after the exam by the coordinator, not live by the invigilator, which is why US-12 splits their access.
5. A flag is a signal for a human to check, never an automatic accusation.
