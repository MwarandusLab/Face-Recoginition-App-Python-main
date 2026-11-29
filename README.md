# Face Recognition App (Python)

A Python **face-recognition attendance / security system**. It detects and recognises faces from a webcam feed against a set of known reference images, labels them live, and logs recognised people to an attendance CSV.

---

## What it does

- Builds face encodings from reference photos in `ImagesAttendance/`.
- Reads the webcam, detects faces, and matches each against the known encodings (`face_recognition` + OpenCV).
- Draws name labels/boxes on the live video and **logs recognised people to `attendance.csv`** with timestamps.

## Tech stack

| | |
|---|---|
| Language | Python |
| Libraries | `face_recognition` (dlib), OpenCV (`cv2`), NumPy |
| Output | Annotated video + `attendance.csv` |

## Project structure

```
FaceRecognition_Security_System/
  FaceRecProject.py   Main app: load encodings, recognise, log attendance
  Basics.py           Minimal face-recognition walkthrough
  ImagesAttendance/   Known reference faces
  ImagesBasic/        Sample images for Basics.py
  attendance.csv      Recognition log
  requirements.txt    Python dependencies
```

## Getting started

1. `pip install -r FaceRecognition_Security_System/requirements.txt` (installing `dlib`/`face_recognition` may need build tools).
2. Add reference photos (named per person) to `ImagesAttendance/`.
3. Run `FaceRecProject.py` and allow webcam access.

## Notes

- `face_recognition` depends on `dlib`; on Windows a prebuilt wheel or CMake + a C++ toolchain is usually needed.

---

© MwarandusLab. All rights reserved.
