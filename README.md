# AI Sign Language Detector

A webcam-based sign language project that detects hand landmarks with MediaPipe and builds text from recognized signs.

## Features
- Real-time webcam detection
- A-Z classifier structure
- Letter stability filtering
- Word and sentence builder
- Repeated-letter cooldown
- Space, delete and clear controls
- Optional text-to-speech
- FPS display

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

## Controls

- `SPACE` — add a space
- `BACKSPACE` — delete last character
- `C` — clear text
- `S` — speak text
- `ESC` — exit

## Important note

The included classifier is a rule-based baseline using MediaPipe hand landmarks. Full, reliable recognition of all 26 ASL alphabet signs—especially signs with subtle finger positions or motion such as J and Z—requires a trained machine-learning model and a labeled dataset. The code is organized so that `classify_letter()` can be replaced with such a model later.
