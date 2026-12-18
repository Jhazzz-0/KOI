# KOI — Interactive Pond

KOI is a Python desktop installation that turns a webcam and simple hand gestures into an interactive koi pond. Switch between a live camera-based particle experience and a calm, animated pond simulation.

## Screenshots

<p align="center">
  <img src="assets/screenshots/1.png" width="49%" alt="Particle koi forming over the mirrored camera view as a hand traces a circle" />
  <img src="assets/screenshots/2.png" width="49%" alt="Illustrated koi swimming through the light-blue POND palette" />
</p>

<p align="center"><em>AR mode, left; POND mode, right.</em></p>

<p align="center">
  <img src="assets/screenshots/koi-formation.gif" width="82%" alt="Animated preview of a koi forming from particles" />
</p>

<p align="center"><em>Particle formation preview, rendered on a static background without a webcam. GitHub plays the GIF inline.</em></p>

## Modes

| Mode | What it does |
| --- | --- |
| **AR** | Draws a mirrored webcam feed inside the Pygame window and overlays particle koi in 2D screen space. Draw a circle with one extended index finger to create a koi at the gesture center. Once formed, it circles the tracked index fingertip while the finger remains extended, then returns to free swimming. |
| **POND** | Shows a school of illustrated koi swimming through procedural water with subtle waves and ripples. Fish respond to the tracked palm position or to a mouse drag. The water has dark and light palettes. |

Press **A** to switch modes. KOI starts in AR.

## Features

- Tracks one hand with MediaPipe and OpenCV.
- Recognizes a circular stroke while the index finger is extended.
- Forms the koi from animated particles; the particle koi has a deforming body, fins, tail, and color markings.
- Simulates continuous swimming, turns, spacing, and gentle attraction to the hand.
- Shares one webcam capture between hand tracking and the in-window camera view.
- Provides a no-camera path for trying the particle animation and mouse interaction.

## Install on Ubuntu

From the repository root, install the system packages and create a virtual environment:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip libgl1 libglib2.0-0

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The MediaPipe hand landmarker task is included at <code>models/hand_landmarker.task</code>; live hand tracking does not download it at launch.

## Run

Start KOI from the repository root with the virtual environment active:

```bash
python main.py
```

The application opens in AR and tries camera index 0. Useful options:

```bash
python main.py --no-camera
python main.py --camera 1
python main.py --fullscreen
```

The preview commands render files locally and exit without opening a camera:

```bash
python main.py --preview
python main.py --preview-ar
```

They write their still images and GIFs to <code>captures/</code>, which is ignored by Git. Select and copy only the assets intended for publication into <code>assets/screenshots/</code>.

## Controls

| Input | Action |
| --- | --- |
| Draw a circle with the index finger extended | Create a koi in AR |
| **F** | Create a test koi in AR |
| **A** | Switch between AR and POND |
| **H** | Show or hide the HUD |
| Left click and drag | Move the invisible attraction point in POND |
| **+** or **=** / **-** | Add or remove a fish in POND (the school stays between 6 and 20) |
| **B** | Switch the POND water palette |
| **G** | Show or hide the gesture trail in POND |
| **F11** | Toggle fullscreen |
| **Esc** or **Q** | Quit |

## Technologies

| Technology | Use in KOI |
| --- | --- |
| Python | Application and simulation code |
| Pygame CE 2.5.8 | Window, rendering, input, and animation loop |
| MediaPipe 1.2.3 | Hand Landmarker task and hand landmarks |
| OpenCV contrib 4.13.0.92 | Webcam capture, mirroring, and frame conversion |
| Pillow >=10.0 | Exporting local PNG and GIF previews |
| NumPy | Declared camera/vision dependency |

These package versions come from <code>requirements.txt</code>. The repository does not specify a Python version.

## Project structure

```text
.
├── main.py
├── requirements.txt
├── koi/
│   ├── app.py             # Pygame window, modes, controls, and camera display
│   ├── fish.py            # Koi geometry, patterns, and swimming
│   ├── gestures.py        # Index-finger and circular-stroke detection
│   ├── hand_tracker.py    # MediaPipe hand tracking and OpenCV camera input
│   ├── particle_koi.py    # Particle formation and AR koi animation
│   ├── pond.py            # POND fish movement and attraction
│   └── water.py           # Water palettes, reflections, and ripples
├── models/
│   └── hand_landmarker.task
├── assets/
│   └── screenshots/       # Curated public screenshots and the formation GIF
├── captures/              # Local preview output; ignored by Git
└── tests/                 # Unit and interaction-flow tests
```

## Known limitations

- Live hand tracking requires an accessible webcam. Camera index 0 is used by default, and the tracker processes one hand.
- AR is a 2D overlay on the camera image; it does not estimate depth or track objects in world space.
- Without a usable camera, AR shows a static background. Use **F** to create a test koi; POND supports mouse interaction.
- AR supports up to 10 particle koi. POND supports 6–20 illustrated fish.
- The included <code>models/hand_landmarker.task</code> file is about 7.5 MiB. The repository has no visible top-level license or model attribution record; verify the applicable terms before distributing the application and model.
