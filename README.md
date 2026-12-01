# Python Video Face Anonymizer

A production-ready Python computer vision utility built with OpenCV that detects human faces frame-by-frame using Haar Cascades and anonymizes them using two distinct techniques: **dynamic image overlay** and **Gaussian/box blurring**.

## Key Engineering Features
* **Dual Anonymization Modes:**
  * `Face_replacing_technique.py` — Dynamically scales and overlays a custom image (`cat face.jpg`) onto each detected face region.
  * `Blurring-face-technique.py` — Isolates detected face regions via NumPy array slicing and applies spatial blurring (`cv2.blur`).
* **Dynamic Video Metadata:** Automatically extracts source frame rate (`FPS`), width, and height so output videos match the original playback speed and resolution without hardcoded values.
* **Environment-Agnostic Pathing:** Uses `pathlib` anchored to `__file__` so all input assets and output directories resolve reliably across operating systems.
* **Structured Observability & Fault Tolerance:** Implements dual-handler `logging` (terminal + `.log` files) and guard clauses to catch missing or corrupted media files gracefully.

## Project Structure
```text
python-video-face-anonymizer/
├── Face_replacing_technique.py   # Cat-face overlay anonymizer
├── Blurring-face-technique.py    # Facial blur anonymizer
├── faces.xml                     # OpenCV Haar Cascade face detection model
├── requirements.txt              # Project dependencies
├── .gitignore                    # Ignored media outputs and log files
└── README.md                     # Project documentation
```

## Setup & Usage

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/itsloni/python-video-face-anonymizer.git
   cd python-video-face-anonymizer
   pip install -r requirements.txt
   ```

2. **Add your input media** (`video-sample.mp4` and `cat face.jpg` for the overlay script, or `smile.mp4` for the blur script) into the root directory alongside `faces.xml`.

3. **Run either anonymization script:**
   ```bash
   # Option 1: Overlay faces with a custom image
   python Face_replacing_technique.py

   # Option 2: Blur detected faces
   python Blurring-face-technique.py
   ```
   Processed `.avi` videos will be saved automatically to `output_video/` and `blurr-output/`.
