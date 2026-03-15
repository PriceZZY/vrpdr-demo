# VRPDR - Vehicle Registration Plate Detection & Recognition

Real-time license plate detection and OCR recognition with GPU acceleration.

## Tech Stack

- **Detection**: YOLOv8 with a license-plate-specific model (GPU accelerated)
- **OCR**: PARSeq (SOTA scene text recognition)
- **Frontend**: Flask web app with chat-style interface
- **Multi-frame voting**: Filters OCR noise by keeping only plates seen 3+ times

## Performance

- YOLO inference: ~4.3ms/frame on RTX 4080
- Supports image and video input
- Real-time progress bar for video processing

## Setup
```bash
# Create virtual environment
python3 -m venv vrpdr-env
source vrpdr-env/bin/activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics easyocr flask opencv-python pillow
pip install pytorch_lightning timm nltk

# Download license plate detection model
python3 -c "
import requests
url = 'https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8/raw/main/license_plate_detector.pt'
r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, allow_redirects=True)
with open('license_plate_detector.pt', 'wb') as f:
    f.write(r.content)
print('Downloaded')
"

# PARSeq OCR model downloads automatically on first run
```

## Usage

### Web Interface
```bash
python web_app.py
# Open http://localhost:8080
```

### Command Line - Video
```bash
python parseq_demo.py input_video.mp4 output_video.mp4
```

## How It Works

1. **YOLOv8** detects license plate regions in each frame
2. **PARSeq** reads the text on each detected plate
3. For video: **multi-frame voting** keeps only plates seen 3+ times to filter noise
4. Results are displayed with bounding boxes and recognized text

## Files

| File | Description |
|------|-------------|
| `web_app.py` | Main application - web frontend + backend |
| `parseq_demo.py` | Command line video processing with PARSeq |
| `video_demo.py` | Command line video processing with EasyOCR |
| `fast_demo.py` | Video processing with fast-alpr |
| `process_gif.py` | GIF frame-by-frame processing |
| `src/` | Original project code (YOLOv3 + Attention-OCR) |

## Known Limitations

- OCR accuracy depends heavily on video resolution and plate visibility
- Model trained primarily on common plate formats; rare formats may not be detected
- PARSeq is a general scene text recognizer, not plate-specific

## Acknowledgments

- Original project: [andreybicalho/vrpdr](https://github.com/andreybicalho/vrpdr)
- License plate detection model: [Muhammad-Zeerak-Khan](https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8)
- PARSeq OCR: [baudm/parseq](https://github.com/baudm/parseq)
- YOLOv8: [Ultralytics](https://github.com/ultralytics/ultralytics)