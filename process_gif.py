"""
Vehicle Registration Plate Detection and Recognition
- GIF frame-by-frame processing
- Uses the original YOLO (trained on license plates) + Attention-OCR
"""

import cv2
import numpy as np
import torch
import time
import sys
import os
from PIL import Image

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from yolo import Yolo
from ocr import OCR


def process_gif(gif_path, output_path, confidence=0.4):
    """
    Process a GIF file frame by frame.
    Each frame: YOLO detects license plates -> OCR reads plate text -> draw results -> save to new GIF.
    """

    base_dir = os.path.dirname(__file__)

    # Load the plate-specific YOLO model (trained on Brazilian plates)
    print("Loading plate detection model...")
    yolo = Yolo(
        img_width=1056, img_height=576,
        confidence_threshold=confidence,
        non_max_supress_theshold=0.4,
        classes_filename=os.path.join(base_dir, 'config', 'classes.names'),
        model_architecture_filename=os.path.join(base_dir, 'config', 'yolov3_license_plates.cfg'),
        model_weights_filename=os.path.join(base_dir, 'config', 'yolov3_license_plates_last.weights'),
        output_directory=os.path.join(base_dir, 'debug/'),
        output_image=False
    )

    # Load OCR model
    print("Loading OCR model...")
    ocr = OCR(
        model_filename=os.path.join(base_dir, 'config', 'attention_ocr_model.pth'),
        use_cuda=torch.cuda.is_available()
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"OCR device: {device}")

    # Open the input GIF
    gif = Image.open(gif_path)
    frames = []
    durations = []

    total_frames = gif.n_frames
    print(f"Total frames in GIF: {total_frames}")

    total_time = 0
    total_detections = 0

    for i in range(total_frames):
        # Go to frame i
        gif.seek(i)
        duration = gif.info.get('duration', 100)
        durations.append(duration)

        # Convert PIL image to OpenCV format (handle GIF frame compositing)
        canvas = Image.new('RGB', gif.size)
        canvas.paste(gif)
        frame_rgb = canvas
        frame_cv = cv2.cvtColor(np.array(frame_rgb), cv2.COLOR_RGB2BGR)

        # Save and reload to ensure correct format for YOLO
        cv2.imwrite('/tmp/temp_frame.jpg', frame_cv)
        frame_cv = cv2.imread('/tmp/temp_frame.jpg')

        # Run YOLO plate detection
        t1 = time.time()
        roi_imgs = yolo.detect(frame_cv, draw_bounding_box=False)
        yolo_time = (time.time() - t1) * 1000

         # Process each detected plate
        for j, roi_img in enumerate(roi_imgs):
            if j >= len(yolo.bounding_boxes):
                break
            box = yolo.bounding_boxes[j]
            conf = yolo.confidences[j]
            x, y, w, h = box[0], box[1], box[2], box[3]

            # Run OCR on the cropped plate region
            try:
                ocr_pred = ocr.predict(roi_img)
            except:
                ocr_pred = ""

            # Draw green bounding box around the plate
            cv2.rectangle(frame_cv, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Build label
            label = f"{ocr_pred}" if ocr_pred and ocr_pred.strip('-') else f"plate {conf:.2f}"

            # Draw label background and text below the plate
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = y + h
            cv2.rectangle(frame_cv, (x, label_y), (x + label_size[0] + 10, label_y + 25), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame_cv, label, (x + 5, label_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            total_detections += 1

        total_time += yolo_time

        # Convert back to PIL for GIF output
        frame_rgb_out = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame_rgb_out)
        frames.append(frame_pil)

        # Print progress
        det_count = len(roi_imgs)
        print(f"\rFrame {i+1}/{total_frames} | YOLO: {yolo_time:.0f}ms | Plates: {det_count}", end="")

    print()

    # Save output GIF
    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0
        )
        print(f"Output saved to: {output_path}")

    # Stats
    avg_time = total_time / total_frames if total_frames > 0 else 0
    print(f"\n--- Performance Stats ---")
    print(f"Total frames: {total_frames}")
    print(f"Avg inference: {avg_time:.1f}ms/frame")
    print(f"Total plate detections: {total_detections}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python process_gif.py <input.gif> [output.gif]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'output.gif'
    process_gif(input_path, output_path)