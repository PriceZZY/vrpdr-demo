"""
Video License Plate Detection + OCR
YOLOv8 (GPU) detects plates -> EasyOCR reads plate text -> output annotated video
"""

import cv2
import time
import torch
from ultralytics import YOLO
import easyocr


def process_video(input_path, output_path, conf=0.3):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("Loading plate detection model...")
    yolo = YOLO('license_plate_detector.pt')

    print("Loading OCR engine...")
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: cannot open {input_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height}, {fps}fps, {total_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    total_yolo_time = 0
    total_ocr_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        t1 = time.time()
        results = yolo(frame, verbose=False, conf=conf)
        yolo_time = (time.time() - t1) * 1000
        total_yolo_time += yolo_time

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                plate_conf = float(box.conf[0])

                plate_img = frame[y1:y2, x1:x2]
                if plate_img.size == 0:
                    continue

                # Preprocess for better OCR
                plate_h, plate_w = plate_img.shape[:2]
                scale = max(1, 200 // plate_w)
                plate_large = cv2.resize(plate_img, (plate_w * scale, plate_h * scale), interpolation=cv2.INTER_CUBIC)
                plate_gray = cv2.cvtColor(plate_large, cv2.COLOR_BGR2GRAY)
                plate_gray = cv2.equalizeHist(plate_gray)

                t2 = time.time()
                ocr_results = reader.readtext(plate_gray)
                ocr_time = (time.time() - t2) * 1000
                total_ocr_time += ocr_time

                plate_text = ''
                if ocr_results:
                    plate_text = ' '.join([r[1] for r in ocr_results]).strip()

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if plate_text:
                    label = plate_text.upper()
                else:
                    label = f"plate {plate_conf:.2f}"

                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y2), (x1 + label_size[0] + 10, y2 + 30), (0, 255, 0), cv2.FILLED)
                cv2.putText(frame, label, (x1 + 5, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        out.write(frame)
        print(f"\rFrame {frame_count}/{total_frames} | YOLO: {yolo_time:.1f}ms", end="")

    print()
    cap.release()
    out.release()

    avg_yolo = total_yolo_time / frame_count if frame_count > 0 else 0
    avg_ocr = total_ocr_time / frame_count if frame_count > 0 else 0
    print(f"\n--- Performance Stats ---")
    print(f"Total frames: {frame_count}")
    print(f"Avg YOLO: {avg_yolo:.1f}ms/frame")
    print(f"Avg OCR: {avg_ocr:.1f}ms/frame")
    print(f"Device: {device}")
    print(f"Output saved to: {output_path}")


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python video_demo.py <input_video> [output_video]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'output_video.mp4'
    process_video(input_path, output_path)