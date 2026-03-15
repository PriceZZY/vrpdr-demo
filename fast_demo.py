from fast_alpr import ALPR
import cv2
import time
import sys

def process_video(input_path, output_path):
    print("Loading ALPR model...")
    alpr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr_model="global-plates-mobile-vit-v2-model")

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height}, {fps}fps, {total} frames")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        count += 1

        t1 = time.time()
        results = alpr.predict(frame)
        ms = (time.time() - t1) * 1000

        for r in results:
            bb = r.detection.bounding_box
            x1, y1 = int(bb.x1), int(bb.y1)
            x2, y2 = int(bb.x2), int(bb.y2)
            plate = r.ocr.text if r.ocr else ""
            conf = r.detection.confidence

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = plate if plate else f"plate {conf:.2f}"
            ls, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (x1, y2), (x1 + ls[0] + 10, y2 + 30), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, label, (x1 + 5, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        out.write(frame)
        print(f"\rFrame {count}/{total} | {ms:.1f}ms", end="")

    print()
    cap.release()
    out.release()
    print(f"Saved to {output_path}")

if __name__ == '__main__':
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'output_alpr.mp4'
    process_video(input_path, output_path)