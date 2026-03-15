import cv2
import time
import sys
import torch
from PIL import Image
from ultralytics import YOLO
import torchvision.transforms as T


def process_video(input_path, output_path, conf=0.3):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading plate detector...")
    yolo = YOLO('license_plate_detector.pt')

    print("Loading PARSeq OCR...")
    parseq = torch.hub.load('baudm/parseq', 'parseq', pretrained=True).eval().to(device)
    img_transform = T.Compose([
        T.Resize((32, 128)),
        T.ToTensor(),
        T.Normalize(0.5, 0.5)
    ])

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

        results = yolo(frame, verbose=False, conf=conf)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                plate_conf = float(box.conf[0])

                plate_img = frame[y1:y2, x1:x2]
                if plate_img.size == 0:
                    continue

                plate_rgb = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)
                plate_pil = Image.fromarray(plate_rgb)
                plate_tensor = img_transform(plate_pil).unsqueeze(0).to(device)

                with torch.no_grad():
                    pred = parseq(plate_tensor)
                    pred = pred.softmax(-1)
                    label, confidence = parseq.tokenizer.decode(pred)
                    plate_text = label[0]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if plate_text:
                    display = plate_text.upper()
                else:
                    display = f"plate {plate_conf:.2f}"

                ls, _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y2), (x1 + ls[0] + 10, y2 + 30), (0, 255, 0), cv2.FILLED)
                cv2.putText(frame, display, (x1 + 5, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        out.write(frame)
        print(f"\rFrame {count}/{total}", end="")

    print()
    cap.release()
    out.release()
    print(f"Saved to {output_path}")


if __name__ == '__main__':
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'output_parseq.mp4'
    process_video(input_path, output_path)