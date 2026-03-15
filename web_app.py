"""
Web Frontend - Chat style interface for Vehicle Plate Detection
Supports image and video, with progress bar and multi-frame voting
"""

from flask import Flask, render_template_string, request, jsonify, send_file
import cv2
import numpy as np
import torch
import base64
import time
import os
import tempfile
import threading
from PIL import Image
import torchvision.transforms as T
from ultralytics import YOLO

app = Flask(__name__)

print("Loading models...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

yolo = YOLO('license_plate_detector.pt')
parseq = torch.hub.load('baudm/parseq', 'parseq', pretrained=True).eval().to(device)
img_transform = T.Compose([
    T.Resize((32, 128)),
    T.ToTensor(),
    T.Normalize(0.5, 0.5)
])
print("Models loaded!")

progress = {'current': 0, 'total': 0, 'done': False}
video_result = {}

HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>VRPDR - Vehicle Plate Recognition</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #f0f4f8; color: #334155; height: 100vh; display: flex; flex-direction: column; }
.header { background: #ffffff; padding: 16px 24px; border-bottom: 1px solid #e2e8f0; display: flex; align-items: center; gap: 16px; box-shadow: 0 2px 4px rgba(0,0,0,0.02); z-index: 10; }
.header h1 { font-size: 22px; color: #0f172a; font-weight: 700; letter-spacing: 0.5px; }
.header .subtitle { color: #64748b; font-size: 14px; font-weight: 500; }
.header .tag { font-size: 12px; font-weight: 600; color: #0284c7; background: #e0f2fe; padding: 4px 12px; border-radius: 20px; margin-left: auto; border: 1px solid #bae6fd; }
.chat-container { flex: 1; overflow-y: auto; display: flex; justify-content: center; background: #f8fafc; }
.chat { width: 100%; max-width: 1200px; padding: 24px; display: flex; flex-direction: column; gap: 24px; }
.msg { display: flex; gap: 16px; max-width: 90%; animation: fadeIn 0.3s ease-out; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
.msg.user { align-self: flex-end; flex-direction: row-reverse; }
.msg.bot { align-self: flex-start; }
.avatar { width: 40px; height: 40px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 20px; flex-shrink: 0; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }
.msg.user .avatar { background: #3b82f6; color: white; }
.msg.bot .avatar { background: #ffffff; border: 1px solid #e2e8f0; }
.bubble { background: #ffffff; border: 1px solid #e2e8f0; padding: 16px 20px; border-radius: 16px; border-top-left-radius: 4px; font-size: 15px; line-height: 1.6; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); color: #1e293b; width: 100%; }
.msg.user .bubble { background: #eff6ff; border-color: #bfdbfe; border-radius: 16px; border-top-right-radius: 4px; }
.bubble img, .bubble video { max-width: 100%; max-height: 600px; border-radius: 8px; margin-top: 12px; display: block; box-shadow: 0 4px 12px rgba(0,0,0,0.08); border: 1px solid #cbd5e1; background: #000; }
.plate-box { background: #f0fdf4; border: 1px solid #bbf7d0; border-left: 6px solid #22c55e; border-radius: 8px; padding: 16px 20px; margin-top: 12px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 4px rgba(0,0,0,0.02); transition: transform 0.2s ease; }
.plate-box:hover { transform: translateY(-2px); box-shadow: 0 4px 8px rgba(0,0,0,0.05); }
.plate-text { font-size: 32px; font-weight: 800; color: #166534; letter-spacing: 4px; font-family: 'Courier New', Courier, monospace; }
.plate-count { font-size: 14px; color: #15803d; font-weight: 600; background: #dcfce7; padding: 4px 12px; border-radius: 12px; }
.plate-meta { font-size: 13px; color: #15803d; font-weight: 500; margin-top: 4px; }
.stats { display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap; }
.stats span { font-size: 12px; font-weight: 600; color: #475569; background: #f1f5f9; padding: 6px 12px; border-radius: 6px; border: 1px solid #e2e8f0; }
.input-bar { background: #ffffff; padding: 16px 24px; border-top: 1px solid #e2e8f0; display: flex; gap: 16px; align-items: center; justify-content: center; box-shadow: 0 -4px 6px -1px rgba(0,0,0,0.02); z-index: 10; }
.input-bar label { background: #3b82f6; color: #ffffff; padding: 12px 28px; border-radius: 8px; cursor: pointer; font-size: 15px; font-weight: 600; transition: all 0.2s; display: flex; align-items: center; gap: 8px; box-shadow: 0 2px 4px rgba(59, 130, 246, 0.3); }
.input-bar label:hover { background: #2563eb; transform: translateY(-1px); box-shadow: 0 4px 8px rgba(59, 130, 246, 0.4); }
.input-bar input[type=file] { display: none; }
.input-bar .hint { color: #64748b; font-size: 14px; font-weight: 500; }
.pbar-container { margin-top: 12px; }
.pbar-text { font-size: 14px; font-weight: 600; color: #334155; margin-bottom: 6px; display: block; }
.pbar { background: #e2e8f0; border-radius: 8px; height: 16px; overflow: hidden; box-shadow: inset 0 2px 4px rgba(0,0,0,0.05); }
.pbar-fill { background: linear-gradient(90deg, #3b82f6, #2dd4bf); height: 100%; border-radius: 8px; transition: width 0.3s ease-out; }
.none { color: #ef4444; font-size: 15px; font-weight: 600; margin-top: 12px; background: #fef2f2; padding: 12px 16px; border-radius: 8px; border: 1px solid #fca5a5; }
.section-title { margin-top: 16px; margin-bottom: 4px; font-size: 13px; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
</style>
</head>
<body>
<div class="header">
<h1>VRPDR</h1>
<span class="subtitle">Vehicle Registration Plate Detection & Recognition</span>
<span class="tag">YOLOv8 + PARSeq | """ + device.upper() + """</span>
</div>
<div class="chat-container">
    <div class="chat" id="chat">
        <div class="msg bot">
            <div class="avatar">🤖</div>
            <div class="bubble">
                Upload a vehicle image or video and I'll detect and read the license plates.
                <div class="stats">
                    <span>YOLOv8 Detection</span>
                    <span>PARSeq SOTA OCR</span>
                    <span>""" + device.upper() + """</span>
                </div>
            </div>
        </div>
    </div>
</div>
<div class="input-bar">
<label for="f">📷 Upload Image / Video</label>
<input type="file" id="f" accept="image/*,video/*" onchange="go(this)">
<span class="hint">Supported: JPG / PNG / MP4</span>
</div>
<script>
const C=document.getElementById('chat');
function add(t,h){const m=document.createElement('div');m.className='msg '+t;m.innerHTML='<div class="avatar">'+(t=='user'?'👤':'🤖')+'</div><div class="bubble">'+h+'</div>';C.appendChild(m);C.parentElement.scrollTop=C.parentElement.scrollHeight;return m}
function getBubble(m){return m.querySelector('.bubble')}

async function go(i){
    const f=i.files[0];if(!f)return;
    const isVideo=f.type.startsWith('video');
    const r=new FileReader();
    r.onload=e=>{
        if(isVideo)add('user','<div style="font-weight:600;margin-bottom:8px;">'+f.name+'</div><video src="'+e.target.result+'" controls muted></video>');
        else add('user','<div style="font-weight:600;margin-bottom:8px;">'+f.name+'</div><img src="'+e.target.result+'">');
    };
    r.readAsDataURL(f);

    setTimeout(async()=>{
        const loadMsg=add('bot','Uploading and initializing...');
        const d=new FormData();d.append('file',f);

        if(isVideo){
            await fetch('/detect_video',{method:'POST',body:d});
            let done=false;
            while(!done){
                await new Promise(r=>setTimeout(r,300));
                const p=await(await fetch('/progress')).json();
                const pct=p.total>0?Math.round(p.current/p.total*100):0;
                getBubble(loadMsg).innerHTML='<div class="pbar-container"><span class="pbar-text">Processing frame '+p.current+' / '+p.total+' ('+pct+'%)</span><div class="pbar"><div class="pbar-fill" style="width:'+pct+'%"></div></div></div>';
                if(p.done)done=true;
            }
            const j=await(await fetch('/result')).json();
            loadMsg.remove();
            let h='<video src="'+j.video_url+'" controls autoplay muted></video>';
            h+='<div class="stats"><span>Frames: '+j.total_frames+'</span><span>Avg YOLO: '+j.avg_yolo_ms+'ms</span><span>Total Detections: '+j.total_plates+'</span></div>';
            if(j.unique_plates&&j.unique_plates.length>0){
                h+='<div class="section-title">Plates detected (sorted by frequency):</div>';
                j.unique_plates.forEach(p=>{h+='<div class="plate-box"><div class="plate-text">'+p[0]+'</div><div class="plate-count">seen '+p[1]+' times</div></div>';});
            }else{h+='<div class="none">No plates reliably detected</div>';}
            add('bot',h);
        }else{
            const res=await fetch('/detect',{method:'POST',body:d});
            const j=await res.json();
            loadMsg.remove();
            let h='';
            if(j.img)h+='<img src="data:image/jpeg;base64,'+j.img+'">';
            if(j.plates&&j.plates.length>0){
                h+='<div class="section-title">Detection Results:</div>';
                j.plates.forEach(p=>{h+='<div class="plate-box"><div class="plate-text">'+p.text+'</div><div class="plate-meta">Confidence: '+(p.det_conf*100).toFixed(1)+'%</div></div>';});
            }
            else{h+='<div class="none">No plates detected</div>';}
            h+='<div class="stats"><span>YOLO: '+j.yolo_ms+'ms</span><span>OCR: '+j.ocr_ms+'ms</span></div>';
            add('bot',h);
        }
    },100);
    i.value='';
}
</script>
</body>
</html>
"""

def ocr_plate(roi):
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    roi_pil = Image.fromarray(roi_rgb)
    tensor = img_transform(roi_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = parseq(tensor).softmax(-1)
        label, conf = parseq.tokenizer.decode(pred)
        return label[0].upper()

def process_video_task(input_path):
    global progress, video_result
    progress = {'current': 0, 'total': 0, 'done': False}
    video_result = {}

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress['total'] = total

    os.makedirs('static', exist_ok=True)
    raw_path = os.path.join('static', 'output_raw.mp4')
    final_path = os.path.join('static', 'output_web.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(raw_path, fourcc, fps, (width, height))

    plate_counts = {}
    total_yolo = 0
    total_detections = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        progress['current'] += 1

        t1 = time.time()
        results = yolo(frame, verbose=False, conf=0.3)
        total_yolo += (time.time() - t1) * 1000

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                det_conf = float(box.conf[0])
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                text = ocr_plate(roi)
                if text and len(text) >= 4:
                    plate_counts[text] = plate_counts.get(text, 0) + 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                display = text if text else f"plate {det_conf:.2f}"
                ls, _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y2), (x1 + ls[0] + 10, y2 + 30), (0, 255, 0), cv2.FILLED)
                cv2.putText(frame, display, (x1 + 5, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                total_detections += 1

        out.write(frame)

    cap.release()
    out.release()
    os.unlink(input_path)

    os.system(f'ffmpeg -y -i {raw_path} -c:v libx264 -preset fast -crf 23 {final_path} 2>/dev/null')

    avg_yolo = round(total_yolo / progress['current'], 1) if progress['current'] > 0 else 0
    top_plates = [[p, c] for p, c in sorted(plate_counts.items(), key=lambda x: -x[1]) if c >= 3][:10]

    video_result = {
        'video_url': '/static/output_web.mp4?' + str(time.time()),
        'total_frames': progress['current'],
        'avg_yolo_ms': avg_yolo,
        'total_plates': total_detections,
        'unique_plates': top_plates
    }
    progress['done'] = True

@app.route('/')
def index():
    return HTML

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files.get('file')
    if not file:
        return jsonify({'error': 'No file'}), 400
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'Bad image'}), 400

    t1 = time.time()
    results = yolo(img, verbose=False, conf=0.3)
    yolo_ms = round((time.time() - t1) * 1000, 1)

    plates = []
    t2 = time.time()
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            det_conf = float(box.conf[0])
            roi = img[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            text = ocr_plate(roi)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            display = text if text else f"plate {det_conf:.2f}"
            ls, _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(img, (x1, y2), (x1 + ls[0] + 10, y2 + 30), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, display, (x1 + 5, y2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            plates.append({'text': text, 'det_conf': round(det_conf, 4)})
    ocr_ms = round((time.time() - t2) * 1000, 1)

    _, buf = cv2.imencode('.jpg', img)
    img_b64 = base64.b64encode(buf).decode()
    return jsonify({'plates': plates, 'img': img_b64, 'yolo_ms': yolo_ms, 'ocr_ms': ocr_ms})

@app.route('/detect_video', methods=['POST'])
def detect_video():
    file = request.files.get('file')
    if not file:
        return jsonify({'error': 'No file'}), 400
    tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    file.save(tmp.name)
    t = threading.Thread(target=process_video_task, args=(tmp.name,))
    t.start()
    return jsonify({'status': 'started'})

@app.route('/progress')
def get_progress():
    return jsonify(progress)

@app.route('/result')
def get_result():
    return jsonify(video_result)

@app.route('/static/<path:path>')
def static_file(path):
    return send_file(os.path.join('static', path))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)