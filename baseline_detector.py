"""RF-DETR Nano detection smoke test; one public image, no accuracy claims."""
import hashlib
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import torch
from PIL import Image
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / 'data' / 'bus.jpg'
OUT = ROOT / 'results' / 'smoke_test'
OUT.mkdir(parents=True, exist_ok=True)
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable; refusing to report CPU timings as GPU results.')

image = Image.open(IMAGE).convert('RGB')
model = RFDETRNano(device='cuda')
for _ in range(3):
    model.predict(image, threshold=0.3)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
times = []
for _ in range(10):
    torch.cuda.synchronize()
    start = time.perf_counter()
    detections = model.predict(image, threshold=0.3)
    torch.cuda.synchronize()
    times.append((time.perf_counter() - start) * 1000)

frame = cv2.cvtColor(__import__('numpy').array(image), cv2.COLOR_RGB2BGR)
people = []
for box, confidence, class_id in zip(detections.xyxy, detections.confidence, detections.class_id):
    if COCO_CLASSES[int(class_id)] != 'person':
        continue
    x1, y1, x2, y2 = map(int, box)
    people.append({'xyxy': [float(x) for x in box], 'confidence': float(confidence)})
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 0), 3)
    cv2.putText(frame, f'person {confidence:.2f}', (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 210, 0), 2)
if not cv2.imwrite(str(OUT / 'bus_detected.jpg'), frame):
    raise RuntimeError('Could not write result image')
result = {
    'purpose': 'single-image smoke test, not an accuracy evaluation or end-to-end FPS',
    'sample_source': 'https://ultralytics.com/images/bus.jpg',
    'image_sha256': hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
    'image_pixels': list(image.size), 'model': 'RFDETRNano', 'threshold': 0.3,
    'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
    'cuda_runtime': torch.version.cuda, 'rfdetr': version('rfdetr'),
    'python': platform.python_version(), 'warmup_calls': 3, 'timed_calls': len(times),
    'predict_ms_median': statistics.median(times), 'predict_ms_all': times,
    'peak_torch_allocated_mib': torch.cuda.max_memory_allocated() / (1024 * 1024),
    'people': people,
}
(OUT / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
