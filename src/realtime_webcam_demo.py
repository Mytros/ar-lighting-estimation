"""
Real-time AR Lighting Estimation - OPTIMIZED for 30 FPS
"""

import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import time
from collections import deque

import sys
sys.path.append('.')
from models import get_model

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = get_model('mobilenet_v2', num_classes=4, pretrained=False)
checkpoint = torch.load('checkpoints/mobilenet_v2_best.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

CATEGORIES = {0: "Bright Outdoor", 1: "Soft Indoor", 2: "Dramatic Sunset", 3: "Low Night"}
COLORS = {0: (255, 255, 100), 1: (255, 200, 150), 2: (255, 120, 50), 3: (100, 150, 255)}

# Smoothing
prob_history = {i: deque(maxlen=8) for i in range(4)}
last_category = 0

# Stats
fps_time = time.time()
fps_counter = 0
current_fps = 0

print("="*60)
print("AR LIGHTING ESTIMATION - 30 FPS MODE")
print(f"Model: MobileNetV2 | {checkpoint['best_val_acc']:.1%} Acc | {device.upper()}")
print("="*60)
print("Controls: 'q'=quit, 's'=screenshot")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

frame_count = 0

# Cached values
cached_probs = {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0}
cached_brightness = 0.5

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)  # Mirror
    frame_count += 1
    h, w = frame.shape[:2]
    
    # Run ML every 3rd frame for 30 FPS
    if frame_count % 3 == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = transform(pil_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0]
        
        for i in range(4):
            prob_history[i].append(probs[i].item())
        
        cached_probs = {i: np.mean(list(prob_history[i])) for i in range(4)}
        last_category = max(cached_probs, key=cached_probs.get)
        
        # Simple brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cached_brightness = np.mean(gray) / 255.0
    
    # Use cached values
    cat = last_category
    conf = cached_probs[cat]
    
    # FPS
    fps_counter += 1
    if time.time() - fps_time > 1.0:
        current_fps = fps_counter
        fps_counter = 0
        fps_time = time.time()
    
    # === UI DRAWING ===
    
    # LEFT PANEL - Dark with bright text
    cv2.rectangle(frame, (10, 10), (400, 240), (15, 15, 15), -1)
    cv2.rectangle(frame, (10, 10), (400, 240), (60, 60, 60), 2)
    
    # Category - HUGE and BRIGHT
    cv2.putText(frame, CATEGORIES[cat], (20, 60),
                cv2.FONT_HERSHEY_DUPLEX, 1.3, COLORS[cat], 3)
    
    # Confidence - WHITE
    cv2.putText(frame, f"Confidence: {conf*100:.0f}%", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Bars
    y = 140
    for i in sorted(range(4), key=lambda x: cached_probs[x], reverse=True):
        p = cached_probs[i]
        col = COLORS[i] if i == cat else (150, 150, 150)
        
        # Name + %
        txt = f"{CATEGORIES[i].split()[0]}: {p*100:.0f}%"
        cv2.putText(frame, txt, (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        
        # Bar
        bar_w = int(180 * p)
        cv2.rectangle(frame, (210, y-12), (390, y-4), (50, 50, 50), -1)
        cv2.rectangle(frame, (210, y-12), (210 + bar_w, y-4), col, -1)
        
        y += 25
    
    # TOP RIGHT - Full Analysis
    cv2.rectangle(frame, (w-320, 10), (w-10, 240), (15, 15, 15), -1)
    cv2.rectangle(frame, (w-320, 10), (w-10, 240), (60, 60, 60), 2)
    
    cv2.putText(frame, "Scene Analysis", (w-305, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 200, 255), 2)
    
    # Brightness
    cv2.putText(frame, f"Brightness: {cached_brightness:.0%}", (w-305, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    b_w = int(280 * cached_brightness)
    cv2.rectangle(frame, (w-305, 82), (w-25, 90), (50, 50, 50), -1)
    cv2.rectangle(frame, (w-305, 82), (w-305 + b_w, 90), (255, 200, 50), -1)
    
    # Contrast
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contrast = min(1.0, np.std(gray) / 127.0)
    cv2.putText(frame, f"Contrast: {contrast:.0%}", (w-305, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    c_w = int(280 * contrast)
    cv2.rectangle(frame, (w-305, 117), (w-25, 125), (50, 50, 50), -1)
    cv2.rectangle(frame, (w-305, 117), (w-305 + c_w, 125), (100, 200, 255), -1)
    
    # Saturation
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation = np.mean(hsv[:,:,1]) / 255.0
    cv2.putText(frame, f"Saturation: {saturation:.0%}", (w-305, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    s_w = int(280 * saturation)
    cv2.rectangle(frame, (w-305, 152), (w-25, 160), (50, 50, 50), -1)
    cv2.rectangle(frame, (w-305, 152), (w-305 + s_w, 160), (255, 100, 200), -1)
    
    # Color Temperature
    b, g, r = cv2.split(frame)
    temp = np.mean(r) / (np.mean(b) + np.mean(r) + 1)
    temp_label = "Warm" if temp > 0.52 else "Cool" if temp < 0.48 else "Neutral"
    cv2.putText(frame, f"Color Temp: {temp_label}", (w-305, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    t_w = int(280 * temp)
    temp_col = (100, 150, 255) if temp < 0.5 else (255, 180, 100)
    cv2.rectangle(frame, (w-305, 187), (w-25, 195), (50, 50, 50), -1)
    cv2.rectangle(frame, (w-305, 187), (w-305 + t_w, 195), temp_col, -1)
    
    # FPS - BIG and GREEN
    cv2.putText(frame, f"FPS: {current_fps}", (w-305, 225),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (50, 255, 50), 2)
    
    # BOTTOM RIGHT - Sphere FULLY VISIBLE
    sphere_size = 160
    cx, cy = w - sphere_size//2 - 30, h - sphere_size//2 - 50
    
    # Background
    cv2.circle(frame, (cx, cy), sphere_size//2 + 10, (15, 15, 15), -1)
    cv2.circle(frame, (cx, cy), sphere_size//2 + 10, (60, 60, 60), 2)
    
    # Gradient sphere
    for r in range(sphere_size//2, 0, -4):
        intensity = (r / (sphere_size//2)) * 0.8 + 0.2
        col = tuple([int(c * intensity) for c in COLORS[cat]])
        cv2.circle(frame, (cx, cy), r, col, -1)
    
    # Specular highlight
    cv2.circle(frame, (cx-20, cy-20), 15, (255, 255, 255), -1)
    cv2.circle(frame, (cx-25, cy-25), 8, (200, 200, 200), -1)
    
    # Label above
    cv2.putText(frame, "3D Lit Sphere", (cx-65, cy - sphere_size//2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[cat], 2)
    
    # Border
    cv2.rectangle(frame, (0, 0), (w-1, h-1), COLORS[cat], 10)
    
    # Bottom bar
    cv2.rectangle(frame, (0, h-40), (w, h), (10, 10, 10), -1)
    cv2.putText(frame, f"MobileNetV2 | {checkpoint['best_val_acc']:.1%} | {device.upper()} | Frame {frame_count}", 
                (15, h-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    cv2.imshow('AR Lighting Estimation - 30 FPS', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite(f'screenshot_{int(time.time())}.png', frame)
        print(f"Screenshot saved!")

cap.release()
cv2.destroyAllWindows()
print(f"Avg FPS: {frame_count / (time.time() - fps_time + 1):.1f}")