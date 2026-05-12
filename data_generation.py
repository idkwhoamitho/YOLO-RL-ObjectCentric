import gymnasium as gym
from ocatari.core import OCAtari
import cv2
import os
import numpy as np

# 1. Initialize OCAtari
env = OCAtari("Breakout-v4", mode="ram", render_mode="rgb_array")
obs, info = env.reset()

# Create folders
os.makedirs("data/images", exist_ok=True)
os.makedirs("data/labels", exist_ok=True)

print("Starting data collection...")

for i in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    # --- THE FIX ---
    # OCAtari's 'obs' in some modes can be the RAM. 
    # Use env.render() to get the actual RGB image frame if obs looks wrong.
    frame = env.render() 
    
    # Ensure it is uint8 for OpenCV
    frame_uint8 = frame.astype(np.uint8)
    
    # Save Image (Convert RGB to BGR for OpenCV)
    img_path = f"data/images/frame_{i:04d}.jpg"
    cv2.imwrite(img_path, cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2BGR))
    # ---------------

    # Save YOLO Labels
    label_path = f"data/labels/frame_{i:04d}.txt"
    with open(label_path, "w") as f:
        if env.objects:
            for obj in env.objects:
                # OCAtari Breakout coordinates are relative to 160x210
                x, y, w, h = obj.xywh
                
                # YOLO format: class x_center y_center width height (normalized 0-1)
                x_center = (x + w/2) / 160
                y_center = (y + h/2) / 210
                width_norm = w / 160
                height_norm = h / 210
                
                # Check for out of bounds just in case
                x_center = np.clip(x_center, 0, 1)
                y_center = np.clip(y_center, 0, 1)
                
                f.write(f"0 {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}\n")

    if i % 100 == 0:
        print(f"Captured {i} frames...")
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()
print(f"Success! Check the 'data/images' folder now.")