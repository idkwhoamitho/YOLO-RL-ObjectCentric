from ultralytics import YOLO
import torch
import os

# 1. GPU Check
device = 0 if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. Load the smallest model (Nano) for high-speed RL inference later
model = YOLO("yolov8n.pt") 

# 3. Train with Automatic CSV Logging
# Ultralytics saves 'results.csv' by default in the run directory
results = model.train(
    data="atari.yaml", 
    epochs=50,          # 50 is a good start for Atari objects
    imgsz=160,          # Native Atari width
    device=device,
    project="Atari_Research_Logs", 
    name="Breakout_Experiment_v1",
    save=True,          # Saves weights (.pt)
    exist_ok=True       # Overwrites if you restart the same experiment
)

print(f"Training complete. Logs saved to: {os.path.abspath('Atari_Research_Logs/Breakout_Experiment_v1/results.csv')}")