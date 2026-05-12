import gymnasium as gym
from ocatari.core import OCAtari
from ultralytics import YOLO
import numpy as np
import torch
import os
import pandas as pd
from collections import deque # Added for frame stacking
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import safe_mean

# --- 1. THE EPISODE LOGGER CALLBACK (Unchanged) ---
class ResearchLoggerCallback(BaseCallback):
    def __init__(self, log_dir: str, verbose=1):
        super(ResearchLoggerCallback, self).__init__(verbose)
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, "episode_research_log.csv")
        self.data_logs = []
        self.current_episode_actions = []

    def _on_step(self) -> bool:
        actions = self.locals.get('actions')
        if actions is not None:
            self.current_episode_actions.append(int(np.array(actions).flatten()[0]))

        dones = self.locals.get('dones')
        if dones is not None and dones[0]:
            ep_rew_mean = np.nan
            if len(self.model.ep_info_buffer) > 0:
                ep_rew_mean = safe_mean([info['r'] for info in self.model.ep_info_buffer])

            if self.current_episode_actions:
                counts = np.bincount(self.current_episode_actions, minlength=4)
                action_freq = (counts / len(self.current_episode_actions)).round(3).tolist()
            else:
                action_freq = [0, 0, 0, 0]

            obs = self.locals.get('obs_tensor')
            if obs is None: obs = self.locals.get('new_obs')
            state_list = obs.detach().cpu().numpy().flatten().tolist() if obs is not None else []

            entry = {
                "total_steps": self.num_timesteps,
                "ep_rew_mean": ep_rew_mean,
                "loss": self.logger.name_to_value.get('train/loss', np.nan),
                "action_distribution": str(action_freq),
                "final_state": str(state_list)
            }

            self.data_logs.append(entry)
            self.current_episode_actions = []
            df = pd.DataFrame(self.data_logs)
            df.to_csv(self.save_path, mode='a', index=False, header=not os.path.exists(self.save_path))
            self.data_logs = []
            
        return True

# --- 2. UPDATED YOLO WRAPPER WITH FRAME STACKING ---
class YOLOAtariWrapper(gym.ObservationWrapper):
    def __init__(self, env, yolo_model_path, n_stack=4):
        super().__init__(env)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo = YOLO(yolo_model_path).to(self.device)
        self.n_stack = n_stack
        self.stack = deque([], maxlen=n_stack)
        
        # New shape: 24 (coordinates) * 4 (frames) = 96
        self.observation_space = gym.spaces.Box(
            low=0, high=1, shape=(24 * n_stack,), dtype=np.float32
        )

    def observation(self, frame):
        # Perform YOLO detection
        pixels = self.env.render().astype(np.uint8)
        results = self.yolo.predict(pixels, conf=0.25, verbose=False, device=self.device)[0]
        boxes = results.boxes.xyxyn.cpu().numpy().flatten()
        
        current_obs = np.zeros(24, dtype=np.float32)
        n_values = min(len(boxes), 24)
        current_obs[:n_values] = boxes[:n_values]

        # Manage the stack
        if len(self.stack) == 0:
            for _ in range(self.n_stack):
                self.stack.append(current_obs)
        else:
            self.stack.append(current_obs)

        # Concatenate the stack into a 96-element vector
        return np.concatenate(list(self.stack), axis=0)

    def reset(self, **kwargs):
        self.stack.clear()
        return super().reset(**kwargs)

# --- 3. RUN EXPERIMENT ---
log_dir = "./research_results_v1/"
os.makedirs(log_dir, exist_ok=True)

base_env = OCAtari("Breakout-v4", mode="ram", render_mode="rgb_array")
yolo_path = r"runs\detect\Atari_Research_Logs\Breakout_Experiment_v1\weights\best.pt"
# wrapper initialized with n_stack=4
wrapped_env = YOLOAtariWrapper(base_env, yolo_path, n_stack=4)
wrapped_env = Monitor(wrapped_env, log_dir)

model = PPO(
    "MlpPolicy", 
    wrapped_env, 
    verbose=1, 
    device="auto",
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    ent_coef=0.02,       # Slightly higher entropy to encourage movement
    vf_coef=0.5
)
callback = ResearchLoggerCallback(log_dir=log_dir)

print(f"Starting experiment with Frame Stacking (Input: 96). Results in {log_dir}")
# Extended training to allow agent to learn temporal relationships
model.learn(total_timesteps=300000, callback=callback)
model.save(f"{log_dir}/final_model_stacked")