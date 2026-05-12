import gymnasium as gym
from ocatari.core import OCAtari
from ultralytics import YOLO
import numpy as np
import torch
import os
import pandas as pd
from collections import deque # Added for frame stacking
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import safe_mean

# --- 1. THE DATA LOGGER CALLBACK (Standardized) ---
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

            # In DQN, locals 'obs' usually contains the next observation
            obs = self.locals.get('new_obs')
            if obs is None: obs = self.locals.get('obs')
            
            if obs is not None:
                state_list = obs.detach().cpu().numpy().flatten().tolist() if torch.is_tensor(obs) else np.array(obs).flatten().tolist()
            else:
                state_list = []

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
        
        # Space is now 24 * 4 = 96
        self.observation_space = gym.spaces.Box(
            low=0, high=1, shape=(24 * n_stack,), dtype=np.float32
        )

    def observation(self, frame):
        pixels = self.env.render().astype(np.uint8)
        results = self.yolo.predict(pixels, conf=0.25, verbose=False, device=self.device)[0]
        boxes = results.boxes.xyxyn.cpu().numpy().flatten()
        
        current_obs = np.zeros(24, dtype=np.float32)
        n_values = min(len(boxes), 24)
        current_obs[:n_values] = boxes[:n_values]

        if len(self.stack) == 0:
            for _ in range(self.n_stack):
                self.stack.append(current_obs)
        else:
            self.stack.append(current_obs)

        return np.concatenate(list(self.stack), axis=0)

    def reset(self, **kwargs):
        self.stack.clear()
        return super().reset(**kwargs)

# --- 3. DQN EXECUTION ---
log_dir_dqn = "./research_results_dqn/"
os.makedirs(log_dir_dqn, exist_ok=True)

base_env = OCAtari("Breakout-v4", mode="ram", render_mode="rgb_array")
yolo_path = r"runs\detect\Atari_Research_Logs\Breakout_Experiment_v1\weights\best.pt"
wrapped_env = YOLOAtariWrapper(base_env, yolo_path, n_stack=4)
wrapped_env = Monitor(wrapped_env, log_dir_dqn)

model = DQN(
    "MlpPolicy", 
    wrapped_env, 
    verbose=1, 
    device="auto", 
    buffer_size=100000,
    learning_starts=2000,
    target_update_interval=1000,
    train_freq=4,
    gradient_steps=1,
    exploration_fraction=0.5, # Extended exploration for complex inputs
    exploration_final_eps=0.05,
    tensorboard_log=os.path.join(log_dir_dqn, "tb_logs")
)

callback = ResearchLoggerCallback(log_dir=log_dir_dqn)

print(f"Starting DQN experiment with Frame Stacking (Input: 96). Results in {log_dir_dqn}")
model.learn(total_timesteps=300000, callback=callback) # Increased steps for 96-dim input
model.save(f"{log_dir_dqn}/final_dqn_model_stacked")