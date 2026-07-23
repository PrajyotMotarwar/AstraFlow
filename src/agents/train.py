from pathlib import Path
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from src.env.satellite_env import SatelliteSchedulingEnv

def train(algorithm: str, timesteps: int=10_000, model_dir="models", seed=42):
    env=SatelliteSchedulingEnv(seed=seed); cls={"ppo":PPO,"dqn":DQN}[algorithm.lower()]
    model=cls("MlpPolicy",env,verbose=1,seed=seed,tensorboard_log="outputs/logs")
    Path(model_dir).mkdir(exist_ok=True); model.learn(timesteps,callback=CheckpointCallback(2_000,model_dir,algorithm)); model.save(Path(model_dir)/algorithm.lower()); return model
