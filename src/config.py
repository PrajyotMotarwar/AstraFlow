from pathlib import Path
import yaml
from pydantic import BaseModel, Field

class Settings(BaseModel):
    seed: int = 42
    time_horizon: int = Field(120, gt=0)
    task_count: int = Field(20, gt=0)
    battery_capacity: float = Field(100, gt=0)
    bandwidth_capacity: float = Field(100, gt=0)
    difficulty: str = "medium"
    training_timesteps: int = Field(10_000, gt=0)

def load_settings(path: str | Path = "config.yaml") -> Settings:
    with open(path, encoding="utf-8") as f: return Settings.model_validate(yaml.safe_load(f))
