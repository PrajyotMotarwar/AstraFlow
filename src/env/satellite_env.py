import gymnasium as gym
import numpy as np
from gymnasium import spaces
from .task_generator import Task, generate_tasks
from .constraints import feasible

class SatelliteSchedulingEnv(gym.Env):
    """Sequential satellite task-selection environment; final action skips time."""
    metadata={"render_modes": []}
    def __init__(self, tasks: list[Task] | None=None, horizon=120, battery_capacity=100., bandwidth_capacity=100., difficulty="medium", seed=None):
        self.tasks=tasks or generate_tasks(20,horizon,difficulty,seed); self.horizon=horizon; self.battery_capacity=battery_capacity; self.bandwidth_capacity=bandwidth_capacity
        self.action_space=spaces.Discrete(len(self.tasks)+1); self.observation_space=spaces.Box(0, 1, shape=(3+len(self.tasks)*6,), dtype=np.float32)
        self.reset(seed=seed)
    def _obs(self):
        values=[self.time/self.horizon,self.battery/self.battery_capacity,self.bandwidth/self.bandwidth_capacity]
        for t in self.tasks: values += [float(t.id not in self.remaining),t.priority/10,t.start/self.horizon,t.end/self.horizon,t.duration/self.horizon,t.battery/self.battery_capacity]
        return np.asarray(values,np.float32)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self.time=0; self.battery=self.battery_capacity; self.bandwidth=self.bandwidth_capacity; self.remaining=set(range(len(self.tasks))); self.schedule=[]; return self._obs(), {}
    def step(self, action):
        reward=-0.05; violation=False
        if action == len(self.tasks): self.time += 1
        elif action not in self.remaining: reward=-2; violation=True
        else:
            t=self.tasks[action]
            if feasible(t,self.time,self.battery,self.bandwidth):
                self.time=max(self.time,t.start)+t.duration; self.battery-=t.battery; self.bandwidth-=t.bandwidth; self.remaining.remove(action); self.schedule.append(t); reward=float(t.priority)
            else: reward=-float(t.priority); violation=True; self.remaining.remove(action)
        terminated=not self.remaining or self.time>=self.horizon
        if terminated: reward -= sum(self.tasks[i].priority for i in self.remaining)*.25
        return self._obs(),reward,terminated,False,{"violation":violation,"schedule":self.schedule}
