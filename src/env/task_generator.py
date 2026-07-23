from dataclasses import dataclass, asdict
import numpy as np

@dataclass(frozen=True)
class Task:
    id: int; priority: int; start: int; end: int; duration: int; battery: float; bandwidth: float
    def as_dict(self): return asdict(self)

def generate_tasks(count: int, horizon: int, difficulty: str = "medium", seed: int | None = None) -> list[Task]:
    rng = np.random.default_rng(seed); tight = {"easy": .55, "medium": .35, "hard": .18}[difficulty]
    tasks=[]
    for i in range(count):
        duration=int(rng.integers(3, 12)); start=int(rng.integers(0, max(1,horizon-duration)))
        slack=max(duration, int(horizon*tight*rng.uniform(.2,.7))); end=min(horizon, start+duration+slack)
        tasks.append(Task(i,int(rng.integers(1,11)),start,end,duration,float(rng.uniform(2,12)),float(rng.uniform(2,12))))
    return tasks
