import time, pandas as pd
from stable_baselines3 import PPO, DQN
from src.env.satellite_env import SatelliteSchedulingEnv
from src.baseline.ortools_solver import solve

def evaluate_model(path, cls, env):
    model=cls.load(path); obs,_=env.reset(); total=0.; violations=0; start=time.perf_counter(); done=False
    while not done:
        action,_=model.predict(obs,deterministic=True); obs,r,done,_,info=env.step(action); total+=r; violations+=info["violation"]
    return {"method":cls.__name__,"reward":total,"runtime":time.perf_counter()-start,"violations":violations,"success_rate":len(env.schedule)/len(env.tasks)}
def compare():
    env=SatelliteSchedulingEnv(seed=42); rows=[evaluate_model("models/ppo",PPO,env),evaluate_model("models/dqn",DQN,env)]; base=solve(env.tasks,env.battery_capacity,env.bandwidth_capacity); rows.append({"method":"OR-Tools","reward":base["reward"],"runtime":base["runtime"],"violations":0,"success_rate":len(base["schedule"])/len(env.tasks)})
    frame=pd.DataFrame(rows); frame["optimality_gap"]=(base["reward"]-frame.reward).clip(lower=0)/max(base["reward"],1); return frame
if __name__ == "__main__": print(compare().to_string(index=False))
