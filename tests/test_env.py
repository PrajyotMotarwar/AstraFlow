from src.env.satellite_env import SatelliteSchedulingEnv
from src.env.task_generator import Task
def test_feasible_task_rewards_priority():
    env=SatelliteSchedulingEnv([Task(0,5,0,10,2,1,1)],horizon=20,battery_capacity=5,bandwidth_capacity=5); env.reset(); _,reward,done,_,info=env.step(0)
    assert reward == 5 and done and not info["violation"]
def test_invalid_repeat_is_violation():
    env=SatelliteSchedulingEnv([Task(0,5,0,10,2,1,1)],horizon=20,battery_capacity=5,bandwidth_capacity=5); env.reset(); env.step(0); _,r,_,_,info=env.step(0); assert r < 0 and info["violation"]
