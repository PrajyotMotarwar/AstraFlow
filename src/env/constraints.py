from .task_generator import Task

def feasible(task: Task, time: int, battery: float, bandwidth: float) -> bool:
    return time >= task.start and time + task.duration <= task.end and battery >= task.battery and bandwidth >= task.bandwidth
