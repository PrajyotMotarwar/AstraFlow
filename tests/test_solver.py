from src.baseline.ortools_solver import solve
from src.env.task_generator import Task
def test_solver_obeys_resource_capacity():
    tasks=[Task(0,10,0,10,4,7,2),Task(1,5,0,10,4,7,2)]; result=solve(tasks,10,10)
    assert sum(t.battery for t in result["schedule"]) <= 10
