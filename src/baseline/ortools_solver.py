import time
from ortools.sat.python import cp_model
from src.env.task_generator import Task

def solve(tasks: list[Task], battery_capacity: float, bandwidth_capacity: float) -> dict:
    model=cp_model.CpModel(); x=[model.NewBoolVar(f"task_{t.id}") for t in tasks]
    model.Add(sum(int(t.battery*100)*v for t,v in zip(tasks,x)) <= int(battery_capacity*100)); model.Add(sum(int(t.bandwidth*100)*v for t,v in zip(tasks,x)) <= int(bandwidth_capacity*100))
    # Choose a start within each task window; selected intervals cannot overlap.
    intervals=[]
    for t,v in zip(tasks,x):
        start=model.NewIntVar(t.start, t.end-t.duration, f"start_{t.id}")
        intervals.append(model.NewOptionalFixedSizeIntervalVar(start,t.duration,v,f"i{t.id}"))
    model.AddNoOverlap(intervals); model.Maximize(sum(t.priority*v for t,v in zip(tasks,x)))
    solver=cp_model.CpSolver(); start=time.perf_counter(); status=solver.Solve(model); runtime=time.perf_counter()-start
    scheduled=[t for t,v in zip(tasks,x) if solver.Value(v)] if status in (cp_model.OPTIMAL,cp_model.FEASIBLE) else []
    return {"schedule":scheduled,"reward":sum(t.priority for t in scheduled),"runtime":runtime,"status":solver.StatusName(status)}
