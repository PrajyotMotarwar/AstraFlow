# AstraFlow: Autonomous Scheduling & Optimization System

Reinforcement learning for satellite observation/downlink scheduling, benchmarked against OR-Tools CP-SAT.

```mermaid
flowchart LR
  S[Scenario generator] --> E[Gymnasium environment]
  E --> R[PPO / DQN]
  S --> O[OR-Tools CP-SAT]
  R --> C[Evaluation]
  O --> C
  C --> D[Streamlit dashboard]
```

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train and evaluate

```bash
python train_ppo.py
python train_dqn.py
python compare.py
streamlit run src/dashboard/app.py
```

Training creates versioned checkpoints, TensorBoard events, and final models in `models/`. Evaluation writes a CSV report to `outputs/reports/`. The dashboard provides an interactive CP-SAT scenario explorer and downloadable schedule.

## Docker and CI

```bash
docker compose up --build
```

Push the repository to GitHub; the included workflow installs dependencies and runs pytest on every push and pull request.

## Expected results

OR-Tools establishes the constrained optimum; trained PPO/DQN trade some optimality for low-latency sequential decisions. Results depend on scenario seed and training duration.

## Resume bullets

- Built a Gymnasium satellite scheduling environment with battery, bandwidth, deadline, and time-window constraints.
- Benchmarked PPO and DQN policies against OR-Tools CP-SAT and exported reproducible evaluation data.
- Delivered an interactive Streamlit operations dashboard plus Docker and GitHub Actions automation.

## Future improvements

Add stochastic weather/orbit forecasts, multi-satellite coordination, action masking, and distributed training.
