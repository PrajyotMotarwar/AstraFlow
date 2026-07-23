from pathlib import Path
from src.evaluation.compare import compare
if __name__ == "__main__":
    Path("outputs/reports").mkdir(parents=True,exist_ok=True)
    results=compare(); results.to_csv("outputs/reports/comparison.csv",index=False); print(results)
