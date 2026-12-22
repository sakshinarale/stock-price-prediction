"""Learning version: shows every step in the terminal.

Run:  python stock_prediction.py dataset/TCS.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

import charts
from model import load_data, run_prediction

path = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset/TCS.csv")
if not path.exists():
    sys.exit(f"File not found: {path}\nRun 'python download_data.py' or put your CSV there.")

# 1. Read and clean
data, report = load_data(path)

# 2. Understand the data
print("\nFirst 5 rows\n", data.head())
print("\nLast 5 rows\n", data.tail())
print("\nShape:", data.shape)
print("Columns:", list(data.columns))
data.info()
print("\nSummary\n", data.describe())
print("\nCleaning report:", report)

# 3. Features, train-test split, training, prediction
output = run_prediction(data)
print(f"\nTraining rows: {output['train_rows']}  Testing rows: {output['test_rows']}")

# 4. Evaluation
for name, value in output["metrics"].items():
    print(f"{name}: {value:,.4f}")
print(f"MAE of 'tomorrow = today' guess: {output['baseline_mae']:,.4f}")
print(f"\nNext trading day predicted close: Rs. {output['next_price']:,.2f}")

# 5. Save results and graphs
folder = Path("results")
folder.mkdir(exist_ok=True)
output["results"].to_csv(folder / f"{path.stem}_predictions.csv", index=False)
graphs = {"history": charts.price_history_chart(data), "volume": charts.volume_chart(data),
          "trend": charts.trend_chart(output["results"]),
          "actual_vs_predicted": charts.scatter_chart(output["results"])}
for name, figure in graphs.items():
    figure.savefig(folder / f"{path.stem}_{name}.png", dpi=130)
print(f"Saved results and graphs in the '{folder}' folder.")
plt.show()
