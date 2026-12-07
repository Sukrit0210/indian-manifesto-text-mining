import importlib.util
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"


REQUIRED_MODULES = [
    "pandas",
    "pypdf",
    "sklearn",
    "matplotlib",
    "numpy",
    "scipy",
    "threadpoolctl",
]


def is_module_missing(module_name):
    return importlib.util.find_spec(module_name) is None


missing_modules = [module for module in REQUIRED_MODULES if is_module_missing(module)]

if missing_modules:
    print("Some required packages are missing.")
    print("Installing packages from requirements.txt...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
        check=True,
    )


SCRIPTS = [
    "src/01_build_dataset.py",
    "src/02_sentiment_analysis.py",
    "src/03_topic_modeling.py",
    "src/04_make_plots.py",
    "src/05_evaluate_topics.py",
    "src/06_experiment_plots.py",
]


for script in SCRIPTS:
    print(f"\nRunning {script}", flush=True)
    subprocess.run([sys.executable, str(PROJECT_ROOT / script)], check=True, cwd=PROJECT_ROOT)

print("\nRun completed. Check the data/processed and outputs folders.")

