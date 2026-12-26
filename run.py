# Copyright (c) 2026 Bollineni Nanda Kishor. All rights reserved.
# No permission is granted to copy, modify, distribute or use this file, in
# whole or in part, without prior written permission from the copyright holder.
# Contact: kishorboll2004@gmail.com

"""Rebuild both prediction files, validate them and generate the PDF report."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing the four original assessment CSVs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    target = root / "data"
    target.mkdir(exist_ok=True)
    names = ["train_test", "validation", "validation_predictions_template", "december_chart_inputs"]
    for name in names:
        destination = target / (name + ".csv")
        choices = [args.input_dir / (stem + ".csv") for stem in (name, name.replace("_", "-"))]
        source = next((file for file in choices if file.is_file()), None)
        if source is None:
            parser.error(f"Missing {name}.csv in {args.input_dir}")
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
    scorer = root / "score.py"
    if not scorer.is_file():
        parser.error("Place the supplied score.py next to run.py")
    commands = [["train.py"], ["score.py", "--predictions", "validation_predictions.csv",
                               "--december-predictions", "december-chart-inputs.csv"],
                ["report.py"]]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=root, check=True)


if __name__ == "__main__":
    main()
