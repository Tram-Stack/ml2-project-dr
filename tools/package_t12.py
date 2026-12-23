"""Build the replacement Kaggle ZIP from an extracted Version 3 and T-12 outputs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

RF_FILES = (
    "preds/rf.csv",
    "preds/rf.thresholds.json",
    "results/rf_grid.csv",
    "results/rf_scaler.joblib",
    "results/rf_cost.csv",
)


def package(base: Path, rf: Path, output: Path) -> None:
    base, rf, output = base.resolve(), rf.resolve(), output.resolve()
    if base.name != "ml2-dr-shared" or not base.is_dir():
        raise ValueError("Pass the extracted ml2-dr-shared directory from Version 3.")
    if output.name != "ml2-dr-shared.zip" or output.is_relative_to(base):
        raise ValueError("Write ml2-dr-shared.zip outside the Version 3 directory.")
    if output.exists():
        raise FileExistsError(output)
    if not (base / "preds/svm.csv").is_file():
        raise ValueError("The Version 3 directory must contain preds/svm.csv.")
    missing = [name for name in RF_FILES if not (rf / name).is_file() or not (rf / name).stat().st_size]
    if missing:
        raise ValueError("Missing or empty RF outputs: " + ", ".join(missing))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / output.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            # Kaggle adds the ZIP filename as a directory when unpacking.
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    name = path.relative_to(base).as_posix()
                    if name not in RF_FILES:
                        z.write(path, name)
            for name in RF_FILES:
                z.write(rf / name, name)
        archive.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-v3", type=Path, required=True)
    parser.add_argument("--rf-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.base_v3, args.rf_output, args.output)
    print(args.output)
