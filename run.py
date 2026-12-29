"""Run one curated model with configurable data and result directories."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {
    "GAT-TF": "GAT-TF/33.py",
    "GCN-TF": "GCN-TF/train_gcn_transformer.py",
    "HGAT-TF": "HGAT-TF/HGAT_TF.py",
    "HGNN-TF": "HGNN-TF/hgnn.py",
    "GAT-diff": "GAT-diff/gat_diffusion_new.py",
    "GCN-diff": "GCN-diff/GCN_diff_new.py",
    "HGAT-diff": "HGAT-diff/HyperGAT_diff_new.py",
    "HGNN-diff": "HGNN-diff/HGNN_diff_new.py",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Directory containing GEO/")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--check-data", action="store_true", help="Report input files without training")
    args, model_args = parser.parse_known_args()
    data_root = args.data_root.resolve()
    script = ROOT / MODELS[args.model]
    if args.check_data:
        import re
        names = sorted(set(re.findall(r'GEO_DATA_PATH\s*\+\s*"([^"]+\.h5)"', script.read_text(encoding="utf-8"))))
        for name in names:
            path = data_root / "GEO" / name
            print(("OK     " if path.is_file() else "MISSING") + " " + str(path))
        return 0 if names and all((data_root / "GEO" / n).is_file() for n in names) else 1
    env = os.environ.copy()
    env["AICELL_DATA_ROOT"] = str(data_root)
    env["AICELL_RESULTS_ROOT"] = str(args.results_root.resolve())
    return subprocess.call([sys.executable, str(script), *model_args], cwd=ROOT, env=env)

if __name__ == "__main__":
    raise SystemExit(main())
