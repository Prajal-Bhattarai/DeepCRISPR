"""DeepCRISPR command-line interface.

    python main.py prepare                    # validate data, create split, EDA plots
    python main.py baselines                  # mean / k-mer ridge baselines
    python main.py train --model sequence_cnn
    python main.py train --model cellline_cnn
    python main.py evaluate --checkpoint models/sequence_cnn.pth
    python main.py compare                    # experiment comparison table
    python main.py all                        # everything above, in order
    python main.py predict --sequence <23-nt sgRNA> [--cell-line HEK293T]
"""
from __future__ import annotations

import argparse
import sys

from src.utils import load_config, resolve_path


def _add_training_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--lr", type=float, dest="learning_rate")
    p.add_argument("--weight-decay", type=float, dest="weight_decay")
    p.add_argument("--dropout", type=float)
    p.add_argument("--batch-size", type=int, dest="batch_size")
    p.add_argument("--seed", type=int)
    p.add_argument("--batch-norm", action="store_true", default=None, dest="batch_norm")


def _overrides(args) -> dict:
    keys = ("epochs", "patience", "learning_rate", "weight_decay", "dropout", "batch_size", "seed", "batch_norm")
    return {k: getattr(args, k, None) for k in keys}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DeepCRISPR: sgRNA on-target efficacy regression")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="validate data, create split, EDA plots")
    sub.add_parser("baselines", help="run mean and k-mer ridge baselines")

    p = sub.add_parser("train", help="train a CNN (validation used for model selection)")
    p.add_argument("--model", choices=["sequence_cnn", "cellline_cnn"], required=True)
    p.add_argument("--name", help="run name (default: model name)")
    _add_training_args(p)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint on the test set")
    p.add_argument("--checkpoint", required=True)

    sub.add_parser("compare", help="build the experiment comparison table")

    p = sub.add_parser("sweep", help="validation-only hyper-parameter sweep")
    p.add_argument("--model", choices=["sequence_cnn", "cellline_cnn"], default="sequence_cnn")

    p = sub.add_parser("all", help="run the full pipeline")
    _add_training_args(p)

    p = sub.add_parser("predict", help="predict efficacy for a new sgRNA")
    p.add_argument("--sequence", required=True, help="23-nt sgRNA (20-nt protospacer + NGG PAM)")
    p.add_argument("--cell-line", help="hct116 | hek293t | hela | hl60 (needed by the cell-line-aware model)")
    p.add_argument("--checkpoint", default="models/best_model.pth")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    try:
        if args.command == "prepare":
            from src.experiments import prepare
            prepare(cfg)
        elif args.command == "baselines":
            from src.experiments import run_baseline_experiments
            run_baseline_experiments(cfg)
        elif args.command == "train":
            from src.experiments import train_cnn
            from src.utils import get_device
            train_cnn(cfg, args.model, get_device(args.device), _overrides(args), args.name)
        elif args.command == "evaluate":
            from src.evaluate import evaluate_checkpoint
            from src.utils import get_device
            res = evaluate_checkpoint(cfg, resolve_path(args.checkpoint), get_device(args.device))
            print({k: round(v, 4) for k, v in res["overall"].items() if isinstance(v, float)})
        elif args.command == "compare":
            from src.experiments import compare
            compare(cfg)
        elif args.command == "sweep":
            from src.experiments import sweep
            from src.utils import get_device
            sweep(cfg, args.model, get_device(args.device))
        elif args.command == "all":
            from src.experiments import run_all
            from src.utils import get_device
            run_all(cfg, get_device(args.device), _overrides(args))
        elif args.command == "predict":
            from src.predict import predict_efficacy
            from src.utils import get_device
            out = predict_efficacy(args.sequence, resolve_path(args.checkpoint), args.cell_line,
                                   get_device(args.device))
            print(f"Sequence:   {out['sequence']}")
            print(f"Model:      {out['model']}")
            if out["cell_line"]:
                print(f"Cell line:  {out['cell_line']}")
            print(f"Predicted normalized efficacy: {out['predicted_normalized_efficacy']:.4f}")
            for note in out["notes"]:
                print(f"Note: {note}")
            print(f"\n{out['disclaimer']}")
    except ImportError as exc:
        print(f"Error: a required package is missing ({exc}). Run `pip install -r requirements.txt`.",
              file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
