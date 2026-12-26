#!/usr/bin/env bash
# Full pipeline. Requires the dataset at the path in configs/base.yaml.
set -euo pipefail
python -m scripts.validate_data
python -m scripts.prepare_data
python -m scripts.baselines
for m in mlp cnn cnn_bilstm; do python -m scripts.train --config configs/$m.yaml; done
python -m scripts.evaluate --runs mlp cnn cnn_bilstm
python -m scripts.explain --run cnn
