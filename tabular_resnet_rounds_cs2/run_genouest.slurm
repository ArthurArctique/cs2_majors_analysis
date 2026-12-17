#!/bin/bash
#SBATCH --job-name=cs2_tabular_resnet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
mkdir -p logs

# Activer Conda et l'environnement GPU GenOuest
. /local/env/envconda.sh
conda activate whisper_env

export XDG_CACHE_HOME="$PWD/.cache"
nvidia-smi

DATA_PATH="${1:-tous_les_rounds.parquet}"

echo "=== [1/4] Tâche: site (A vs B) ==="
python train.py --task site --data_path "$DATA_PATH" --out_dir outputs/site --epochs 60 --patience 10

echo "=== [2/4] Tâche: no_plant_winner (CT vs T sans pose) ==="
python train.py --task no_plant_winner --data_path "$DATA_PATH" --out_dir outputs/no_plant_winner --epochs 60 --patience 10 --skip_audit

echo "=== [3/4] Tâche: all_rounds_winner (CT vs T pré-round global) ==="
python train.py --task all_rounds_winner --data_path "$DATA_PATH" --out_dir outputs/all_rounds_winner --epochs 60 --patience 10 --skip_audit

echo "=== [4/4] Validation temporelle par Major (site) ==="
python train.py --task site --cv_mode temporal_major --data_path "$DATA_PATH" --out_dir outputs/site_temporal --epochs 60 --patience 10 --skip_audit

echo "Terminé. Graphiques PNG & SVG et checkpoints disponibles dans outputs/."
