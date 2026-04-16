#!/bin/bash
# MatCLIP GPU Training Script
# Run on the TITAN RTX server

set -e
cd ~/MatCLIP
source venv/bin/activate
export MP_API_KEY=xnx5wE5HMazy18Jbpu3UwL6n1iVtiVxo

echo "============================================"
echo "  MatCLIP Training on $(hostname)"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "  VRAM: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader)"
echo "============================================"

# Step 1: Prepare data (skip if already done)
if [ ! -f data/processed/train.json ]; then
    echo "[Step 1] Downloading & preparing data..."
    python3 -m scripts.prepare_data --config configs/default.yaml --num-materials 10000
else
    echo "[Step 1] Data already prepared, skipping."
fi

# Step 2: Train
echo "[Step 2] Starting training..."
python3 -m scripts.train --config configs/default.yaml --epochs 100 --batch-size 64

# Step 3: Evaluate
echo "[Step 3] Running evaluation..."
python3 -m scripts.evaluate --checkpoint checkpoints/best_model.pt --config configs/default.yaml

echo "============================================"
echo "  Training complete!"
echo "  Results: ~/MatCLIP/results/"
echo "  Best model: ~/MatCLIP/checkpoints/best_model.pt"
echo "============================================"
