#!/bin/bash

# Script to move old files to legacy folder

echo "Creating legacy directory..."
mkdir -p legacy

echo "Moving old experiment files to legacy..."
mv Resnet-SVRG.py legacy/ 2>/dev/null
mv Resnet-SGD.py legacy/ 2>/dev/null
mv leNet-OG-SVRG.py legacy/ 2>/dev/null
mv Lenet-OG-SGD.py legacy/ 2>/dev/null
mv Lenet-new-SVRG.py legacy/ 2>/dev/null
mv Lenet-new-SGD.py legacy/ 2>/dev/null

echo "Moving old output files to legacy..."
mv *.txt legacy/ 2>/dev/null

echo "Creating results directory structure..."
mkdir -p results/logs
mkdir -p results/models
mkdir -p results/plots

echo "Creating placeholder files..."
touch results/logs/.gitkeep
touch results/models/.gitkeep
touch results/plots/.gitkeep

echo "Migration complete!"
echo ""
echo "Old files moved to: legacy/"
echo "New structure ready in: src/ and experiments/"
echo ""
echo "To run new experiments:"
echo "  python experiments/lenet_sgd.py"
echo "  python experiments/lenet_svrg.py"
echo "  python experiments/resnet_sgd.py"
echo "  python experiments/resnet_svrg.py"
