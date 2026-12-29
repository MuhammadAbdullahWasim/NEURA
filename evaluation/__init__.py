"""
evaluation: Dice/IoU metrics, model comparison, and visualization.

Modules
-------
metrics    : Dice + IoU per region (WT, TC, ET) from numpy masks.
comparison : Baseline and nnU-Net evaluation on held-out patients; produces comparison table.
visualizer : Side-by-side plots of input FLAIR, predicted mask, and ground truth mask.
"""
