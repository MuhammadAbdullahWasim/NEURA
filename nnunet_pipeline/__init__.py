"""
nnunet_pipeline: helpers for formatting, preprocessing, and training with nnU-Net v2.

Modules
-------
format_dataset   : converts BraTS 2021 folders to nnU-Net Dataset001_BraTS2021 structure.
run_preprocessing: runs nnUNetv2_plan_and_preprocess for fingerprint and plan generation.
run_training     : wraps the nnUNetv2_train CLI for 2D or 3D fullres plans.
"""
