# Hosting NEURA on a Hugging Face Space

A free CPU Space runs the full web app, including the 3D viewer and both
models. Without a GPU each model takes a few minutes per scan, and the
progress page shows each step while it runs.

1. Publish the weights as a GitHub release first:
   `python scripts/export_release_weights.py`, then
   `gh release create v1.0 release/* --title "NEURA v1.0 weights"`.
2. Create a new Space with the **Docker** SDK.
3. Push this repository to the Space, with this block at the top of the
   Space's `README.md` (Spaces read their settings from it):

   ```yaml
   ---
   title: NEURA brain tumor segmentation
   emoji: 🧠
   colorFrom: blue
   colorTo: gray
   sdk: docker
   app_port: 7860
   license: mit
   short_description: Glioma segmentation on BraTS 2021 MRI with nnU-Net and a 3D viewer
   ---
   ```

4. In the Space settings, add the secrets `NEURA_SECRET_KEY` and
   `NEURA_ADMIN_PASSWORD`.
5. The three demo patients in `flask_app/demo_cases/` are copied into the image.
   Add the `.nii.gz` files to the Space repository with Git LFS, and keep
   `flask_app/demo_cases/README.md`, which holds the credit the data licence
   asks for.

The Space sleeps after inactivity and its disk is wiped on restart, so case
results do not persist there. That is expected for a demo.
