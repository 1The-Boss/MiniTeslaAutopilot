# Mini Tesla Autopilot

A notebook-based road-scene segmentation project. It trains a model on Comma10k images and masks, then applies the model to dashcam video to create a color-coded segmentation overlay.

> **Scope:** This project performs visual segmentation only. It does not steer, brake, control a vehicle, or provide a safety-tested autonomous-driving system.

## What it segments

The model predicts five pixel classes:

| Class | Meaning |
| --- | --- |
| `road` | Road surface |
| `lane` | Lane markings |
| `my_car` | Ego vehicle |
| `undrivable` | Areas not suitable for driving |
| `movable` | Movable objects |

The training notebook builds a U-Net with a RegNetY-004 encoder by default. Training supports full and half input resolutions, image augmentation, validation metrics, and checkpoints. The video notebook adds predicted masks to video frames and offers temporal smoothing.

## Repository contents

| Path | Description |
| --- | --- |
| `train.ipynb` | Dataset setup, model and training implementation, and recorded experiments |
| `train_lib.ipynb` | Reusable model, preprocessing, and dataset code imported by the video notebook |
| `video.ipynb` | Loads a trained or reference model and writes segmentation overlays for videos |
| `dataset/imgs/` | Comma10k road-scene images (9,888 files) |
| `dataset/masks/` | Corresponding segmentation masks (9,888 files) |
| `run_charts/` | Saved experiment visualizations |

The project is notebook-first; it does not currently include a standalone Python package, command-line entry point, or dependency lockfile.

## Getting the repository and dataset

The image files are stored using [Git LFS](https://git-lfs.com/). Install Git LFS before cloning so the image files are downloaded rather than left as pointer files:

```bash
git lfs install
git clone https://github.com/1The-Boss/MiniTeslaAutopilot.git
cd MiniTeslaAutopilot
git lfs pull
```

The training notebook also contains a cell that downloads the `imgs` and `masks` folders from [commaai/comma10k](https://github.com/commaai/comma10k) into `/content/c10k`. By default, its training function uses that path. To train from the dataset already in this repository instead, set the training data path to the repository's `dataset/` directory and pass it with `--data`.

## Training

The notebooks use Google Colab APIs for Drive mounting and are set up for a Colab runtime. For GPU training, select a GPU runtime in Colab.

For a compatible Python environment, install the listed Python dependencies with:

```bash
pip install -r requirements.txt
```

`google.colab` is provided by Colab itself and is not a pip dependency. In Colab, PyTorch is commonly preinstalled; the notebook setup cell installs the project's main additional packages.

1. Open `train.ipynb` in Colab.
2. Run the dataset setup cells, or configure the notebook to use the repository's `dataset/` directory.
3. Run the setup and definition cells in order. The notebook installs `segmentation-models-pytorch`, `opencv-python-headless`, and `albumentations`; it also uses PyTorch, timm, NumPy, and Matplotlib.
4. Run an experiment cell, adjusting its data and output paths if needed.

The recorded experiments call the training function with settings such as:

```python
main([
    "--encoder", "regnet",
    "--epochs", "10",
    "--small",
    "--batch", "16",
    "--lr", "6e-4",
    "--aug",
    "--cache", "/content/cache",
    "--out", "/content/drive/MyDrive/MiniTeslaAutopilot/run1",
])
```

Remove `--small` to use the default higher resolution. The function also accepts `--data` to select the dataset directory. Training writes the best and last checkpoints, a CSV history, and a training-curve image into the selected output directory. A CUDA GPU is used when available; CPU execution is supported but will be slower.

The notebook includes a Hugging Face login cell. If that cell requires authentication, configure an `HF_TOKEN` Colab secret rather than placing a token in the notebook.

## Video inference

`video.ipynb` imports model and preprocessing definitions from `train_lib.ipynb`. Open both notebooks in the same project directory, update the `%cd` path near the top of `video.ipynb` to that directory, and run the setup and function-definition cells. Then call `main` with a video and a trained checkpoint:

```python
main([
    "--video", "/content/input.mp4",
    "--weights", "/content/drive/MyDrive/MiniTeslaAutopilot/run1/best_regnet.pt",
    "--encoder", "regnet",
    "--out", "/content/overlay.mp4",
    "--smooth", "0.6",
])
```

Use the same encoder and resolution settings as the checkpoint was trained with; add `--small` for a checkpoint trained with the half-resolution option. The output path must be different from the input video path.

The notebook also supports the hosted reference model instead of local weights:

```python
main([
    "--video", "/content/input.mp4",
    "--reference",
    "--out", "/content/reference_overlay.mp4",
])
```

`--max-frames` can limit a run for testing, and `--profile` reports timing for video-processing stages. Generated overlays are written to the path passed with `--out`.

## Notes

- Checkpoints and source videos are not included in the repository; generate or provide them separately.
- Training and inference are experimental and have not been documented or validated for real-world vehicle control.
- Review the dataset's terms and the model/checkpoint terms before redistributing data or model outputs.
