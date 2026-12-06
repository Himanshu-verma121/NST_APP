# Neural Style Transfer | AdaIN

<p align="center">
  <strong>Transform the visual style of an image while preserving its content.</strong><br>
  A Flask application powered by PyTorch and Adaptive Instance Normalization (AdaIN).
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/Computer%20Vision-Image%20Generation-6C63FF" alt="Computer Vision">
</p>

---

## Live Demo

[Open Neural Style Transfer](https://nst-app-1.onrender.com/#)

## Demo & Screenshots

The live application is available above. Screenshots can be added to `docs/images/` using the filenames below.

| Screen | Screenshot file |
|---|---|
| App Home | `docs/images/app-home.png` |
| Content And Style Upload | `docs/images/content-and-style-upload.png` |
| Stylized Output | `docs/images/stylized-output.png` |
| Style Strength Control | `docs/images/style-strength-control.png` |

> **Screenshot setup:** Create the `docs/images/` folder if it does not exist, add the screenshots using these exact filenames, and then embed them here with Markdown image links. No screenshot image files are currently present in this repository's tracked image assets for this demo section.

## Overview

Neural Style Transfer (NST) combines the content of one image with the artistic appearance of another. This project implements an **AdaIN-based style transfer pipeline** and provides a web interface for uploading images and controlling the strength of the style.

The application uses a VGG-based encoder to extract feature representations, applies Adaptive Instance Normalization to align the content feature statistics with the style features, and reconstructs the stylized image through a trained decoder.

## Features

- Upload a content image and a reference style image
- Generate a stylized result using AdaIN
- Adjust style strength with the alpha parameter
- Preview the content, style, and generated output
- Run inference on CPU or CUDA when available
- Train the decoder with content and style losses

## Architecture

```mermaid
flowchart LR
    A[Content Image] --> C[VGG Encoder]
    B[Style Image] --> D[VGG Encoder]
    C --> E[Content Features]
    D --> F[Style Features]
    E --> G[AdaIN]
    F --> G
    G --> H[Alpha Blend]
    E --> H
    H --> I[Trained Decoder]
    I --> J[Stylized Image]
```

AdaIN aligns the channel-wise mean and standard deviation of content features with those of the style features. The alpha value blends the transformed features with the original content features before decoding.

## Tech Stack

| Area | Technology |
|---|---|
| Deep learning | PyTorch, Torchvision |
| Feature encoder | VGG-based encoder |
| Style transfer | Adaptive Instance Normalization (AdaIN) |
| Image processing | Pillow |
| Web application | Flask, Flask-WTF, Bootstrap |
| Model training | PyTorch, Adam optimizer |

## Project Structure

```text
NST_APP/
├── app.py
├── train.py
├── requirements.txt
├── utils/
│   ├── models.py
│   └── utils.py
├── templates/
│   └── index.html
├── content_data/
├── style_data/
├── examples/
└── experiment/
    └── test_run/
        └── decoder_2.pth
```

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Himanshu-verma121/NST_APP.git
cd NST_APP

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add the VGG checkpoint

The encoder loads a pretrained VGG checkpoint from the project root. Place the compatible `vgg_normalised.pth` file in the root directory before starting the application.

The inference code also loads the decoder checkpoint from:

```text
experiment/test_run/decoder_2.pth
```

### 3. Run the application

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000).

## Training

The training script learns the decoder while keeping the VGG encoder frozen. It uses content and style images from separate directories and saves experiment checkpoints under `experiment/<experiment-name>/`.

```bash
python train.py --content_dir ./content_data --style_dir ./style_data --vgg ./vgg_normalised.pth --experiment my_run
```

Training arguments include image sizes, batch size, learning rate, epoch count, content/style loss weights, and checkpoint paths. See `python train.py --help` for the available options.

## Style Strength

The alpha parameter controls the blend between the AdaIN-transformed features and the original content features:

- `alpha = 0`: preserve the content features
- `alpha = 1`: use the fully AdaIN-transformed features
- Values between 0 and 1: blend content preservation with style transfer

## Notes

- The project expects compatible pretrained VGG and decoder weights.
- GPU acceleration is used when CUDA is available; CPU inference is also supported.
- Use images you have permission to process and share.
