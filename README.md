# CS231n Spring 2026 Assignment 3

AI-assisted worked solution for independent study, based on the
[official assignment](https://cs231n.github.io/assignments2026/assignment3/).

## Downloads

The [GitHub release](https://github.com/mohui666/cs231n-2026-assignment3/releases/tag/assignment3-2026-12-03) contains the complete code ZIP and the PDF with all notebook outputs. The ZIP includes the trained weights and the 99-frame DINO segmentation video.

## Notebooks

| Exercise | Notebook | Experiments |
| --- | --- | --- |
| Q1 | `Transformer_Captioning.ipynb` | Decoder attention, COCO captioning, and CIFAR-10 Vision Transformer |
| Q2 | `Self_Supervised_Learning.ipynb` | SimCLR augmentation and loss, continued contrastive training, weighted k-NN and linear evaluation |
| Q3 | `DDPM.ipynb` | Diffusion and U-Net sanity checks, plus matched-seed emoji sampling with the course checkpoint |
| Q4 | `CLIP_DINO.ipynb` | CLIP zero-shot classification and retrieval, DINO attention and patch features, and segmentation on DAVIS |

The notebooks include the outputs from their Windows runs on an NVIDIA GeForce
RTX 4060 Laptop GPU. The ViT test evaluation uses all 10,000 CIFAR-10 test images.
The SimCLR comparison trains with 5,000 labeled training images. Both linear
evaluation runs freeze the backbone parameters. DINO trains its head on frame
40 of the DAVIS `soapbox` sequence. Its full-sequence mean includes that frame.
The segmentation video shows the ground truth on the left and predictions on
the right.

## Reproduce

In a Python 3.10 environment, install a matching PyTorch and torchvision pair
using the [PyTorch installer](https://pytorch.org/get-started/locally/). The
verified run used PyTorch 2.8.0+cu126 and torchvision 0.23.0+cu126.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps thop==0.1.1.post2209072238
python -m pip install --no-deps "https://codeload.github.com/openai/CLIP/zip/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
python -m jupyter lab
```

Open the notebooks from the directory containing this README and run each
from the top. Their data setup cells fetch the course COCO caption features,
CIFAR-10, the initial SimCLR weights, the emoji data and the course DDPM
checkpoint. CLIP ViT-B/32 and DINO ViT-S/8 weights download on first use. The
DAVIS setup fetches the original frames and annotations for the assigned
sequence, which is index 7 in the course's TFDS order. The ZIP includes the
cached public COCO photos that appear in the outputs, and their sources are
recorded in `cs231n/notebook_images/coco_examples/`.

## Run artifacts

- `cs231n/saved/caption_transformer.pt` and `cs231n/saved/cifar10_vit.pt`
- `pretrained_model/trained_simclr_model.pth`
- `cs231n/saved/dino_soapbox_head.pt` and `cs231n/saved/dino_res.mp4`

DDPM sampling uses the official Stanford checkpoint at step 70,000.
CLIP and DINO use the official OpenAI and Meta checkpoints. The segmentation
weights in the ZIP are for the trained DINO head.
