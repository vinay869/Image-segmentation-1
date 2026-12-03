# Which decoder upsampling operator preserves object edges?
Konda Vinay, five-class semantic segmentation (0 background, 1 person, 2 car, 3 chair, 4 clock)

## What the notebook investigates
`Vinay-upsampling-edges.ipynb` trains a U-Net decoder on a ResNet-34 encoder three ways. The only thing I change between the three arms is the operator that doubles the resolution inside each decoder stage: bilinear interpolation followed by a 3 x 3 convolution (the baseline), a transposed convolution with kernel 2, and a transposed convolution with kernel 4. I ask whether that choice changes how closely the predicted outlines follow the reference outlines, measured with a per-class boundary F-score, and whether it changes region IoU.

Each arm is trained with seeds 801, 802 and 803. The split, the starting weights of all shared layers, the order of images, the crops, the loss, the optimiser and the evaluation are the same for every arm. Selection uses the validation split only, and the test split is scored after the selection file has been written. A torchvision LR-ASPP MobileNetV3 model, used as downloaded, is the pretrained comparator for person, car and chair.

## Data placement
The notebook looks in its working folder for `RMDS_segmentation_dataset_semA_2026.zip`, or for an extracted folder that contains `annotations.json` and the images. On Colab the working folder is `/content`. If the data is not there, Colab opens an upload dialog, and outside Colab the data cell stops with a message that says what is missing.

The Gemini images are read from a folder named `gemini` in the working folder, or from `Gemini-images.zip`, which holds the same ten images with `prompts.txt` and `provenance.txt`. On Colab the data cell asks for that zip at the start if neither is present, so the run does not stop later to wait for it. Cancelling the dialog skips the Gemini step.

## Running it on Colab
1. Open the notebook in Colab and choose a T4 GPU under Runtime, Change runtime type.
2. Upload the dataset zip and `Gemini-images.zip` to `/content`, or wait for the two upload dialogs.
3. Choose Run all. The cells are meant to run once from top to bottom in the order they appear.
4. When the last cell finishes, the browser downloads `vinay_evidence.zip`. Colab deletes session files when the runtime is recycled, so save the zip before closing the tab.

The expected runtime is printed by the timing cell in section 7, before the long training cell starts. It times a few updates and a few evaluated images for each arm on the GPU of the session and projects the total. In the saved run on a Tesla T4 it projected about 97 min, and the notebook printed 95 min for the whole run, of which training took 91 min.

`FRESH_START` in the first code cell is True by default, which deletes `vinay_run/` and `vinay_evidence.zip` from the working folder so that every output comes from the current run. After a disconnect, set it to False and choose Run all again. Finished runs whose stored configuration key equals the current one are then reused, and their saved per-epoch logs are printed again.

Any setting in the first code cell can be replaced through an environment variable named `VINAY_` plus the setting in capitals. For a short rehearsal I use, for example, `VINAY_EPOCHS=2`, `VINAY_SEEDS=801`, `VINAY_MAX_UPDATES_PER_EPOCH=3` and `VINAY_BOOT_REPS=50`. Outside Colab, install the packages in `requirements.txt` first and set `VINAY_WORKERS=0` on systems that do not fork worker processes.

## Files in this folder
`Vinay-upsampling-edges.ipynb` is the whole study. `vinay_upsampling.py` is the network definition; the notebook writes this file itself, and the copy here is the same text, kept so that a saved checkpoint can be loaded without the notebook. `requirements.txt` lists the packages the code imports. `gemini/` and `Gemini-images.zip` hold the Gemini images, their prompts and how they were generated.

## What the run writes
Everything goes to `vinay_run/`, and the last cell zips that folder as `vinay_evidence.zip`.

| File | Content |
|---|---|
| `settings.json`, `environment.json` | every setting of the run; package versions, device and GPU name |
| `audit.json` | annotation decoding audit: formats, overlaps, category mapping |
| `split.json` | image IDs of the training, validation and test splits and the per-split class table |
| `eda.json` | training-split statistics, including the boundary tolerance in pixels |
| `parameters.json` | parameter counts per arm and the output shape |
| `timing.json` | timing pilot, projected and actual minutes |
| `runs/<arm>-<seed>/history.json` | per-epoch loss and validation scores with the configuration key |
| `runs/<arm>-<seed>/val_best.npz`, `val_confusion.csv` | per-image and summed validation confusion matrices at the kept epoch |
| `runs/<arm>-<seed>/test.npz`, `test_confusion.csv` | per-image test confusion matrices, boundary counts and checkerboard values; summed 5 x 5 test confusion matrix |
| `runs/<arm>-<seed>/best.pt` | checkpoint of the kept epoch (only the selected run's checkpoint is put in the zip) |
| `validation_per_run.csv`, `selection.json` | per-class validation IoU per run; the selected arm, seed and checkpoint |
| `test_metrics.csv`, `test_table.csv`, `checkerboard.csv` | test scores per run; seed mean and sample SD per class and arm; checkerboard index per run |
| `bootstrap.csv` | paired image-level bootstrap of each transposed arm against the baseline |
| `hypothesis_facts.csv`, `per_class_facts.csv`, `image_level_facts.csv`, `clock_facts.csv`, `test_per_image.csv` | the fact tables printed after the test tables |
| `comparator.json` | scores of the pretrained comparator beside the selected arm |
| `predictions/` | demonstration input, its label map and overlay |
| `gemini/`, `gemini_shares.csv` | label map and overlay for every Gemini image; predicted class shares per image |
| `figures/` | decoding examples, closest pairs, EDA, augmented samples, learning curves, test scores by class, boundary panels, probability zoom, Gemini grid |
| `vinay_upsampling.py`, `manifest.csv` | copy of the network module; list of the packed files with sizes |

## Inference on a new image
After the notebook has run, add a cell with `rgb, labels = segment_image("photo.jpg")`. The function applies the evaluation resize and normalisation, returns a label map with values 0 to 4 at the photo's own height and width, and saves `photo-mask.png` and `photo-overlay.png` (the prediction over the image with the class legend) in `vinay_run/predictions/`.

The selected checkpoint can also be used without training again. Unzip `vinay_evidence.zip`, and from the folder that then contains `vinay_run/` run:

```python
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, "vinay_run")
from vinay_upsampling import EdgeUNet

choice = json.load(open("vinay_run/selection.json"))
ck = torch.load("vinay_run/" + choice["checkpoint"], map_location="cpu", weights_only=True)
model = EdgeUNet(ck["kind"], len(ck["classes"]), pretrained=False)
model.load_state_dict(ck["state_dict"])
model.eval()

rgb = np.asarray(ImageOps.exif_transpose(Image.open("photo.jpg")).convert("RGB"))
small = np.asarray(Image.fromarray(rgb).resize((ck["side"], ck["side"]), Image.BILINEAR), np.float32) / 255
x = torch.from_numpy((small - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).float().permute(2, 0, 1)[None]
with torch.no_grad():
    logits = F.interpolate(model(x), size=rgb.shape[:2], mode="bilinear", align_corners=False)
labels = logits.argmax(1)[0].numpy().astype(np.uint8)
Image.fromarray(labels).save("photo-mask.png")
```
