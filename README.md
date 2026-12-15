# AI image detector: web app

A small web app for the CNN from our project. Upload an image and it says whether the image looks
like a real photograph or AI-generated, with a probability.

## Run it

Python 3.10 or newer. No GPU needed (one image takes well under a second on a laptop CPU).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860 in the browser. To check images without the web page:
`python detector.py photo1.jpg photo2.png`.

## What the app does with an image

It repeats the preprocessing from training (`ai_image_detector_step3_retune.ipynb`) as closely as it can:

1. **Format.** All training images were RGB JPEGs at quality 96. A JPEG upload is used as is;
   any other format (PNG, WebP, ...) is saved once as JPEG quality 96 first.
2. **No resizing.** The model was trained on 224x224 crops at native resolution, because resizing
   destroys the pixel-level traces the detector relies on. The app takes up to 9 crops of
   224x224 on a 3x3 grid across the image. An image smaller than 224 px is used whole (the
   network is fully convolutional).
3. **Score.** P(AI-generated) is the softmax output for class 1 (0 = real, 1 = fake), averaged
   over the crops and over every checkpoint in `models/`. The label flips at 0.5.

## Files

| File | What it is |
|---|---|
| `app.py` | Gradio web page |
| `detector.py` | Model definition (copied from the notebook), checkpoint loading, preprocessing, prediction |
| `models/` | Trained weights (`*.pth`). Every file here is loaded and their predictions are averaged |
| `requirements.txt` | Python packages |

## Add the trained model (from Kaggle)

The final model is the Step 3 configuration: 2 convs per stage, global average pooling, linear head,
JPEG augmentation (p=0.5, q60-95), 20 epochs, OneCycle with peak LR 1e-3. Its checkpoints are named

```
step2_genimage_policyjpeg96_cps2_schedonecycle_seed0_ep20_jaug0.5q60-95_final.pth   (seed 0)
step2_genimage_policyjpeg96_cps2_schedonecycle_seed1_ep20_jaug0.5q60-95_final.pth   (seed 1)
step2_genimage_policyjpeg96_cps2_schedonecycle_seed2_ep20_jaug0.5q60-95_final.pth   (seed 2)
```

Use the `_final.pth` files (the test results in the report were computed with them), not `_best.pth`.
Each file is about 4.7 MB, so it can go straight into Git without Git LFS.

1. **Download from Kaggle.** Open the notebook on Kaggle, go to the version you saved with
   "Save Version", open its **Output** tab and download the file(s) above from `cifake_experiments/`.
   With the Kaggle CLI instead:
   `kaggle kernels output <kaggle-user>/<notebook-slug> -p kaggle_out` and pick the files from
   `kaggle_out/cifake_experiments/`.
   (Output only survives for saved versions. If you only ran an interactive session, download the
   files from the right-hand file panel before the session ends. They are also in the
   `cifake_experiments` folder on Google Drive if that copy is up to date.)
2. **Copy into the app.** Put the file in `models/`. Seed 0 alone is enough and is the model used for the
   report's figures. If you copy all three seeds, the app averages them (a small ensemble; slightly
   more stable, 3x the compute, still fast).
3. **Check it loads.** `python detector.py some_real_photo.jpg some_ai_image.png` should print
   `loaded 1 model(s)` and sensible predictions. A missing or wrong file fails here with a clear error.
4. **Commit it.** `git add models/*.pth && git commit -m "Add final detector weights"`.

## Limits

This is a course project. The model was trained on Tiny-GenImage only (ImageNet photos vs. 7
generators), so new generators, edited images, screenshots, upscaled images and heavy compression
can fool it. The score is a hint, not proof.
