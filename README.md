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

## Limits

This is a course project. The model was trained on Tiny-GenImage only (ImageNet photos vs. 7
generators), so new generators, edited images, screenshots, upscaled images and heavy compression
can fool it. The score is a hint, not proof.
