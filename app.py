"""Web app: upload an image, get real vs AI-generated from the trained detector.

Run locally:  pip install -r requirements.txt && python app.py   (then open http://127.0.0.1:7860)
"""
import gradio as gr
from PIL import Image

from detector import load_models, predict

MODELS, MODEL_NAMES = load_models()

INTRO = """
# Real or AI-generated?
Upload a photo and the CNN from our project estimates whether it is a real photograph or AI-generated.
The model was trained on GenImage (ImageNet photos vs. 7 image generators such as Midjourney,
Stable Diffusion and ADM). It looks at the image at its native resolution, so no resizing is done.
"""

NOTE = """
**Keep in mind:** this is a course project, not a forensic tool. The model was trained on one dataset,
so images from other generators, heavy editing, screenshots, or strong compression can fool it.
Treat the score as a hint, not proof.
"""


def classify(path):
    if path is None:
        return None, ""
    r = predict(Image.open(path), MODELS)
    p = r['p_fake']
    w, h = r['size']
    where = (f"**{r['n_crops']}** native-resolution 224x224 crops of the {w}x{h} image"
             if min(w, h) >= 224 else f"the whole {w}x{h} image (smaller than one 224x224 crop)")
    details = (f"Averaged over {where} and **{r['n_models']}** trained model(s).  \n"
               f"Per-crop P(AI): {', '.join(f'{v:.2f}' for v in r['per_crop'])}")
    if r['reencoded']:
        details += ("  \nThe image was not a JPEG, so it was saved once as JPEG quality 96 first, "
                    "the same format as all training images.")
    return {'AI-generated': p, 'Real photo': 1 - p}, details


with gr.Blocks(title='AI image detector') as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type='filepath', label='Image', sources=['upload', 'clipboard'])
            btn = gr.Button('Check image', variant='primary')
        with gr.Column():
            out = gr.Label(num_top_classes=2, label='Prediction')
            info = gr.Markdown()
    gr.Markdown(NOTE)
    btn.click(classify, inp, [out, info])
    inp.upload(classify, inp, [out, info])

if __name__ == '__main__':
    demo.launch()
