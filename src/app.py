"""Part 2: local web app. Upload, paste or take a webcam photo; every face is checked: me or not me?

    python src/app.py                    # then open http://127.0.0.1:7870
    python src/app.py --method logreg

Privacy: the app listens on 127.0.0.1 only (no share link), Gradio analytics are off,
uploads are cached in faces/.gradio_tmp (gitignored) and deleted after an hour.
"""
import argparse
import os

from config import CFG

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["GRADIO_TEMP_DIR"] = str(CFG.faces_dir / ".gradio_tmp")

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from inference import OCC_PATCH, OCC_SCALE, FaceVerifier  # noqa: E402

PORT = 7870   # fixed, so it never collides with the traffic-sign app from conv-net (Gradio default 7860)

# Colour bar for the occlusion map (matplotlib's JET colour map on the fixed scale OCC_SCALE)
HEATMAP_LEGEND = f"""
<div style="max-width:520px;margin:4px 0 0 4px;font-size:0.9em">
  <div style="height:14px;border-radius:3px;
       background:linear-gradient(to right,#00007f,#0000ff,#007fff,#00ffff,#7fff7f,#ffff00,#ff7f00,#ff0000,#7f0000)"></div>
  <div style="display:flex;justify-content:space-between;margin-top:2px">
    <span>covering this area does not lower the score</span>
    <span>lowers it by {OCC_SCALE:.2f} or more</span>
  </div>
  <div style="margin-top:4px;opacity:0.75">Measured by covering one {OCC_PATCH} px square of the face at a time with grey.
    The scale is the same for every face, so colours can be compared between faces.</div>
</div>
"""


ZOOM_OUT = 3   # heatmap shown at 1/3 of the gallery tile, so the 160 px crop is not blown up


def zoom_out(img: Image.Image, factor=ZOOM_OUT):
    """Centre the image on a transparent canvas `factor` times as large: the gallery scales the whole
    canvas to the tile, so the face itself appears `factor` times smaller."""
    canvas = Image.new("RGBA", (img.width * factor, img.height * factor), (0, 0, 0, 0))
    canvas.paste(img.convert("RGBA"), ((canvas.width - img.width) // 2, (canvas.height - img.height) // 2))
    return canvas


def build_ui(v: FaceVerifier):
    def check(img, threshold):
        if img is None:
            return None, [], "Upload a photo or take one with the webcam."
        v.threshold = threshold
        results, ms = v.verify(img)
        if not results:
            return img, [], f"### No face found\n({ms:.0f} ms)"
        gallery = [(zoom_out(v.occlusion(r)), f"face {i}: {'me' if r.is_me else 'not me'}, score {r.score:.2f}")
                   for i, r in enumerate(results, 1)]
        n_me = sum(r.is_me for r in results)
        head = "### It's you" if n_me == 1 and len(results) == 1 else \
            "### Not you" if n_me == 0 and len(results) == 1 else \
            f"### {len(results)} faces, {n_me} recognised as you"
        lines = [head, ""]
        for i, r in enumerate(results, 1):
            note = " · small face, less reliable" if r.face_px < 100 else ""
            lines.append(f"* **Face {i}:** {'me' if r.is_me else 'not me'}, "
                         f"score {r.score:.2f} (threshold {threshold:.2f}){note}")
        lines.append(f"\n{ms:.0f} ms on {v.device.type.upper()}")
        return v.annotate(img, results), gallery, "\n".join(lines)

    lo, hi = (0.0, 1.0) if v.method == "centroid" else (-5.0, 5.0)
    with gr.Blocks(title="Me or not me", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# Me or not me?\nUpload, paste or take a photo. Every face is found and compared with "
                    "my average face. Runs locally; nothing leaves this PC.")
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Image(type="pil", image_mode="RGB", label="Photo",
                               sources=("upload", "webcam", "clipboard"), height=420)
                thr = gr.Slider(lo, hi, value=v.threshold, step=0.01,
                                label="Threshold (higher = stricter: fewer strangers accepted, more of my photos "
                                      "rejected)")
                btn = gr.Button("Check", variant="primary")
            with gr.Column(scale=3):
                verdict = gr.Markdown()
                out = gr.Image(label="Result (green = me, red = not me)", height=420)
        gallery = gr.Gallery(label="Occlusion map: which face regions the 'me' score depends on", columns=4, height=380,
                             object_fit="contain", preview=False)
        gr.HTML(HEATMAP_LEGEND)
        btn.click(check, [inp, thr], [out, gallery, verdict])
        inp.change(check, [inp, thr], [out, gallery, verdict])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="centroid", choices=["centroid", "logreg"])
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    v = FaceVerifier(args.method, threshold=args.threshold)
    build_ui(v).launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
