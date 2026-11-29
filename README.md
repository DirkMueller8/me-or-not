# Me or not me: a face verification CNN

A hands-on face recognition project in PyTorch, using an NVIDIA RTX 4070 on Windows 11.
The question is binary: **is the person in this photo me?** Strangers come from the public
**Labeled Faces in the Wild (LFW)** dataset (13,000 faces of 5,700 people). Photos of me stay on my PC.

| Approach | Photos of me needed | False rejections (FRR) | False acceptances (FAR) |
|---|---|---|---|
| A. Pretrained FaceNet embeddings + centroid / logistic regression | 80–150 | test, adult photos: 1 of 33 (3.0%) / 2 of 33 | test: 1.76% / 1.43% of 3,928 strangers; 0 of 9 relatives |
| B. FaceNet fine-tuned | 300+ | [TBD] | [TBD] |

* **Part 1 – Training:** face detection and alignment, a pretrained face network (FaceNet) as feature extractor,
  a simple classifier on top, an honest session-based split, a threshold chosen for a target false acceptance rate.
* **Part 2 – Recognition:** check new photos from the command line or in a web app with webcam, with an occlusion heatmap.

Accuracy alone is misleading here: if 95% of test faces are strangers, always answering "not me" scores 95%.
The project therefore reports two error rates: how often I'm not recognised (FRR) and how often a stranger
is accepted as me (FAR).

## How it works

```mermaid
---
config:
  flowchart:
    wrappingWidth: 340
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD
    subgraph P1["<b>Part 1: Training and validation</b>"]
        direction TB
        A["<b>Photos of me</b><br/>photos/me/&lt;session&gt;/, 80–150 photos, 10+ sessions"]
        A2["<b>Strangers</b><br/>LFW download, 13.231 faces of 5.748 people"]
        A --> B["<b>MTCNN face detector</b><br/>find the face, crop to 160×160 px"]
        A2 --> B
        B --> C["<b>Split</b><br/>me: by session · strangers: by identity"]
        C -->|"training"| D["<b>FaceNet</b> (pretrained on VGGFace2)<br/>each face → 512 numbers (embedding)"]
        D --> F["<b>Centroid or logistic regression</b><br/>on the GPU-computed embeddings"]
        C -.->|"validation"| T["<b>Choose threshold</b><br/>at most 1% of strangers accepted"]
        F --> T
        T --> G[("<b>checkpoints/</b><br/>classifier + threshold (local only)")]
        G --> H["<b>evaluate.py</b><br/>test set, used once: FRR, FAR, mistakes"]
    end

    subgraph P2["<b>Part 2: Recognising new photos</b>"]
        direction TB
        V[("<b>validated model</b>")]
        J["<b>New photo</b><br/>file · upload · webcam"]
        J --> K["<b>Detect and align</b> every face"]
        K --> L["<b>FaceNet + classifier</b>"]
        V --> L
        L --> M{"score ≥ threshold?"}
        M -->|"yes"| N["<b>'Me'</b> + score + occlusion heatmap"]
        M -->|"no"| O["<b>'Not me'</b>"]
    end

    P1 ==>|"load"| P2
```

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
python src/check_setup.py
```

`facenet-pytorch` is installed without dependencies because its metadata pins an old PyTorch version;
the code runs on current versions. The first run downloads the pretrained FaceNet weights (about 110 MB).

## Part 1: train and validate

| Step | Command | What it does |
|---|---|---|
| 0 | `python src/check_setup.py` | GPU, face models, photo count per session |
| 1 | `python src/detect_faces.py` | detect and crop all faces in `photos/`, embed them; contact sheets to check; manual choices in `faces/choices.csv` |
| 2 | `python src/embed_lfw.py` | download LFW (checksum-verified), embed all stranger faces |
| 3 | `python src/train.py` | centroid and logistic regression; session vs. leaky splits; threshold for 1% FAR |
| 4 | `python src/evaluate.py` | final test, used once: FRR, FAR, relatives, exact confidence intervals |

> **What's in the repository:** the code only. Not included: photos, face crops, embeddings, model files and
> figures that show faces. Photos of a face are biometric data. `photos/README.md` explains where your own photos go.

## Part 2: recognise new photos

```powershell
python src/app.py                         # web app at http://127.0.0.1:7870: upload, paste or webcam
python src/predict.py path\to\photos      # command line: every face in every photo
```

Every face in the photo is found and checked; green boxes are "me", red boxes "not me", with the score.
An occlusion heatmap per face shows which regions the "me" score depends on. The threshold slider shows the
trade-off live. The app runs on `127.0.0.1:7870` only (no share link), with Gradio analytics switched off;
uploads are cached in `faces/.gradio_tmp` (gitignored) and deleted after an hour.

## Layout

```
src/config.py         paths, face-crop settings, split sizes, target FAR
src/check_setup.py    step 0: environment check and photo inventory
src/detect_faces.py   step 1: face detection, crops, embeddings, contact sheets
src/embed_lfw.py      step 2: stranger faces from LFW
src/dataset.py        loading and splits (session / identity)
src/train.py          step 3: classifiers, threshold, validation
src/evaluate.py       step 4: final test (FRR, FAR, relatives, confidence intervals)
src/article_figures.py extra figures: split comparison, occlusion vs Grad-CAM by face region
src/inference.py      Part 2: FaceVerifier (shared by CLI and app), occlusion map
src/predict.py        Part 2: command line
src/app.py            Part 2: Gradio web app with webcam
src/style.py          figures for the article
src/to_linkedin.py    converts the local article draft to LinkedIn-ready HTML
photos/me/<session>/  your photos (local only)
photos/test/<occasion>/ test photos of you, occasions not in photos/me/ (local only)
photos/others/<name>/ relatives, test only (local only)
article/figures/      result figures (local only while they show faces)
```
