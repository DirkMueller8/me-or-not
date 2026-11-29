# Me or not me: a face verification CNN

A hands-on face recognition project in PyTorch, using an NVIDIA RTX 4070 on Windows 11.
The question is binary: **is the person in this photo me?** Strangers come from the public
**Labeled Faces in the Wild (LFW)** dataset (13,000 faces of 5,700 people). Photos of me stay on my PC.

| Approach | Photos of me needed | False rejections (FRR) | False acceptances (FAR) |
|---|---|---|---|
| A. Pretrained FaceNet embeddings + logistic regression | 80–150 | [TBD] | [TBD] |
| B. FaceNet fine-tuned | 300+ | [TBD] | [TBD] |

* **Part 1 – Training:** face detection and alignment, a pretrained face network (FaceNet) as feature extractor,
  a simple classifier on top, an honest session-based split, a threshold chosen for a target false acceptance rate.
* **Part 2 – Recognition:** check new photos from the command line or in a web app with webcam, with a Grad-CAM heatmap.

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
        A2["<b>Strangers</b><br/>LFW download, 6.000 faces · optional hard negatives"]
        A --> B["<b>MTCNN face detector</b><br/>find the face, align the eyes, crop to 160×160 px"]
        A2 --> B
        B --> C["<b>Split</b><br/>me: by session · strangers: by identity"]
        C -->|"training"| D["<b>FaceNet</b> (pretrained on VGGFace2)<br/>each face → 512 numbers (embedding)"]
        D --> F["<b>Logistic regression</b> on the GPU-computed embeddings"]
        C -.->|"validation"| T["<b>Choose threshold</b><br/>at most 0.1% of strangers accepted"]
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
        M -->|"yes"| N["<b>'Me'</b> + score + Grad-CAM heatmap"]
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
| 1 | *planned:* `python src/detect_faces.py` | detect, align and cache all faces; contact sheet to check them |
| 2 | *planned:* `python src/embed.py` | download LFW, compute FaceNet embeddings |
| 3 | *planned:* `python src/train.py [--split session\|random]` | classifier, threshold on validation |
| 4 | *planned:* `python src/evaluate.py` | FRR, FAR, mistakes, leak comparison |

> **What's in the repository:** the code only. Not included: photos, face crops, embeddings, model files and
> figures that show faces. Photos of a face are biometric data. `photos/README.md` explains where your own photos go.

## Part 2: recognise new photos

*Planned:* `predict.py` (command line) and `app.py` (Gradio web app with webcam and Grad-CAM).

## Layout

```
src/config.py         paths, face-crop settings, split sizes, target FAR
src/check_setup.py    step 0: environment check and photo inventory
src/style.py          figures for the article
src/to_linkedin.py    converts the local article draft to LinkedIn-ready HTML
photos/me/<session>/  your photos (local only)
photos/others/<name>/ optional hard negatives (local only)
article/figures/      result figures (local only while they show faces)
```
