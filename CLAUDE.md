# me-or-not: face verification CNN + LinkedIn article

Learning project: binary face verification ("is this person me?") with PyTorch on anRTX 4070 / Windows 11.
Sister project of conv-net (traffic signs). The end product is a LinkedIn article(`article/linkedin_article.md`) built incrementally alongside the code. The author is
an informed layman:explain concepts plainly.

## Environment
- Python 3.12 venv in `.venv` (system default is 3.14, don't use it). Run scripts as
  `.\.venv\Scripts\python src\<script>.py` from the project root.
- PyTorch CUDA wheel from `https://download.pytorch.org/whl/cu130`, then `pip install 
-r requirements.txt`,
  then `pip install --no-deps facenet-pytorch` (its metadata pins an old torch).      
- Windows: every script using DataLoader workers needs the `if __name__ ==
"__main__":` guard.                                                                   
  Don't use `torch.compile`.
                                                                                      
## Pipeline
- MTCNN detects and aligns faces (160×160 crops) → InceptionResnetV1 (VGGFace2) gives 
512-d embeddings
  → logistic regression → threshold chosen on validation for `target_far` (config).   
- Approach A (frozen embeddings) first; fine-tuning (approach B) only as a comparison.
- Author's photos: `photos/me/<session>/`. Strangers: LFW. Relatives / hard negatives: `photos/others/<person>/`.
- All settings live in `src/config.py`. Figures go to `article/figures/` via `style.save()`.
## Rules that matter
- Split the author's photos by **session** (folder), never at random; strangers andrelatives by **identity**.
  Same lesson as the track split in conv-net.- Report FRR and FAR with test-set sizes, not accuracy alone (class imbalance).
- The test set is only for final reporting, never for choosing the threshold or themodel.
- The classifier sees only the aligned face crop, never background or clothes.
## Privacy- Photos, face crops, embeddings, classifiers and any figure showing a face are
biometric data:  they never leave this PC and are never committed. `.gitignore` enforces this.
- Never upload photos or embeddings to any external service.
- Relatives and other hard negatives only with their consent.

## Article
- Formal, scientific tone. Only use numbers measured in this repo; mark open parts `[TBD]`.
  Re-check claims against the JSON outputs in `checkpoints/` before writing them.
- Figure style: white background, fixed palette from `style.py`, direct labels, one claim per title.
  No faces in published figures unless the author decides otherwise.  
  