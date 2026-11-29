# Where the photos go

Nothing in this folder except this README is ever committed (see `.gitignore`).

```
photos/
  me/                      photos of you, one subfolder per session (occasion)
    2019-08_holiday_norway/
    2023-05_office/
    2024-12_christmas/
    ...
  others/                  "hard negatives", one subfolder per person (with their consent)
    father/
    mother/
    uncle/
```

**Relatives are the most valuable negatives:** family resemblance is exactly where a face verifier makes
its errors, and LFW contains no one who looks like you. Use one folder per person, ideally 20–50 photos each
from several occasions. A photo showing you together with a relative can go in either folder; a later
step asks which detected face belongs to whom.

**A session** is one occasion: one day, place or event. Photos from the same session look alike,
so whole sessions go to training, validation or test (the same idea as the 30 frames of one traffic sign).
Folder names are free; a date prefix makes them easy to sort.

**Targets:** at least 80 photos in at least 10 sessions; better about 150 photos in 15 or more sessions,
with no session holding more than a quarter of all photos.

**Photos:**
- Normal photos are fine (JPG, PNG or HEIC). You don't need to crop them; the face detector finds the face.
- Your face should be at least about 100 × 100 px in the original photo.
- Group photos are fine; a later step asks which detected face is you.
- Spread the photos over years, light (indoor, outdoor, flash, backlight), angles up to about 45°,
  expressions, glasses and beard (if they apply), selfies and photos taken by others.

Run `python src/check_setup.py` to count photos per session and see what's still missing.
