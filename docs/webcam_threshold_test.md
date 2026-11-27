# Webcam threshold test (issue #22)

**Goal:** evaluate `recognition.threshold` for the demo model (triplet v4 mask, cosine) using real webcam attempts, and compare it with the dataset ROC threshold (FPR = 1%: **0.33507**). The current app config uses **0.50** as the final webcam-tested threshold.

**Time:** about 10 minutes per person, on your own laptop and webcam.
**Privacy:** only embeddings are saved, never face images.

You will do 6 steps. The commands are for **Windows PowerShell**. Everything in `<angle brackets>` is something you replace with your own value.

---

## Part 1: Each team member (steps 1 to 6)

### Step 1. Open the project in PowerShell (if you already have smarttend)

Open PowerShell, go to the repo folder and activate the environment:

```powershell
cd C:\Users\<your_windows_name>\Documents\GitHub\Testing-Facial-Recognition-with-Emotion-and-Liveness
conda activate smartattend
```

Example (what it looks like for Hung):

```powershell
cd C:\Users\hungt\Documents\GitHub\Testing-Facial-Recognition-with-Emotion-and-Liveness
conda activate smartattend
```

The prompt should now start with `(smartattend)`.

### Step 2. Get the script

Put `webcam_threshold_test.py` into the repo's `scripts` folder:

- If Hung has already pushed it to GitHub: run `git pull`.
- Otherwise: copy the file Hung sent you into `scripts\`.

Check that it is there:

```powershell
dir scripts\webcam_threshold_test.py
```

### Step 3. Download the model (triplet v4 mask) from Google Drive

You need **two files**, both in the same Drive folder (.../weights/recognition):

| File | What it is |
|---|---|
| `triplet_v4_mask_best.pth` | the model weights |
| `triplet_v4_mask_best.json` | the model settings. The program refuses to run without it |

Where they are on Drive:

```
My Drive  >  smartattend_tv1  >  weights  >  recognition
```

How to download:

1. Open Google Drive in your browser and go to the folder above.
2. Click `triplet_v4_mask_best.pth`, then hold Ctrl and click `triplet_v4_mask_best.json`.
3. Right-click, choose **Download**. If Drive gives you a `.zip`, unzip it.
4. If you cannot see the folder, ask Hung to share `smartattend_tv1` with you.

Everyone must use **exactly these files**, otherwise the results cannot be compared. If your browser renamed a file (for example `triplet_v4_mask_best (1).pth`), rename it back.

### Step 4. Put the model in the project

Create a folder for the weights inside the repo and move both files into it:

```powershell
mkdir weights\recognition
```

Move `triplet_v4_mask_best.pth` and `triplet_v4_mask_best.json` from your Downloads folder into this new `weights\recognition` folder (drag and drop in File Explorer is fine). Check:

```powershell
dir weights\recognition
```

You must see both files:

```
triplet_v4_mask_best.json
triplet_v4_mask_best.pth
```

**Do not commit these files to git.** They stay on Drive.

### Step 5. Enroll yourself (5 shots)

First choose your **code**: a short name with no spaces, for example your first name in lowercase (`minh`, `lan`, `kien`). Use the same code in steps 5 and 6. Each person needs a different code.

Command (replace `minh` with your code):

```powershell
python scripts/webcam_threshold_test.py enroll --code minh --weights weights\recognition\triplet_v4_mask_best.pth
```

A window with your webcam opens:

1. Click once on the video window so it can receive key presses.
2. Look at the camera at about arm's length, in normal light. A **green box** around your face and a small face picture in the top-right corner mean it sees you.
3. Press **SPACE** 5 times, with a slightly different expression or head position each time.
4. Look at your own face, not a photo or a screen.

Keys: **SPACE** = capture, **BACKSPACE** = undo the last shot, **Q** = stop early (saves only what was captured).

The window closes by itself after 5 shots and the terminal prints:

```
Saved 5 embeddings (0 no-face presses) -> results\webcam_test\enroll\minh.npz
```

(The yellow `NO FACE detected` message on the window means nothing was captured: move closer or add light and press SPACE again. Some warnings about TensorFlow, `Feedback manager` or `SymbolDatabase` appear in the terminal. They are harmless.)

### Step 6. Make 20 recognition attempts

Same command, with `attempts` instead of `enroll`:

```powershell
python scripts/webcam_threshold_test.py attempts --code minh --weights weights\recognition\triplet_v4_mask_best.pth
```

Each SPACE press is one attempt, and the window closes after 20. Make them realistic:

- change the distance (some near, some at arm's length or further)
- turn or tilt your head a little (no extreme profile)
- change the lighting for a few shots (near a window, a dimmer spot)
- glasses on or off, if you normally switch
- step out of the frame and come back for some of them

Do not press Q unless you must stop. When it finishes you see:

```
Saved 20 embeddings (1 no-face presses) -> results\webcam_test\attempts\minh.npz
```

### Send your 2 files to Hung

```
results\webcam_test\enroll\<your_code>.npz
results\webcam_test\attempts\<your_code>.npz
```

That is all you have to do. Part 2 is for the person who runs the analysis.

---

## Part 2: Hung only (after everyone has sent their files)

1. Put every member's `enroll\*.npz` into `results\webcam_test\enroll\` and every `attempts\*.npz` into `results\webcam_test\attempts\`. Keep the file names as they are (`minh.npz` in both folders for the same person).
2. Run:

```powershell
python scripts/webcam_threshold_test.py analyze --threshold 0.33507
```

It needs at least 2 enrolled people. It does not need a webcam. Optional: `--max-far 0.01` sets the allowed wrong + unknown-accepted rate (default 1%).

### What you get (in `results\webcam_test\`)

| File | Content |
|---|---|
| `threshold_sweep.csv` | the four rates for every threshold from 0.00 to 0.80 |
| `webcam_threshold_sweep.png` | the same rates as a figure |
| `attempts_log.csv` | one row per attempt with its score against every enrolled person |

The terminal also prints the score ranges, a table, and a cross-check against the real `FaceDatabase.identify()`. The cross-check line should say `matches`.

### How the rates are measured

| Rate | Meaning |
|---|---|
| correct match | best template is the right person and score >= threshold |
| wrong person | score >= threshold but the best template is someone else |
| missed | score < threshold (a known person is rejected) |
| unknown accepted | leave-one-out: the attempt of member X is scored against everyone's template **except X**, as if X were not enrolled. It counts if the best remaining score is still >= threshold |

Limits to mention in the report:

- The unknown test only has the other enrolled members' templates (for example 3), so it understates the rate for a larger company database.
- With about 80 attempts, 1% is less than one event, so "within 1%" really means "zero bad accepts".
- The printed "lowest threshold" line is a **floor**. The dataset threshold 0.33507 is not automatically the deployed threshold; select and document the app threshold from the webcam results.
- In the current 40-attempt, two-person sample, threshold 0.50 gives 57.5% correct, 32.5% wrong-person, 10% rejected and 85% leave-one-out unknown accepted. The strict 1% false-accept sweep picks 0.80, but that only correctly matches 10% of known attempts. The app keeps 0.50 for demo usability; neither choice is production-validated by this small sample.

### Commit the result

Set `recognition.threshold` in `configs/config.yaml` and write the source in the commit message:

```
recognition.threshold = 0.50 (triplet_v4_mask cosine; 40 attempts, 2 people: correct 57.5%, wrong 32.5%, rejected 10%, leave-one-out unknown accepted 85%; provisional demo setting)
```

Keep `results/webcam_test/` for the report (the CSV and the figure are the evidence).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Recognition weights not found` | The `--weights` path is wrong. Run `dir weights\recognition` and use the exact file name you see. |
| `... .json is missing` | Put `triplet_v4_mask_best.json` in the same folder as the `.pth`. |
| `Nothing captured, nothing saved.` | Q was pressed or the window was closed before any shot. Run again, click the video window first, then press SPACE. |
| SPACE does nothing | The video window does not have focus. Click on it. |
| `NO FACE detected` | Move closer (faces under 60 px are ignored), face the camera, add light. |
| Black or wrong camera | Add `--camera 1` (or 2) at the end of the command. |
| `analyze` says it skipped someone's attempts | The attempts file has no matching enrolment file. The `--code` must be identical in steps 5 and 6. |
| `conda activate` is not recognised | Open "Anaconda Prompt" (or run `conda init powershell`, then reopen PowerShell). |