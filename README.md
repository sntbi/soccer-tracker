# Soccer player tracking prototype (v0.1)

Takes a short match clip and outputs, per player: position on the pitch over time (metres),
distance covered, top speed, and a heatmap, plus an annotated video with a live minimap.
Runs on CPU only, with no GPU and no custom training.

## Easiest way: the browser app

```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```
1. Upload a clip. 2. Pick landmarks from the list and click them on the frame (4+, not all on one line).
3. Check that the red pitch lines sit on the real ones, then press **Run analysis**. 4. Read the report and download CSVs or the video.
Jobs are stored in `jobs/` (set `SOCCER_JOBS_DIR` to change).

## Pipeline

| Stage | File | What it does |
|---|---|---|
| 0 | `calibrate.py` | You give 4+ pitch landmarks on frame 0 (halfway line ends, centre spot, box corners) and optionally the centre-circle ellipse. It fits the image→pitch homography (0.08 m RMS on the test clip). |
| 1 | `detect.py` | [RF-DETR](https://github.com/roboflow/rf-detr) Medium (COCO weights, Apache 2.0): `person` + `sports ball` per frame. About 0.27 s/frame at 1080p on 4 CPU cores. |
| 2 | `analyze.py` | ByteTrack IDs; camera pan/zoom compensation (background optical flow, with players and screen overlays masked); every 5 frames it re-snaps the projected pitch lines onto the visible white lines to cancel drift; splits teams by k-means on shirt colour; smooths tracks; computes stats; draws heatmaps and the annotated video. |

```bash
pip install -r requirements.txt
python calibrate.py clip.mp4 landmarks.json            # -> calib.json, calib_check.jpg
python detect.py clip.mp4 --out detections.json         # slow step
python analyze.py clip.mp4 detections.json calib.json --out out/ \
    --overlay "1190,60,1860,160;1340,950,1860,1050"     # screen-fixed boxes (score bug, watermark) to ignore
```

Outputs in `out/`: `tracks.csv` (frame, track_id, team, raw and smoothed x/y in metres, speed),
`player_stats.csv`, `ball.csv`, `heatmaps/player_<id>.png`, `heatmaps/teams.png`, `annotated.mp4`.

## Guesses built in (marked `GUESS` in code)

- Pitch is 105×68 m. Amateur pitches vary, so set `L, W` in `pitch.py` per venue.
- Ball position assumes the ball is on the ground. Lofted balls project to the wrong spot.
- The two biggest colour clusters are the two teams. The third cluster is "Other" (referees, linesmen, keepers).
- Speeds above 11 m/s are treated as tracker glitches and excluded from distance.

## Licensing of the detector

The default detector is RF-DETR (Nano/Small/Medium/Large), which is Apache 2.0 and fine for a commercial product.
Don't switch to RF-DETR XL/2XL/Atto/Femto/Pico, because those use Roboflow's paid PML license.
`python detect.py --backend yolo` still runs the old Ultralytics YOLO11 detector for comparison. It needs `pip install ultralytics`.
Ultralytics is AGPL-3.0, so it can't go into a closed product without an Enterprise license.

| Test clip (30 s) | YOLO11m | RF-DETR Medium |
|---|---|---|
| CPU time per frame | 0.55 s | 0.27 s |
| Frames with ball found | 49% | 70% |
| Player tracks covering the full 30 s | 15 | 18 |

## Known limitations

- **ID switches / fragments.** When players cross or leave the frame they get a new ID, so one real player can
  show up as 2–3 tracks. Jersey-number OCR or re-identification is the next step.
- **Only what the camera sees.** A broadcast camera follows the ball, so off-screen players are missing.
  A fixed wide camera, typical in amateur setups like Veo or a phone on a tripod, is actually easier for this.
- **Calibration is manual** (once per clip, about 5 points). Automatic pitch-keypoint detection would remove this step.
- The ball detector is generic COCO. It found the ball in ~70% of frames on the test clip, so a soccer-tuned model would help.
- The test clip is a Bundesliga clip from the public DFL Kaggle competition (non-commercial use). It is used only for testing.
