# Cricket bat swing analysis

This project measures a bat swing from one ordinary video. It finds the bat, follows its tip, and reports how fast and how smoothly each swing went.

![Speed and angular velocity of one swing, with a peak of 10.23 m/s](docs/swing.png)

## How it works

1. **Find the bat.** I exported frames from a cricket video, labeled player and bat in Roboflow, and fine-tuned a pretrained YOLOv8 model on them.
2. **Find the arm.** MediaPipe gives the shoulder, elbow, wrist and hip.
3. **Follow the bat tip.** The tip is estimated from the bat box and the wrist, gaps are interpolated, and the path is smoothed with a Savitzky-Golay filter.
4. **Cut out the swings.** A swing is any stretch where the tip moves faster than 2 m/s for at least 5 frames.

| Metric | Meaning |
| --- | --- |
| Peak speed (m/s) | Fastest moment of the bat tip |
| Peak angular velocity (rad/s) | Fastest turn of the line from shoulder to bat tip |
| Duration (s) | Length of the swing |
| Swing angle (degrees) | How far that line turns in total |
| Smoothness (0 to 1) | Computed from the frequency content of the acceleration |

The repo holds [a sample export](2025-11-15T23-17_export.csv), [the plots of all 14 swings](all_swings_plots.png) in one clip, and [screenshots of the web page](data/report.pdf).

## Limits

- One camera sees the swing in 2D. Movement toward the camera is lost.
- Speeds in m/s depend on a pixel to meter scale that you enter by hand. Compare swings within one clip, not across clips.
- When the detector jumps to a wrong spot, the speed spikes. Very high values are tracking errors, not fast swings.

## Run it

```bash
git clone https://github.com/Ashwin-AIAS/Yolo-Bat-swing-analysis-.git
cd Yolo-Bat-swing-analysis-
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The fine-tuned weights are not in the repo. To use your own, enter the path to a YOLOv8 `.pt` file with the classes `PLAYER` and `BAT` in the sidebar. `test_run.py` runs the same pipeline without the web page, with the paths set at the end of the file.

The metric code has unit tests:

```bash
python -m pytest tests
```

## Files

| Path | Content |
| --- | --- |
| `streamlit_app.py` | Web page: upload a clip, see metrics, plots and the annotated video |
| `detectors/`, `pose/` | YOLOv8 and MediaPipe wrappers |
| `metrics/swing_metrics.py` | Swing detection and all metrics |
| `utils/geometry.py` | Interpolation, smoothing and bat tip estimate |
| `viz/` | Overlay videos and plots |
| `extract_frames.py` | Exports video frames for labeling |
