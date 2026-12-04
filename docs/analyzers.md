# Analyzers: foam coverage, overflow and water colour (wastewater tank, phase 1)

Branch `quan/analyzers`. Two OpenCV analyzers run on every processed frame, next to YOLO
(object detection/tracking for foreign objects). They need no model and take 1–5 ms per frame.

| Analyzer | Output | Alert |
|---|---|---|
| `foam_coverage` | % of the tank surface covered by foam, every frame (`/observations`) | none in phase 1 |
| `overflow` | changed ratio of a check zone outside the tank wall | one `overflow` event per spill, with snapshot + clip |

Foreign objects use the YOLO + ByteTrack path with a zone over the tank surface configured as
`event_type: foreign_object`: one `foreign_object` event per object that stays on the surface for
`min_dwell_s` (snapshot + clip). The team's own model plugs in through `model.weights` and its class names
go in the zone's `classes`; until then the stock COCO `yolov8n.pt` with floating classes (bottle, cup,
ball, bag ...) stands in. With `model.async: true` YOLO runs in its own
thread, so a slow model never slows down the two analyzers.

The floating-waste model was trained on rivers and calls aeration bursts and foam clumps
`floating_waste`. A foreign-object zone can drop those with `foam_max: 0.4` and `foam_below_conf: 0.5`:
a box whose middle half is at least 40 % foam (mask from the source's `foam_coverage` analyzer) is
ignored when its confidence is below 0.5. Confident boxes are kept, so a real object lying in foam can
still fire. Keep outlet pipes and other fixed objects out of the zone polygon: the model also calls a
pipe mouth `floating_waste`.

The JSON fields are listed in [data-contract.md](data-contract.md) (sections *Observation*, *Event
types* and *Metrics*).

## Demo on recorded video

From 29/11/2026 the team tests and demos on recorded video, not a live webcam. Four 10-second test
clips (AI-generated) are in `data/gemini/`, with all regions set in `config.demo.gemini.yaml`:

```
python run.py --config config.demo.gemini.yaml --duration 15
```

Results per clip: [data/gemini/README.md](../data/gemini/README.md).

## Set-up for a camera (demo tank)

1. Fix the camera: the regions below are pixel coordinates, so the camera must not move. Plug the laptop
   in, use a high-performance power plan and turn sleep off (in one test YOLO on the CPU went from 34 to
   87 ms per frame while the battery was at 10 %, and the laptop slept during another run).
2. Pick the regions on a live frame and get the YAML:

   ```
   python scripts/pick_roi.py --source 0 --clean calib/clean.jpg
   ```

   Click the 4 corners of the tank surface (inside the wall), press N, click the corners of the
   overflow check zone (a dark drip tray outside the wall), press Enter. With `--clean` the grabbed
   frame is also saved as the clean-tank photo and the YAML uses it for calibration. Start this on a
   calm, foam-free tank. Without a window: `--image frame.jpg --points "x,y x,y x,y x,y" --overflow "..."`.
3. Paste the YAML under the source in the config (see `config.analyzers.example.yaml`) and run
   `python run.py --config <file> --show`.

## Configuration

```yaml
analyzers:
  foam_coverage:
    enabled: true
    roi: [[120, 80], [520, 80], [560, 400], [80, 400]]  # tank surface, any corner order, convex
    colors: [white, brown, grey, shadow]  # HSV presets; grey/shadow also match concrete -> tight ROI
    calibrate: first_frames     # or a path to a clean-tank photo from this camera; remove = off
    calibrate_frames: 10
    darker_than_local: 10       # drop water cells darker than their surroundings
    brighter_than_local: 8      # add dull foam veins brighter than their surroundings
    kernel_px: 5                # speckle filter; 3 for a far camera with thin foam lines
    smooth_alpha: 0.3           # exponential smoothing of the reported %
    smooth_tau_s: 5             # or: smoothing time constant in s, the same at any analysis rate (wins)
    method: colour              # or reference: per-pixel comparison with the clean tank (see below)
    polygon: [[130, 90], ...]   # optional exact water outline; % is measured only inside it
    exclude: [[x0, y0, x1, y1]] # optional boxes left out (watermark, clock, water jet)
  overflow:
    enabled: true
    zone_id: tray_front
    roi: [[80, 410], [560, 410], [560, 470], [80, 470]]  # polygon, 3+ points
    diff_thresh: 30             # grey-level change that counts as "changed"
    on_ratio: 0.15              # alarm when >= 15 % of the zone changed ...
    off_ratio: 0.05             # ... for confirm_frames frames; clears below 5 %
    confirm_frames: 3
    cooldown_s: 30              # at most one event per 30 s
```

Camera stabilisation, per source (next to `analyzers`, not inside it):

```yaml
stabilize:
  ignore: [[[130, 90], ...]]    # polygons with no fixed features: the water surface
  ignore_boxes: [[x0, y0, x1, y1]]  # watermark / clock overlays
```

Foam with `method: reference`:

```yaml
foam_coverage:
  method: reference
  calibrate: first_frames       # default for this method; or a clean-tank photo
  calibrate_frames: 10
  ref_brighter: 30              # foam: >= 30 levels brighter than the clean pixel ...
  ref_saturated: 30             # ... or >= 30 more saturated
  ref_saturated_brighter: 20    #     and >= 20 brighter
```

Unknown analyzer names or option names stop the service at start-up with a clear error.

### Water colour (`water_colour`)

```yaml
water_colour:
  polygon: [[130, 90], ...]     # water surface; foam (from foam_coverage) is left out automatically
  exclude: [[x0, y0, x1, y1]]
  white_ref: [x0, y0, x1, y1]   # box (or polygon) on an 18 % grey card on the tank wall; remove = raw colour
  ref_L: 50                     # lightness the card is scaled to (50 = 18 % grey card)
  normalize_brightness: true    # also cancel brighter / dimmer light, not only its colour
  keep_darkest: 0.4             # water = darkest 40 % of the non-foam pixels (glare and sky are brighter)
  smooth_tau_s: 5
  confirm_s: 60                 # optional water_colour_change event (brown -> black...) after 60 s
  cooldown_s: 300
```

`/observations` gets `water_colour`: `colour` (black / grey / brown / yellow / green / blue / red),
`colour_vi`, `lab`, `chroma`, `hue_deg`, `hex`, `balanced` (true when the grey card was used).

How it works: water pixels are the polygon minus foam, minus the brightest 60 % (glare, sky reflections) and
the darkest 3 %. With `white_ref`, the colour of the light is removed with von Kries gains in linear RGB
(the card must come out neutral grey) and the brightness is scaled so the card always has `ref_L`. The
median Lab is named by lightness (< 22: black), chroma (< 7: grey) and hue angle (45-100: brown, or yellow
when L >= 60; 100-200: green; 200-300: blue; else red). Thresholds were set on the dev clips 1-4 (clip 2:
brown, L 43, chroma 11, hue 80; clips 1, 3, 4: grey, chroma 3-5).

On the test set (`python scripts/eval_water_colour.py`, 8 clips, labels by eye):
- named colour right on 7/8 clips; the miss is the brown aeration tank (`g09`), measured grey: its water is
  dark (L 37) with chroma 5.5, under the grey threshold of 7;
- simulated light changes applied to the whole frame (warm, cool, green, x0.4, x1.8): with the wall as white
  reference the colour moved by Delta E 0.2-0.4 and the name never changed; without it Delta E 7.5-11.8 and
  the name stayed only 15-89 % of the time.

Limits: the AI clips have no grey card, so the wall stands in for it. Concrete is not neutral (warm in
`g09`), so balancing on it also removes some of the water's own brown. The light test changes the whole
frame the same way; a real sun patch on the water but not on the card is not covered. Black vs dark grey
is a threshold on lightness and needs real tank samples (and the operators' names for the colours).

### Several tanks on one camera (`tanks`)

List the tanks under `tanks`; each has an `id`, an optional `name` and its own `analyzers` block (same
options as above). Every tank gets its own foam %, overflow alarm and water colour; overflow events carry
`tank_id`, and `/observations` has `tanks: [...]` ([data contract](data-contract.md#several-tanks-on-one-camera)).
A foreign-object zone can set `tank_id` too. A tank that can spill at several places lists its check
zones: `overflow: [{zone_id: floor, roi: ...}, {zone_id: drain, roi: ...}]` (each needs its own
`zone_id`; only `overflow` may be a list). Example in `config.analyzers.example.yaml` (end of file).

### Analysis rate (`analyze_fps`, `detect_fps`)

The tank state changes over minutes, so the MVP analyses 1-2 frames per second (industry review, 30/11/2026).
The video is still read, drawn and recorded at the camera rate; only the analysis is sparse.

```yaml
stream:
  analyze_fps: 2        # foam / overflow analyzers and camera-motion estimate: at most 2 frames/s
  detect_fps: 5         # object model + zone rules; unset = every frame (objects drift past quickly)
  analyze_warmup_frames: 10   # the first 10 frames are always analysed (clean-tank reference, overflow
                              # background), so start-up learning does not stretch over 5 s
```

Both can be set per source too. Frames in between reuse the last camera transform, tracks and overlays.
`/metrics` reports `frames_analysed` and `frames_detected` next to `frames_processed`.

Things that count in frames, not seconds, get slower in time at a low rate: `overflow.confirm_frames: 3` is
1.5 s at 2 fps, and `foam_coverage.smooth_alpha` lags 12x longer at 2 fps than at 24 fps. Use
`smooth_tau_s` for the foam average.

On the frozen test set (`testset/`, 8 clips) the foam MAE is the same at every frame, 2 fps and 1 fps
(5.2 points) with `smooth_tau_s`; with `smooth_alpha: 0.3` it rose to 6.1 (2 fps) and 7.0 (1 fps). Running the
4 demo clips at once on the laptop: frames dropped fell from 50-93 % (every frame) to 9-39 % with
`analyze_fps: 2`, overflow still fired on both overflow clips, and the object clip gave 3 events (as before
with the foam filter). The object model at 2 fps found none in that clip: keep `detect_fps` higher.

## How it works

**Foam coverage.** The tank surface is warped to a top-down rectangle (railings and sky are cut away).
A pixel is foam if its colour matches a preset (`white`, `brown`, `grey`, `shadow`) or, after
calibration, if it is at least `brighter_than_water` (40) grey levels brighter than the water. The
water level is learnt at start-up (`first_frames`) or from a clean-tank photo: the median brightness of
the pixels that do not look like white foam. Two local filters compare each pixel with its
neighbourhood: brown/grey water between foam is dropped, dull grey-brown foam veins are added. The
result is cleaned with open/close and smoothed. While calibrating, the status is `calibrating` and no
% is reported.

**Foam coverage, `method: reference`.** Instead of colour presets, every pixel of the warped surface is
compared with the same pixel on the clean tank: the per-pixel maximum of brightness and saturation over
the first `calibrate_frames` frames (or one clean-tank photo). Foam is `ref_brighter` levels brighter,
or `ref_saturated` more saturated and `ref_saturated_brighter` brighter. Sky reflections on the clean
water are part of the reference, so they do not count; churned, turbid water is more saturated but
barely brighter (about +15), so it does not count either. Use it when the tank is foam-free at start-up;
when foam is already there (no clean reference), keep `colour`.

**Water polygon.** With `polygon` the 4-point `roi` only sets the perspective; the % is foam pixels
inside the polygon (minus `exclude` boxes) over the pixels of that area.

**Camera stabilisation.** ORB features on the still parts of the scene (`ignore` masks out the water)
are matched against the first frame; a similarity transform (shift, rotation, scale) is fitted with
RANSAC and the frame is warped back onto the first frame's grid before the detector, zone rules and
analyzers see it. Matching is always against the first frame, so errors do not add up. If too few
features match, the last good transform is kept (`lost_frames`). `/observations` gets
`camera: {shift_px, rotation_deg, inliers, lost_frames}`.

**Overflow.** The empty check zone is learnt from the first frames. A pixel counts as changed when its
grey level differs from that reference by more than `diff_thresh`. The alarm needs `confirm_frames`
frames in a row above `on_ratio`, clears below `off_ratio` (hysteresis), and fires at most once per
`cooldown_s`; a spill that starts during the cooldown is reported when the cooldown ends. The reference
follows slow lighting drift only on unchanged pixels, so a slowly creeping spill is not absorbed.

## Accuracy (what was measured)

- 29 reference photos from the advisor, one tank ROI each (`scripts/foam_rois.json`):
  mean absolute error **8.6 points** against a visual estimate (Gemini, T056); two visual estimates
  of the same photos differ by 6.9 points. Run: `python scripts/foam_eval.py <dirs> --colors white
  brown grey shadow --rois scripts/foam_rois.json --darker-than-local 10 --brighter-than-local 8`.
- Pexels drone videos (moving camera, not a fair test): tank without foam 2 %, aeration tank 29 %
  (by eye ~30 %).
- Synthetic demo video: one `overflow` event per spill, evidence image + clip.
- 158 tests (`pytest -q`), including three rounds of cross-tests by other AIs.

- `foreign_object` with the stock YOLO on the sample video (person as stand-in class): 19 events in 35 s
  (16 tracks), each with snapshot + clip; `/zones` and CSV export show the type. A track that leaves the
  zone for more than `lost_timeout_s` and comes back fires again (one track fired 3 times), and ByteTrack
  can give a new ID to the same person after an occlusion, so the count is per visit, not per object.

- 4 AI-generated test clips (`data/gemini/`, details in its README). Visual estimates are Claude's, not
  labels, and the reference thresholds were chosen on clips 1 and 2:

  | Clip | Foam (method) | Overflow | Foreign objects |
  |---|---|---|---|
  | 1 brown foam | `reference`: 0 % on clean water (colour presets: 36 %), MAE 6.8 points | 1 correct (3.96 s), camera drift 53 px | 0 false |
  | 2 aeration | `reference`: MAE 2.8 up to 5.4 s, about +16 later (cream scum band) | 0 | 0 |
  | 3 overflow | `colour` (foam at start): 51–57 %, by eye ~55 % | 1 correct (4.71 s) | 0 |
  | 4 objects | `colour`: 31–36 % | 0 | 3 of ~10 objects (bottle, bag, glove), 0 false; the bag fired twice |

  The analyzers in the repo give the same numbers as the test scripts: mean difference 0.07–0.72 points
  at 10 sample times per clip, same overflow events.

Not verified yet: real (not generated) tank footage; the team's fine-tuned foreign-object model.

## Known limits

- The camera should be fixed. Small drift and shake are handled by `stabilize` (53 px drift in clip 1);
  a camera that pans to another view is not (on a drone video the ROI slid onto concrete and read 73 %).
- `method: reference` needs a foam-free tank in the first frames (or a clean-tank photo) and steady
  light; a lighting change means calibrating again.
- Running several sources with YOLO on one CPU drops frames (50–93 % on the 4 demo clips at once);
  overflow and foam still gave the results above, but run one clip at a time for a smooth video.
- Calibrate on a calm tank. Dull or brown foam present at calibration is taken as water.
- After calibration, a uniform lighting jump (sun comes out) reads as foam: calibrate again
  (restart). Without calibration, water brighter than V=200 cannot be told from foam.
- Hard cases on the photos: golden bubble foam (`sh-bot-nau-vang-09`), grey-brown foam the colour of
  the water (`SH-bot-den-xam-05`), sun glare (`SH-bot-nau-ben`). These need a segmentation model trained
  on hand-labelled masks.
- Overflow treats a slow, uniform brightening of the whole zone as lighting drift.
