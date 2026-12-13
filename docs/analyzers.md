# Analyzers: foam coverage, overflow and water colour (wastewater tank, phase 1)

Three configurable OpenCV analyzers run on the analysis schedule. Object detection has its own schedule.

| Analyzer | Output | Alert |
|---|---|---|
| `foam_coverage` | measured foam percentage on analysed frames | none in phase 1 |
| `overflow` | fraction of changed pixels in a visible check zone | `overflow` subject to confirmation and cooldown |
| `water_colour` | Lab estimate and name, or `no_water` when samples are insufficient | optional `water_colour_change` |

Foreign objects use the YOLO + ByteTrack path with a zone over the tank surface configured as
`event_type: foreign_object`. The rule measures dwell per track, so one object can trigger more than
once after a track ID change. The demo uses the river model specified in `config.demo.gemini.yaml`.
In asynchronous mode, detection runs on a worker thread and a busy worker can skip submissions.

The floating-waste model was trained on rivers and calls aeration bursts and foam clumps
`floating_waste`. A foreign-object zone can drop those with `foam_max: 0.4` and `foam_below_conf: 0.5`:
a box whose central half along both axes is at least 40% foam in the latest available mask is
ignored when its confidence is below 0.5. Confident boxes are kept, so a real object lying in foam can
still fire. Keep outlet pipes and other fixed objects out of the zone polygon: the model also calls a
pipe mouth `floating_waste`.

See [data-contract.md](data-contract.md) for the shared fields. It does not yet describe all water
colour states or events. Check clip status because encoding may continue after the post-event window.

## Demo on recorded video

The demo uses four 10-second development clips. These
clips (AI-generated) are in `data/gemini/`, with all regions set in `config.demo.gemini.yaml`:

```
python run.py --config config.demo.gemini.yaml --duration 15
```

See [measurement commands](verification.md) for the current evaluation scope.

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
    confirm_s: 0.25             # or every frame (2+) >= on_ratio over 0.25 s; default null = frames only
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

Unknown names of enabled analyzers and their options stop the service at start-up with a clear error, and so do
values that cannot work (negative times, `.nan`, `.inf`, text instead of a number, `enabled: "false"` in quotes).
Unknown keys elsewhere (`stream`, `events`, a source, a zone, a tank) are ignored with a warning in the log.

### Water colour (`water_colour`)

```yaml
water_colour:
  polygon: [[130, 90], ...]     # water surface; foam (from foam_coverage) is left out automatically
  exclude: [[x0, y0, x1, y1]]
  white_ref: [x0, y0, x1, y1]   # box (or polygon) on an 18 % grey card on the tank wall; remove = raw colour
  ref_L: 50                     # lightness the card is scaled to (50 = 18 % grey card)
  normalize_brightness: true    # also cancel brighter / dimmer light, not only its colour
  keep_darkest: 0.4             # upper lightness quantile after removing foam
  drop_darkest: 0.03            # lower lightness quantile
  smooth_tau_s: 5
  confirm_s: 60                 # optional water_colour_change event (brown -> black...) after 60 s
  cooldown_s: 300
```

`/observations` gets `water_colour`: `colour` (black / grey / brown / yellow / green / blue / red),
`colour_vi`, `lab`, `chroma`, `hue_deg`, `hex`, `balanced` (true when reference gains were used).
Insufficient samples produce `no_water`. Missing, stale or time-reversed samples break pending colour confirmation.

How it works: water pixels are the polygon minus foam, minus the brightest 60 % (glare, sky reflections) and
the darkest 3 %. With `white_ref`, the colour of the light is removed with von Kries gains in linear RGB
(the card must come out neutral grey) and the brightness is scaled so the card always has `ref_L`. The
median Lab is named by lightness (< 22: black), chroma (< 7: grey) and hue angle (45-100: brown, or yellow
when L >= 60; 100-200: green; 200-300: blue; else red). Thresholds were set on the dev clips 1-4 (clip 2:
brown, L 43, chroma 11, hue 80; clips 1, 3, 4: grey, chroma 3-5).

On the test set (`python scripts/eval_water_colour.py`, 8 clips, labels by eye):
- 7 of 8 names matched the accepted labels. On g09, brown water was named grey (chroma below 7).
- Under five simulated whole-frame lighting changes, the unbalanced mean ΔE76 ranged from 7.5 to
  11.7 and 15–83% of names stayed the same. With the wall reference these figures were 0.2–0.4
  and 100%. This measures consistency with the original image, not accuracy against the labels.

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
Reading, drawing and recording can continue between analyses. Overload can still drop frames.

```yaml
stream:
  analyze_fps: 2        # foam / overflow analyzers and camera-motion estimate: at most 2 frames/s
  detect_fps: 5         # object model + zone rules; unset = every frame (objects drift past quickly)
  analyze_warmup_frames: 10   # the first 10 frames are always analysed (clean-tank reference, overflow
                              # background), so start-up learning does not stretch over 5 s
```

Both can be set per source too. Frames in between reuse the last camera transform, tracks and overlays.
`/metrics` reports `frames_analysed` and `frames_detected` next to `frames_processed`.
In asynchronous mode `frames_detected` counts submissions. A later submission can replace pending
work. Worker failures contribute to `inference_errors`. A detector exception still produces an error
observation, but independent tank analyzers and evidence collection can continue.

Things that count in frames, not seconds, get slower in time at a low rate: `overflow.confirm_frames: 3` waits
1 s after the first changed frame at 2 fps (`overflow.confirm_s: 0.25` confirms on the 2nd frame, 0.5 s),
and `foam_coverage.smooth_alpha` lags 12x longer at 2 fps than at 24 fps. Use
`smooth_tau_s` for the foam average.

With the ten-frame warm-up and time smoothing, the mean absolute foam errors on g05–g12
were 5.6, 5.6 and 5.4 percentage points at full rate, 2 fps and 1 fps respectively (13 Dec).
At 2 detector fps, development clip 4 produced no object events. Analysis and detection have
separate schedules. See [measurement commands](verification.md).

## How it works

**Foam coverage.** The tank surface is warped to a top-down rectangle (railings and sky are cut away).
Without calibration the colour method uses HSV presets (`white`, `brown`, `grey`, `shadow`).
With the default calibrated threshold of 40, a preset match must also be at least 20 grey levels
above the water. A difference of 40 qualifies on its own. The baseline is estimated from valid
water pixels outside white foam in the measurement area. When fewer than 10% remain, calibration
uses the fifth brightness percentile of that area. Two local filters compare each pixel with its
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
inside the polygon (minus `exclude` boxes) divided by the valid measured area. Warped borders and
unknown reference pixels are excluded. Within each tank foam runs before water colour regardless
of YAML order, so water colour can exclude the current foam mask.

**Camera stabilisation.** ORB features on the still parts of the scene (`ignore` masks out the water)
are matched to a fixed reference. If the opening image lacks usable features, the stabiliser retries
until it has an anchor. RANSAC fits a similarity transform from that anchor to the current image.
The inverse warp returns the image to the anchor grid. Later failures keep the last good
transform (`lost_frames`). `/observations` gets
`camera: {shift_px, rotation_deg, inliers, lost_frames}`.

**Overflow.** The empty check zone is learnt from the first frames. A pixel counts as changed when its
grey level differs from that reference by more than `diff_thresh`. The alarm needs `confirm_frames`
frames at or above `on_ratio`; frames between the two ratios keep the count, one below `off_ratio` resets it.
With `confirm_s` a second path needs at least two consecutive high samples spanning the configured
time, with gaps at most 2.5 s. The middle band breaks this timed streak. Frames with the same
timestamp count as one sample. Decreasing timestamps restart the frame count, and so does a gap over 10 s.
One frame on which the zone is hidden (camera moved) breaks both counts: the spill must be confirmed again from
zero. At 2 fps this delays the alarm by the normal confirmation time, and a spill that ends sooner is missed.
The analyzer excludes invalid warp borders.
It reports an error below half visibility of the rasterised zone. A polygon entirely outside the frame
has no rasterised pixels and can still return zero. Verify the zone on the camera image.
At 2 fps the time rule can confirm 0.5 s earlier, but a person, shadow or light in two samples may
also trigger it. It clears below `off_ratio`. A pending spill must still qualify when cooldown ends.
In quiet periods only unchanged pixels are updated. Gradual changes below the pixel threshold may
be absorbed into the background.

## Accuracy (what was measured)

See [commands and scope](verification.md) and the CV chapter for the dated measurements.

- On 29 real photographs, MAE against visual estimates went from 11.1 to 7.3 percentage points
  with surface refinement. These estimates are distinct from the seven hand-drawn masks.
- On those seven masks from AI-generated clips, MAE went from 7.1 to 5.0 points and mean IoU
  from 0.47 to 0.54. The mixed-label result above uses all 48 labels. Some evaluation examples
  influenced development. Independent field validation is still needed.
- On four AI-generated development clips, only clips 1 and 3 triggered overflow. Their first alerts
  occurred at 3.96 and 4.71 s at full rate, and 4.38 and 5.38 s at 2 fps.
- On development clip 4 the river model plus foam filter produced three events for two distinct
  objects. Full-rate evaluation on g05–g12 produced two false events (g05, g08) and had no
  positive objects from which to estimate recall.
- 487 tests collected, including three opt-in clip tests.

## Known limits

- The camera should be fixed. A pan can move the region off the water.
- `method: reference` needs a foam-free tank in the first frames (or a clean-tank photo) and steady
  light; a lighting change means calibrating again.
- Running several sources with YOLO on one CPU can drop frames. The seven runs reported on
  13 Dec exceeded the 20% target on two sources by median drop rate. Measure on the target host.
- Calibrate on a calm tank. Dull or brown foam present at calibration is taken as water.
- After calibration, a uniform lighting jump (sun comes out) reads as foam: calibrate again
  (restart). Without calibration, bright water can resemble foam.
- Hard cases on the photos: golden bubble foam (`sh-bot-nau-vang-09`), grey-brown foam the colour of
  the water (`SH-bot-den-xam-05`), sun glare (`SH-bot-nau-ben`). Independent masks would help
  evaluate segmentation alternatives.
- A gradual light change can be absorbed by the reference. A sudden change may trigger an alert.
