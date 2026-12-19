# Reproducing the CV measurements

Run from the project root in a disposable copy with local video files, model weights and the project interpreter. Use a fresh output directory. These are reproduction instructions for measurements from different dates. They do not imply that the current tree was used for every historical run.

## Regression tests and demo clips

```powershell
python -m ruff check aiot tests
python -m pytest -q -p no:cacheprovider tests/test_cv_review2.py
python -m pytest -q -p no:cacheprovider tests
$env:AIOT_CLIP_TESTS='1'
python -m pytest -q -p no:cacheprovider tests/test_gemini_clips.py
```

The current tree has 485 default passes and three opt-in cases. The clip tests use AI-generated development videos.

```powershell
python docs/report/measure_dev.py
python docs/check_overflow.py
python docs/check_objects.py
```

The first command writes timing data to `docs/report/measure_dev.json`. Its stage costs are hardware-dependent (the chapter reports 10 Dec measurements). The second checks all four videos with the configured warm-up, stabilisation, valid mask and pipeline scheduler. Full-rate spill times on clips 1 and 3 are 3.96 and 4.71 s and the corresponding 2 fps times are 4.38 and 5.38 s. Clips 2 and 4 should raise no event. The first command also measures 1 fps. Compare the alarms with full rate to obtain delays. The third command counts clip 4 events with and without foam filtering at full and reduced detector rates. Identifying the bag and glove across track IDs requires visual review. Counts of distinct objects cannot be inferred solely from event counts.

## Evaluation clips and water colour

```powershell
$out = Join-Path $env:TEMP ("cv-eval-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
python scripts/eval_testset.py --warmup 10 --no-surface-refine --out "$out/before"
python scripts/eval_testset.py --warmup 10 --out "$out/full"
python scripts/eval_testset.py --warmup 10 --analyze-fps 2 --out "$out/two"
python scripts/eval_testset.py --warmup 10 --analyze-fps 1 --out "$out/one"
python scripts/eval_testset.py --warmup 10 --model models/rac-noi/rac-noi_n640.pt --conf 0.20 --out "$out/model"
python scripts/eval_water_colour.py --every 1 --out "$out/water"
foreach ($run in 'before','full','two','one') {
    $data = Get-Content "$out/$run/ket_qua.json" -Raw -Encoding utf8 | ConvertFrom-Json
    $rows = $data.clips.rows
    $data.foam_mae_mean
    $rows | Where-Object { $null -ne $_.iou } | Measure-Object -Property abs_err,iou -Average
    $rows | Where-Object { $null -eq $_.iou } | Measure-Object -Property abs_err -Average
}
```

- The 13 Dec baseline is 5.2 points with refinement disabled. With refinement, the mixed-label MAE is 5.6 / 5.6 / 5.4 points at full / 2 / 1 fps. The seven masks give 7.1 → 5.0 points and mean IoU 0.47 → 0.54 at full rate. The other 41 labels are AI visual estimates. Clip 11 at 6.5 s gives 26.5% against 24.4%, a 2.1 point difference. IoU uses mask intersection divided by union. These evaluation clips informed earlier development decisions.
- Swapping the foam method of every clip gives a full-rate MAE of 20.9 points (13 Dec). Copy `testset/manifest.yaml` and pass the copy with `--manifest`. Colour clips become `method: reference` without `colors`, `darker_than_local` and `brighter_than_local`. Reference clips become `method: colour` with `colors: [white, brown, grey, shadow]`, `darker_than_local: 10` and `brighter_than_local: 8`, the options of the other colour clips. Changing only `method` leaves the local filters off and gives 16.0 points.
- At 2 and 1 fps the seven masks give 5.0 and 4.9 points and a mean IoU of 0.47 (13 Dec).
- The full-rate model run gave two events on negative clips g05 and g08. There are no positive objects for recall and no configured spill zones for an overflow score. The ±2 s tolerance applies to spill matching only.
- The colour script checks eight names and five uniform lighting changes against each original frame. Both versions matched 7/8 names. Across lights, mean ΔE76 ranged from 7.5 to 11.7 without correction and 0.2 to 0.4 with the wall reference. Name retention was 15–83% and 100%, respectively. This test reuses the mask and bypasses temporal smoothing.

## Photographs

Set `$photos` to the directory containing the 29 photographs. Use the output directory created above. The 14/15 split is in the two lists. Compare the `ref_claude` summary against the visual estimates.

```powershell
$names = Get-Content scripts/foam_t052_dev.txt,scripts/foam_t052_holdout.txt -Encoding utf8
[IO.File]::WriteAllLines("$out/photos.txt", [string[]]$names, [Text.UTF8Encoding]::new($false))
python scripts/foam_eval.py $photos --colors white brown grey shadow --rois scripts/foam_rois.json --darker-than-local 10 --brighter-than-local 8 --only "$out/photos.txt" --summary-only --out "$out/before.jpg" --no-surface-refine
python scripts/foam_eval.py $photos --colors white brown grey shadow --rois scripts/foam_rois.json --darker-than-local 10 --brighter-than-local 8 --only "$out/photos.txt" --summary-only --out "$out/after.jpg"
```

The archived MAE values are 11.1 and 7.3 points on the combined set. Compare subsets with the corresponding list.

## Live service throughput

For each trial copy `config.demo.gemini.yaml` outside the project and set `events.dir` to a fresh temporary path. Keep the four sources together and start only one service instance at a time. Record idle load and running applications before each launch.

```powershell
python run.py --config $copy --duration 14 --no-api
Get-Content "$eventsDir/metrics.json" -Raw | ConvertFrom-Json | Select-Object source_id,frames_received,frames_dropped,drop_rate
```

Read `drop_rate` per source. Compute the median and maximum for each source across runs separately. The chapter reports the five runs per rate of `docs/report/measure_service.py` (13 Dec): medians of 11%, 25%, 19% and 13% at 2 fps. Seven earlier runs the same day, under a heavier load, gave 10%, 30%, 21% and 13%. The 10 Dec comparison used 20 s runs at full analysis rate and 2 fps. Historical load, previous versions and raw logs are needed to recreate those exact figures. The earlier 30 Nov plot predates the new masks and time rule. Do not present it as a measurement of the patched copy.

## Figures and numbers of the report chapter

```powershell
python docs/report/measure_service.py
python docs/report/measure_tanks.py
python docs/report/measure_foam_filter.py
python docs/report/measure_load.py
python docs/report/measure_rate_effects.py
python docs/report/measure_robustness.py
python docs/report/make_step_figures.py
```

`measure_service.py` runs the complete service on the four development clips, five times at every frame and five times at 2 fps, and writes drops, delays, events and processor load to `docs/report/logs/service_runs.json`; the results depend on the hardware and on what else is running. `measure_tanks.py` divides clip 3 into two tanks (`two_tanks.json`). `measure_foam_filter.py` counts the object events of all twelve clips with and without the foam filter on the same detections (`foam_filter.json`). `make_step_figures.py` draws the figures of each pipeline step and stores the numbers printed in them (`step_figures.json`); it reads `foam_rate.json`, the foam MAE at three analysis rates from six runs of `scripts/eval_testset.py`. Give figure names to redraw only those, for example `make_step_figures.py colour`.

`detect_rate.json` holds the runs behind the detector rate of the demonstration (19/12/2026): three settings, one run of 200 s each, and one run of the whole Docker system for 12 minutes. The pictures were sorted by eye; the script was not kept.

`measure_load.py` records the processor time, errors and drops of the service with the GPU and with the GPU hidden, five runs each, and the state of the stored pictures and clips (`service_load.json`). The load of the computer varied during the stored runs (15-52% before each). An earlier series, with a looser time window and 12-89%, is in the git history (commit 2247fa6). `measure_rate_effects.py` shows why 2 fps changes the mask IoU (the age of the mask) and the object tracks (`rate_effects.json`). `measure_robustness.py` repeats the randomised fault test with 300 seeds and plants 16 faults, in a temporary copy (`robustness.json`); the message of the failing assertion is stored with each fault, to show that the test failed for the right reason.

The thresholds `ref_*` of the reference method (30, 30, 20) were committed on 29 Nov 2026 at 18:36 and have not changed since. `data/gemini/README.md` of that commit says they were chosen on clips 1 and 2. The local files of clips 5-12 are dated later that evening (20:45 and 22:03); file dates alone prove little.
