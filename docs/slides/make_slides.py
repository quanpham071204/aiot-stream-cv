# ruff: noqa: E501  (the speaker notes are prose)
"""Builds docs/slides/cv_slides_draft.pptx, the talk about the CV part. Its numbers come from docs/report/cv_chapter.tex.

    python docs/slides/make_slides.py      (from aiot-stream-cv/; needs python-pptx)
"""
import cv2
import numpy as np
from slide_kit import (
    CENTER,
    DARK,
    FIG,
    GREY,
    INK,
    LEFT,
    MIDDLE,
    ORANGE,
    PALE,
    RED,
    ROOT,
    SAND,
    SKY,
    TEAL,
    TOP,
    WHITE,
    XL_CHART_TYPE,
    B,
    arrow,
    big,
    card,
    chart,
    cover,
    formula,
    frame,
    jpeg,
    new,
    picture,
    prs,
    table,
    text,
)

# 1
cover("Reading a wastewater tank from video", "Data streaming and computer vision subsystem",
      ["Pham Anh Quan  |  Industrial AI Monitoring Framework, HK261",
       "Advisor: Mr. Nguyen Tuan Khoi  |  Ho Chi Minh City University of Technology"], """
Good morning. I am Pham Anh Quan. My part of the project is data streaming and computer vision: it turns the video of a
wastewater tank into numbers and alarms. I will follow one video frame through the system, step by step, and show at
each step the idea, one key formula and the result.""")

# 2
s = new("Four questions a camera should answer", """
An operator who walks past the tank sees four things at a glance: how much foam there is, whether something spills over,
whether rubbish floats in it, and what colour the water is. We want a camera to read the same four things all day. It is
harder than it looks, for the reason under each picture.
All pictures are frames of our test videos. They were generated with an AI video model, because no footage of a real tank
was available. We also have 29 photos of real tanks from the advisor.""")
for i, (clip, at, name, why) in enumerate((
        (1, 8.5, "How much foam?", "Brown foam floats on brown water"),
        (3, 6.4, "Does it overflow?", "A spill has no typical colour"),
        (4, 9.0, "Any foreign object?", "No common shape, and it drifts"),
        (2, 5.0, "Which water colour?", "The lamp changes the colour"))):
    x = 0.6 + i * 3.08
    picture(s, frame(clip, at), x, 1.6, 2.86, f"Frame of development clip {clip}")
    text(s, x, 3.95, 2.86, 0.45, name, 20, DARK, True)
    text(s, x, 4.42, 2.86, 0.8, why, 16)
card(s, 0.6, 5.6, 12.1, 0.9, [[("One more difficulty for all four: ", {"bold": True}),
                              ("the camera hangs on a railing and moves", {})]], size=19)

# 3
s = new("The path of one frame", """
This is the whole system in one picture, and the plan of the talk. A frame is read from the stream, the camera movement is
removed, then three analyzers measure foam, colour and overflow. In parallel a detector looks for objects. Results go to
an event store and an HTTP API, which Duy's backend reads and Ngoc's dashboard shows. Dat trains the detector model.
The key design decision is two clocks: a tank changes slowly, so the analyzers look at 2 frames per second, while the
detector gets as many frames as the computer can handle.
If asked why no neural network for foam: we had 29 photos and 7 hand-painted frames. That is too little to train a network
from scratch and too little to check how well it generalises. With rules every threshold has a meaning.""")


def step(x, y, w, h, name, how, fill=PALE, color=INK):
    card(s, x, y, w, h, [[(name, {"bold": True, "size": 18})], [(how, {"size": 14})]], fill, color=color)


step(0.6, 3.0, 1.75, 1.2, "1  Stream", "queue of 4", DARK, WHITE)
step(2.85, 3.0, 1.95, 1.2, "2  Stabilise", "ORB + RANSAC", DARK, WHITE)
arrow(s, 2.35, 3.6, 2.85, 3.6)
for i, (name, how) in enumerate((("3  Foam", "HSV, Otsu, top-hat"), ("4  Water colour", "CIELAB, von Kries"),
                                 ("5  Overflow", "change + hysteresis"), ("6  Foreign objects", "YOLOv8n + ByteTrack"))):
    y = 1.5 + i * 1.07
    step(5.6, y, 3.0, 0.9, name, how, SAND if i == 3 else PALE)
    arrow(s, 4.8, 3.6, 5.6, y + 0.45)
    arrow(s, 8.6, y + 0.45, 9.4, 3.6)
step(9.4, 3.0, 1.45, 1.2, "7  API", "events, clips", DARK, WHITE)
arrow(s, 10.85, 3.6, 11.25, 3.6)
card(s, 11.25, 3.0, 1.45, 1.2, [[("Backend, web", {"bold": True, "size": 15})], [("Duy, Ngoc", {"size": 14})]])
text(s, 0.6, 1.5, 4.3, 1.1, [[("Steps 3–5: ", B), ("2 frames per second", {})],
                             [("Step 6: ", {"bold": True, "color": ORANGE}), ("every frame it can handle", {})]], 18)
card(s, 0.6, 5.95, 12.1, 0.7, "Two clocks: a tank changes slowly, so the analyzers need only a fifth of the time", size=18)

# 4
s = new("Step 1  Stream: forget old frames, not new ones", """
A camera delivers 24 frames per second whether we are ready or not. Suppose we can process only 8. If every frame waits
for its turn, the delay grows without limit: after 10 seconds we are already 6.7 seconds behind, and later we would report
a spill that happened minutes ago.
So the queue holds only 4 frames and the oldest one is thrown away. The delay is then bounded: 4 camera periods plus one
processing time, 0.29 seconds.
Depth: a longer queue does not save frames in the long run. The share of dropped frames is one minus mu over lambda,
whatever the size of the queue. It only makes the results older.
The chart is computed from the two rules; it is not a measurement.""")
chart(s, XL_CHART_TYPE.LINE, 0.6, 1.5, 7.0, 5.1, [str(k) for k in range(11)],
      {"Every frame waits": [round(k * (1 - 8 / 24), 2) for k in range(11)],
       "Queue of 4, oldest dropped": [0] + [0.29] * 10}, (ORANGE, TEAL), "age of the result (s)", 8, 2, xaxis="time (s)")
text(s, 8.1, 1.6, 4.6, 0.8, "The camera sends λ = 24 frames/s, we process μ = 8", 18)
formula(s, 8.1, 2.6, 4.6, 0.95, "age  ≤  N/λ + 1/μ", 26)
big(s, 8.1, 3.85, 2.2, "6.7 s", "behind after 10 s", ORANGE)
big(s, 10.5, 3.85, 2.2, "0.29 s", "at most, N = 4")
text(s, 8.1, 5.45, 4.6, 1.0, "A longer queue does not save frames. It only makes the result older.", 18, DARK, True)

# 5
s = new("Step 2  Stabilise: find the movement, then undo it", """
The regions we watch are drawn once, in pixels. When the camera drifts, the picture moves under them: in this clip the
tank outline ends up on the wall, picture c.
The idea is to look only at things that cannot move by themselves, walls and pipes, and mask the water. ORB finds corners
and describes each with 256 bits, so comparing two corners is just counting different bits. We match them with the first
frame, estimate the movement, and warp the picture back, picture d.
Many matches are wrong because concrete looks the same everywhere. RANSAC draws the smallest possible sample again and
again and keeps the transform that most matches agree with. In this frame only half of the matches are right. With two
pairs per sample 17 trials are enough for 99 percent certainty; a homography needs four pairs and 73 trials.
Depth: we always compare with the first frame, not with the previous one, so errors do not add up over time.""")
picture(s, FIG / "step_stabilise.jpg", 0.6, 1.5, 7.9, "Features, matches, and the tank outline before and after the warp")
for i, t in enumerate(("Corners on walls and pipes (ORB)", "Match with the first frame",
                       "Vote out wrong matches (RANSAC)", "Warp the picture back")):
    card(s, 8.85, 1.5 + i * 0.62, 0.45, 0.45, str(i + 1), TEAL, 16, WHITE, True, pad=0.02)
    text(s, 9.45, 1.5 + i * 0.62, 3.4, 0.45, t, 16, anchor=MIDDLE)
formula(s, 8.85, 4.15, 3.85, 0.9, "n = ln(1 − p) / ln(1 − wᵐ)", 22)
big(s, 8.85, 5.25, 1.85, "17 trials", "2 pairs (ours)", h=1.2)
big(s, 10.85, 5.25, 1.85, "73 trials", "4 pairs", GREY, h=1.2)

# 6
s = new("Step 3  Foam, method A: compare with the clean tank", """
Foam has two cases. First case: the camera starts when the tank is clean. Then we do not need to know what foam looks
like. We remember, for each pixel, the brightest and the most saturated value in the first ten frames. A pixel is foam if
it is now clearly brighter than it ever was when clean. A second condition catches brown foam: more colour and a bit
brighter.
Depth: we keep the maximum, not the average. A ripple or a reflection that crossed the pixel while the tank was clean is
already in the reference, so it is not counted as foam later. You can see it in the pictures: the bright sky reflection of
the clean tank stays dark in picture c.""")
picture(s, FIG / "step_foam_reference.jpg", 0.6, 1.5, 12.1, "Reference, current picture, brightness gain, foam mask, clip 1")
formula(s, 0.6, 4.45, 5.9, 0.9, [[("V − V", {}), ("ref", {"sub": 1}), (" ≥ 30", {})]], 24)
text(s, 0.6, 5.5, 5.9, 1.1, [[("White foam: ", B), ("30 levels brighter than ever when clean", {})],
                             [("Brown foam: ", B), ("30 more saturated and 20 brighter", {})]], 17)
card(s, 6.8, 4.45, 5.9, 2.05, [[("Why the maximum and not the mean?", {"bold": True, "size": 19})],
                              "A reflection seen on the clean tank is already in the reference, so it is not counted as foam."],
     size=17, align=LEFT, pad=0.3, space=6)

# 7
s = new("Step 3  Foam, method B: let the picture set the threshold", """
Second case: foam is there from the start, so there is no clean picture. We begin with colour rules. But colour alone
cannot separate brown foam from brown water, so we use two facts about foam.
First, foam is brighter than the water under it. The histogram of lightness has two hills. Otsu's method finds the best
cut between them by maximising the variance between the two groups. Here the cut is 129.
Second, foam forms thin bright lines. The white top-hat keeps only bright details that are narrower than a given shape, so
it finds these veins whatever the background is.
Depth: Otsu always returns a threshold, even if there is only one hill, and that would cut a closed foam layer in half. So
we only cut when the two groups are at least 50 levels apart and explain at least 60 percent of the variance. Here it is
74 levels and 0.67.""")
picture(s, FIG / "step_foam_refine.jpg", 0.6, 1.5, 7.9, "Colour candidates, refined mask, top-hat response, histogram, clip 3")
text(s, 8.85, 1.5, 3.85, 0.9, [[("Otsu: ", B), ("foam is brighter than its water. Cut between the two hills.", {})]], 17)
formula(s, 8.85, 2.5, 3.85, 0.8, "max  w₀ w₁ (μ₁ − μ₀)²", 22)
text(s, 8.85, 3.55, 3.85, 0.9, [[("Top-hat: ", B), ("foam forms thin bright veins. Keep what an opening removes.", {})]], 17)
formula(s, 8.85, 4.55, 3.85, 0.8, "T(L) = L − (L ∘ b)", 22)
card(s, 8.85, 5.55, 3.85, 0.95, "Cut only if there are two hills: 74 ≥ 50 levels, η = 0.67 ≥ 0.6", DARK, 16, WHITE)

# 8
s = new("Foam result: 5 points of error against hand masks", """
I painted the foam by hand in seven test frames, pixel by pixel. Against these masks the coverage error is 5 points, down
from 7.1 before the refinement. On 15 real photos that were kept out of the tuning it falls from 13.7 to 8.3.
Why do we also report IoU, the overlap of the two areas? Because a coverage can be right for the wrong pixels. In the lower
row, clip 11, the coverage is only 2.1 points off, but the overlap is only 0.35: the system takes a sky reflection for foam
on one side and misses foam on the other, and the two errors cancel.
To be honest about it: over all 48 labels, most of them estimated by eye, the error went up slightly, from 5.2 to 5.6. On
all seven painted frames the estimate by eye is lower than the mask. We trust the masks and the photos more.""")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.6, 1.5, 5.3, 3.7, ["7 hand masks", "15 held-out photos"],
      {"Colour rules only": (7.1, 13.7), "With refinement": (5.0, 8.3)}, (SKY, TEAL), labels="0.0")
text(s, 0.6, 5.2, 5.3, 0.4, "Mean error of the foam coverage (percentage points)", 14, GREY, align=CENTER)
card(s, 0.6, 5.75, 5.3, 0.85, "Over all 48 labels, mostly by eye: 5.2 → 5.6", size=16)
im = cv2.imdecode(np.fromfile(FIG / "handmask_compare.jpg", np.uint8), 1)      # imread cannot open this path
for row, y, label in ((0, 1.5, "Clip 5: 2.1 points off, IoU 0.75"), (6, 3.85, "Clip 11: also 2.1 points off, but IoU 0.35")):
    picture(s, jpeg(im[row * 270:(row + 1) * 270]), 6.3, y, 6.4, "Hand mask, system mask and their comparison")
    text(s, 6.3, y + 1.25, 6.4, 0.4, label, 17, DARK, True)
text(s, 6.3, 5.85, 6.4, 0.7, ["Left: painted by hand. Middle: system.", "Right: green both, red missed, blue wrong."], 15, GREY, space=2)

# 9
s = new("Step 4  Water colour: remove the lamp first", """
A camera does not measure the colour of the water. It measures the water times the colour of the light, plus foam and
reflections.
First we choose the right pixels: without foam, and only the darker part, because reflections are brighter than the water.
The median of these pixels is the colour. We name it in CIELAB, a colour space where distance roughly matches what the eye
sees as difference.
Then we remove the light. If one spot in the picture is known to be neutral grey, any tint it shows comes from the lamp. We
divide by it in linear light. This is the idea of von Kries. In a simulation with five lamps the colour shift falls from
7.5 to 11.7 units to 0.2 to 0.4, and the colour name no longer changes.
Limit: the simulation uses exactly the model that the correction assumes. It proves the arithmetic, not a real lamp. On
site a grey card is needed.""")
picture(s, FIG / "step_colour.jpg", 0.6, 1.5, 12.1, "Selected water pixels, lightness percentiles and the colour plane")
formula(s, 0.6, 5.45, 3.9, 1.15, [[("gain = Y", {}), ("grey", {"sub": 1}), (" / c", {}), ("ref", {"sub": 1})]], 24)
big(s, 4.8, 5.45, 3.8, "7.5 – 11.7", "colour shift ΔE, no reference", ORANGE, 1.15)
big(s, 8.9, 5.45, 3.8, "0.2 – 0.4", "with a grey reference (simulated light)", h=1.15)

# 10
s = new("Step 5  Overflow: watch a place that should never change", """
A spill can be clear water, grey foam or brown sludge, so we do not look for the spill. We draw a zone outside the tank
that should stay dry, learn how it looks when empty, and measure the share of pixels that changed.
One threshold would switch on and off with every ripple. So we use two: the alarm starts at 15 percent and ends below 5. In
between, nothing changes. This is hysteresis, like a thermostat.
The alarm also needs confirmation: three frames, or at least two frames that span a quarter of a second. At 2 frames per
second the alarm comes at most one second after the spill covers 15 percent of the zone, as long as it stays and no frame
is dropped.
Both spills gave exactly one alarm, at 4.38 and 5.38 seconds, and the two clips without a spill gave none.
Limits: these are development clips, the test set has no spill. A person or a shadow that stays for more than about half a
second can raise a false alarm, and a spill that is gone within a second can be missed.""")
picture(s, FIG / "step_overflow.jpg", 0.6, 1.5, 7.9, "Changed pixels in the floor zone and the changed ratio over time")
for i, (name, how, fill, col) in enumerate((("Quiet", "learns the dry floor", PALE, INK),
                                            ("Confirming", "3 frames, or 2 over 0.25 s", SAND, INK),
                                            ("Alarm", "one event per spill", RED, WHITE))):
    step(8.85, 1.5 + i * 1.28, 2.75, 0.85, name, how, fill, col)
arrow(s, 10.2, 2.35, 10.2, 2.78)
arrow(s, 10.2, 3.63, 10.2, 4.06)
text(s, 11.75, 2.35, 0.95, 0.43, "≥ 15 %", 16, DARK, True, anchor=MIDDLE)
text(s, 11.75, 4.06, 0.95, 0.85, ["ends", "< 5 %"], 16, DARK, True, anchor=MIDDLE)
big(s, 8.85, 5.25, 1.85, "2 of 2", "spills reported")
big(s, 10.85, 5.25, 1.85, "0", "false alarms")

# 11
s = new("Step 6  Foreign objects: detect, track, then decide", """
Bottles and bags have no simple visual rule, so here we use a trained network. YOLO finds boxes in one picture. But it has
no memory: a bottle in 100 frames would be 100 detections. ByteTrack links the boxes: it predicts where each object will be
and pairs boxes by overlap. Then a rule decides: an object that stays in the tank for one second gives one event.
This is the weakest step and I want to say so. The model was trained on river pictures. It finds 4 of about 10 objects. The
foam filter, meant to remove false detections, removed two real objects and no false one on our data, so it should go when
the new model comes. Dat is training a model on tank pictures; it fits into the same place without other changes.
The two false events come from a replay that refreshes the stabiliser and foam mask on every frame. With the rate in use,
2 frames per second, the box on clip 8 does not pass, so there is one false event; the same each of three runs.
Depth: why not run the detector at 2 frames per second too? We tried. It still found boxes in 14 of 19 frames, but there
was no event at all. The likely reason: after half a second the object has moved and turned too far, and the tracker cannot
link the boxes.""")
for i, (name, how) in enumerate((("YOLOv8n", "where is something?"), ("ByteTrack", "is it the same one?"),
                                 ("Zone rule", "inside for 1 s: one event"))):
    step(0.6 + i * 4.2, 1.5, 3.7, 0.9, name, how, TEAL if i == 2 else DARK, WHITE)
    if i:
        arrow(s, 0.1 + i * 4.2, 1.95, 0.6 + i * 4.2, 1.95)
picture(s, FIG / "step_objects.jpg", 1.7, 2.65, 9.9, "Five events on clip 4, two of them dropped by the foam filter")
big(s, 0.6, 5.65, 3.7, "4 of ~10", "objects found by the river model", ORANGE, 1.0)
big(s, 4.8, 5.65, 3.7, "2", "false events on 8 test clips", ORANGE, 1.0)
card(s, 9.0, 5.65, 3.7, 1.0, "Weakest step: needs a model trained on tanks (Dat)", DARK, 17, WHITE, True)

# 12
s = new("Count seconds, not frames", """
Analysing 2 frames per second instead of 24 saves most of the time. But it breaks every rule that counts frames, and this
was the most useful lesson of my part.
Example: foam is smoothed with a moving average. If each new frame always has weight 0.3, the memory is 0.12 seconds at 24
frames per second, but 1.4 seconds at 2. The same code becomes slower just because the rate changed.
The solution: calculate the weight from the elapsed time. After a time T the old value has weight e to the minus T over
tau, whatever the rate.
The chart shows the foam error on the eight test clips. With the fixed weight it grows from 5.6 to 7.6. With the weight from
time it stays at about 5.5. The overflow confirmation uses the same idea and is half a second faster at 2 frames per
second.""")
chart(s, XL_CHART_TYPE.LINE_MARKERS, 0.6, 1.5, 7.0, 5.1, ["every frame", "2 per second", "1 per second"],
      {"Fixed weight per frame": (5.6, 6.4, 7.6), "Weight from elapsed time": (5.6, 5.6, 5.4)}, (ORANGE, TEAL),
      "foam error (points)", 10, 2, "0.0", "analysis rate")
text(s, 8.1, 1.6, 4.6, 1.2, [[("Fixed weight 0.3: ", {"bold": True, "color": ORANGE}),
                             ("the memory is 0.12 s at 24 frames/s, but 1.4 s at 2", {})]], 18)
formula(s, 8.1, 2.8, 4.6, 1.0, "α = 1 − exp(−Δt/τ)", 28)
text(s, 8.1, 4.1, 4.6, 1.2, [[("Weight from time: ", B), ("after T seconds the old value has weight exp(−T/τ), at any rate", {})]], 18)
card(s, 8.1, 5.5, 4.6, 1.0, "Same idea in the overflow rule: alarm 0.5 s earlier at 2 frames/s", DARK, 17, WHITE)

# 13
s = new("Four cameras on one laptop", """
Here the complete service runs with four videos at the same time, five runs for each setting. The bars show the share of
frames that were dropped, median of five runs.
When every frame is analysed we lose most of them. The analyzers alone need about one second of work for each second of
video, for a single source. At 2 frames per second three of the four stay below our limit of 20 percent, and clip 2 does
not. So this requirement is only partly met.
Depth: a dropped frame mostly costs smoothness of the preview. A spill that stays is still reported, only a little later.
Both overflows were reported exactly once in all ten runs, even when most frames were lost. A very short disturbance can be
missed.
On a busier computer, and without a GPU, more frames are lost; the numbers are on a backup slide.""")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.6, 1.5, 7.6, 5.1, ["Clip 1", "Clip 2", "Clip 3", "Clip 4"],
      {"Every frame analysed": (66, 79, 75, 61), "2 per second (in use)": (11, 25, 19, 13)}, (SAND, TEAL),
      "dropped frames (%)", 100, 20, "0")
big(s, 8.6, 1.6, 4.1, "1008 → 207 ms", "analyzer work per second of video, 1 source")
big(s, 8.6, 3.15, 4.1, "10 of 10 runs", "reported both overflows exactly once")
card(s, 8.6, 4.7, 4.1, 1.8, [[("Goal: below 20 % dropped", {"bold": True, "size": 19})],
                            "Three of four sources meet it, clip 2 does not: partly met."], SAND, 17, pad=0.25, space=6)

# 14
s = new("A broken camera must not look like a quiet tank", """
A monitoring system has a special duty. If it crashes, people notice. If it calmly shows zero percent foam from a dead
camera, nobody does. So for every part we asked what can fail and gave it a defined result. The rule behind the table is:
unknown is not zero.
How do we know that it works? 486 automated tests run by default. We also tested the tests: we planted 16 faults in the
code, one at a time, and the tests caught all 16. Two tests had to be corrected before that. And in 300 random runs with
clock jumps, detector faults and a full disk, every spill that lasted long enough was stored exactly once.
This does not prove that there are no more faults. Each review round still found some.""")
table(s, 0.6, 1.5, 7.9, [["What fails", "What the operator gets"],
                         ["Camera or network", "“source offline”, then automatic reconnection"],
                         ["One analyzer", "its value is an error, the others go on"],
                         ["Detector hangs", "a fault after 5 s, never “no objects”"],
                         ["Disk full", "alarms wait in memory and are saved later"],
                         ["Clock corrected", "no timer becomes longer or shorter"]], (3, 6), 17, 0.7)
card(s, 0.6, 5.95, 7.9, 0.65, "Unknown is not zero", TEAL, 20, WHITE, True)
big(s, 8.9, 1.5, 3.8, "486", "automated tests run by default", h=1.5)
big(s, 8.9, 3.3, 3.8, "16 of 16", "planted faults caught by the tests", h=1.5)
big(s, 8.9, 5.1, 3.8, "300 of 300", "random fault runs passed", h=1.5)

# 15
s = new("What is shown, and what is not yet", """
In short: foam, overflow, colour and the service work on our videos, and every measured number comes from a script.
What we cannot claim: the videos are generated by an AI model, so they behave as that model imagines water. The spill
results come from development clips. The colour correction was tested with simulated light. And the object detector is weak.
The next step with the largest gain is therefore not a better algorithm but real video from the plant, with a photo of the
clean tank and a grey card in view. Then a detector trained on tanks, then more hand masks, which would allow a small
segmentation network.""")
for x, name, fill, col, items in (
        (0.6, "Works on our videos", PALE, TEAL, ("Foam: 5 points from the hand masks", "Overflow: one alarm per spill",
                                                 "Colour: right name on 7 of 8 clips", "Faults are reported, not hidden")),
        (4.75, "Not shown yet", PALE, RED, ("All videos are AI-generated", "No spill in the test clips",
                                           "Light change only simulated", "Objects: 4 of about 10 found")),
        (8.9, "Next, by expected gain", DARK, SAND, ("1. Real video from the plant", "2. Detector trained on tanks",
                                                    "3. More hand masks", "4. Oil film and sludge flocs"))):
    card(s, x, 1.5, 3.8, 3.9, [[(name, {"bold": True, "size": 22, "color": col})], *items], fill, 18,
         WHITE if fill == DARK else INK, align=LEFT, anchor=TOP, pad=0.3, space=14)
card(s, 0.6, 5.7, 12.1, 0.85, "The largest gain now is real video, not a better algorithm", TEAL, 20, WHITE, True)

# 16
cover("Demo and questions", "Recorded video → CV service → backend → dashboard", "Thank you", """
For the demo we play recorded video: the service reads the clip, and the dashboard shows the foam coverage and an overflow
alert with its picture and video clip.
Thank you. I am happy to take questions. The backup slides have the requirements, the time of each stage, the runs on a
busy computer, and several tanks on one camera.""")

# backup
s = new("Backup: requirements and their status", "Backup. Table 1.13 of the report has the evidence for each row.")
table(s, 0.6, 1.4, 12.1, [["Requirement", "Status", "Evidence and what is missing"],
                          ["Foam coverage", "met on test video", "5.0 points vs 7 hand masks; 8.3 on 15 held-out photos"],
                          ["Overflow", "met on dev video", "2 of 2 spills, no false alarm on 2 clips; no spill in the test set"],
                          ["Foreign objects", "partly met", "4 of about 10 found, 2 after the foam filter; 2 false events"],
                          ["Water colour", "met in simulation", "right name on 7 of 8 clips; stable only with a reference"],
                          ["Several tanks, HTTP API", "met", "one clip divided into two tanks; contract and tests"],
                          ["1–2 frames/s, 4 sources", "partly met", "3 of 4 below 20 % dropped; 2 of 4 on a busier computer"],
                          ["Camera movement", "met on one clip", "pan and zoom on clip 10; no parallax"],
                          ["Failures visible", "met", "every case in the failure table has a defined result"],
                          ["Reproducible", "met", "fixed split, scripts, stored logs; labels by eye"],
                          ["No GPU", "partly met", "GPU hidden: no errors, 12–40 % dropped, fewer object events"]],
      (3, 2.2, 7), 15, 0.49)

s = new("Backup: time of each stage", """
Backup. Measured on 10 December on clip 4, 1280 by 720, laptop with an RTX 3060. These are elapsed times, not processor
load. At 2 frames per second the transform is estimated twice per second and reused for the other 22 frames.""")
table(s, 0.6, 1.5, 12.1, [["Stage", "ms per frame", "every frame (ms per s of video)", "2 per second (ms per s)"],
                          ["Stabiliser, estimate and warp", "22.7", "545", "45"], ["Stabiliser, warp only", "5.6", "–", "123"],
                          ["Foam coverage", "9.1", "218", "18"], ["Water colour", "4.0", "96", "8"],
                          ["Overflow", "6.2", "149", "12"], ["Sum for one source", "", "1008", "207"],
                          ["Detector and tracker, GPU / CPU", "23.7 / 34.0", "own thread", "own thread"]], (4, 2, 3.6, 3), 17, 0.6)

s = new("Backup: a busier computer, and no GPU", """
Backup. 15 runs on 14 December with 15 to 52 percent of the processor already in use. Median of five runs, worst run in
brackets. The load changed from run to run, so the rows should not be ranked against each other. No errors in any run.""")
table(s, 0.6, 1.5, 12.1, [["Setting", "Cores busy", "Clip 1", "Clip 2", "Clip 3", "Clip 4"],
                          ["Every frame, GPU", "4.4–4.8", "70 (72) %", "82 (85) %", "78 (80) %", "68 (75) %"],
                          ["2 per second, GPU", "3.7–4.7", "12 (22) %", "35 (55) %", "23 (34) %", "18 (40) %"],
                          ["2 per second, no GPU", "5.3–6.3", "24 (35) %", "27 (27) %", "40 (48) %", "12 (13) %"]],
      (3.2, 1.8, 1.8, 1.8, 1.8, 1.8), 17, 0.7)
text(s, 0.6, 4.45, 12.1, 0.4, "Dropped frames: median of five runs, worst run in brackets", 14, GREY)
big(s, 0.6, 5.15, 5.85, "15 of 15 runs", "both overflows reported exactly once, no errors")
big(s, 6.85, 5.15, 5.85, "2–3  →  0–1", "object events on clip 4 at 2 per second, GPU → no GPU", ORANGE)

s = new("Backup: several tanks on one camera", """
Backup. The frame is decoded and stabilised once and shared. Each tank has its own analyzers and spill zones, and every
value and event carries the tank id. Checked on clip 3 divided into two halves. This checks the bookkeeping, not the
accuracy: we have no video of two real tanks.""")
card(s, 0.6, 1.5, 5.8, 4.6, ["tanks:", "  - id: tank_a", "    analyzers:", "      foam_coverage: {roi: [...]}", "  - id: tank_b",
                             "    analyzers:", "      foam_coverage: {roi: [...]}", "      overflow:",
                             "        - {zone_id: floor, roi: [...]}", "        - {zone_id: back_wall, roi: [...]}"],
     DARK, 14, WHITE, align=LEFT, font="Courier New", pad=0.3, space=4)
big(s, 6.9, 1.5, 2.75, "52–56 %", "foam, tank A")
big(s, 9.95, 1.5, 2.75, "50–67 %", "foam, tank B")
big(s, 6.9, 3.05, 5.8, "1 event", "tagged tank_b, zone floor; the back wall stayed quiet")
card(s, 6.9, 4.6, 5.8, 1.5, "The picture is decoded and stabilised once. Each foam analyzer then takes about 15 ms per analysed frame.",
     size=17, pad=0.3)

prs.core_properties.title = "Reading a wastewater tank from video"
prs.core_properties.author = "Pham Anh Quan"
prs.save(ROOT / "docs/slides/cv_slides_draft.pptx")
print(len(prs.slides), "slides")
