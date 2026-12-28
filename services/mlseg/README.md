# mlseg – learned forceps/shadow keypoint model

Drop-in replacement for `services/detector` (same HTTP API, live worker, MJPEG, `/segment` for the orchestrator).
A ResNet34 + UNet predicts 6 heatmaps: `left_tip`, `right_tip`, `left_shadow`, `right_shadow`, `forceps_junction`,
`shadow_junction`, plus (rod models, see [Rod](#rod-red-capsule-and-its-shadow)) `rod_end` and `rod_shadow_end`.
Gaussian targets make training tolerant of labels that are not pixel-perfect.

## Use
```bash
# weights: services/mlseg/weights/last.pt  (git-ignored, 86 MB) - `make weights` fetches them from musicanalyzer.cc,
#          `make publish-weights M="note"` publishes a new version (see scripts/publish_model.sh)
docker compose --profile ml up -d --build segmenter      # :8002, then set the orchestrator detector URL to http://segmenter:8000
cd services/mlseg && MLSEG_CKPT=weights/last.pt pytest    # needs torch, timm, ../detector installed
```
Env: `MLSEG_CKPT`, `MLSEG_DEVICE` (cuda/mps/cpu, auto), `MLSEG_MIN_SCORE` (default 0.3: forceps tips/junction),
`MLSEG_SHADOW_MIN_SCORE` (default 0.1: shadow tips - low confidence there still means an accurate position, measured),
`MLSEG_ROD_MIN_SCORE` (0.3) / `MLSEG_ROD_SHADOW_MIN_SCORE` (0.2) for the rod, `MLSEG_SHADOW_HOLD_S` (0.5: forceps tips seen but
not their shadow -> keep the last tip-to-shadow offset for at most this long, reported as shadow reason `held`, thin rings in
the live view, see [Holding a lost shadow](#holding-a-lost-shadow)), `MLSEG_PICK` (1; 0 = each channel's strongest peak as before, see below), `MLSEG_LIGHT` (1; 0 = picking without the
light's rays, see below), `MLSEG_TRACKER` (0; 1 = start with the [height tracker](#height-tracker-live-off-by-default) on),
`MLSEG_TRACKER_CKPT` (default `tracker.pt` next to `MLSEG_CKPT`; without that file there is no tracker). Speed: ~10 ms/frame on GPU,
~500 ms on CPU (768 px input).

## Picking the tips among the peaks (`picking.py`)
The net has one heatmap per keypoint, and taking each one's strongest peak fails in a typical way: the left and the
right channel fire on the same jaw (or the same shadow prong) and the other one is only the second peak of one of them
- on the hard hand-labelled frames of the forceps video that is the usual 35 px error. `Picker` therefore looks at the
three strongest peaks of the four tip channels together and takes the most plausible picture:

* every strong peak wants an explanation (two strong spots are two tips, whatever channel they are in);
* the shadows of jaws that open across the tool are the jaws' gap apart, 0.9-1.5 x enlarged (measured on all videos:
  parallel within a few degrees) - a weak shadow peak exactly there counts, a stronger one elsewhere does not;
* left is left of the heading (junction -> tips), and nothing jumps: a fading tip that stays where it was is kept
  (down to 0.1 / 0.05 for shadows), the last tips break ties;
* a hidden tip is placed from the other three points and reported with reason `inferred`: the shadow tip behind the
  tool or inside another shadow (jaws' gap away from the visible one), and the jaw behind the other jaw when the
  shadow still shows both (under the tool, where its shadow says). Not when the jaws open along the tool (one above the
  other: their shadows can coincide) or the visible shadow tip is uncertain (< 0.2).

Apart from the light's rays (next section) it never reports less than the strongest peaks alone would. Whole videos, run like live (`scripts/eval_videos.py
--detector ml [--no-pick]`), rod-capable weights r4b (published as v2, what `make weights` fetches):

| | strongest peak | picked |
|---|---|---|
| forceps video, 14 hard hand-labelled frames not trained on: shadow tips within 10 / 25 px | 79 / 86 % | 86 / 96 % |
| forceps video: shadow tips jumping > 25 px off their track | 95 frames | 46 |
| rod video: forceps found, on/off switches | 89.9 %, 310 | 94.2 %, 136 |
| long rod clip: forceps found, on/off switches | 86.4 %, 388 | 91.0 %, 174 |
| container video (easy) | unchanged | unchanged |

The earlier v1 weights (no rod channels, `make weights V=v1`) gain more, having more to fix: long rod clip forceps found 73.6 -> 88.2 %,
switches 772 -> 312; rod video 77.4 -> 91.2 %, 684 -> 258; the 14 hand-labelled frames 79 / 89 -> 89 / 100 %. Picked,
both weights are level on the forceps video; r4b stays ahead where there is a rod (and only r4b finds the rod).
No measurable cost (16.2 -> 16.3 ms per frame including decoding the peaks). A single image (`/detect`) is picked
without memory; only the live stream remembers the previous frame. (The rod video is the long rod clip from its
frame 878 on - one recording, not two.)

### The light's rays (`picking.Light`)
A shadow lies on the line from the light through the point that casts it, whatever the height of the point and the
shape of the retina. In the image, all lines tip -> shadow therefore meet in one point, the image of the light (outside
the frame or not). Measured on the three recordings, with one point per recording fitted to the certain forceps tips
and their shadows: half of the shadow tips are within 1.2 deg of their ray (container video 0.3 deg), and so are the
rod's shadow ends (1.2 deg, 90 % within 4.5), which were not used for the fit. One common direction (a far away
light) misses by 7-9 deg. The point is not the same in every recording and moves a little when the lamp does.

Why it matters: on rod footage 14 % of the reported forceps shadow tips were more than 8 deg off their ray, most of
them uncertain peaks (score < 0.3) sitting on the end of the *rod's* shadow - stable for seconds, so they never showed
up as jumps. `Light` learns the point while running (the last 1500 certain lines tip -> shadow and rod end -> rod
shadow end, the worst fifth not trusted, refitted every 15 frames, forgotten when the eye circle changes) and the
picker uses it in three places:

* among the peaks, a shadow off its jaw's ray is less likely (no say when one spot stands for two tips: one of them is
  hidden then and the spot is only the other one's);
* a shadow tip below 0.5 that is off its jaw's ray is dropped (tolerance 8 deg plus what 6 px of position noise and the
  spread of the fit allow; the uncertain ones split there: within ~8 deg or 16+ deg away). Certain ones stay, right or
  wrong - the lamp may have moved, and they are what the point is learned from;
* one visible shadow spot for two open jaws belongs to the jaw on whose ray it lies.

Until 60 certain lines were seen, and wherever the lines seen so far do not tell the direction, nothing changes.

| r4b, picked | without the rays | with |
|---|---|---|
| reported shadow tips > 8 deg off their ray (one point per recording, fitted offline): rod video | 14.0 % | 6.3 % |
| ... forceps video (no rod) | 8.1 % | 5.2 % |
| forceps shadow tips on a rod shadow end and off the ray, rod video | 455 | 14 |
| shadow tips jumping > 25 px off their track: forceps video / rod video / long rod clip | 46 / 134 / 153 | 29 / 65 / 73 |
| 14 hand-labelled frames not trained on: shadow tips within 10 / 25 px | 86 / 96 % | 89 / 100 % |
| forceps found: forceps video / rod video / long rod clip | 86.6 / 94.2 / 91.0 % | 86.6 / 94.2 / 91.1 % |
| forceps with a shadow (seen, placed or held): same | 93.9 / 98.9 / 97.7 % | 93.0 / 98.1 / 95.6 % |
| container video | | unchanged |

The price is the last but one row: a dropped shadow is first held (last tip -> shadow offset, 1 s) and then missing,
where there was a wrong one before. Of 16 changed frames looked at on the rod video, 7 were clearly better (off the
rod's shadow end, second prong found, left/right the right way round), 8 much the same and 1 worse (a weak but about
right tip dropped where the forceps shadow runs into the rod's). No measurable cost (~15 ms per frame either way).
Tried and not kept: accepting weak shadow peaks (0.03-0.3) just because they lie on the ray - in frames where the
shadow is only held, a third have such a peak, but as often on bare retina or the rod's shadow as on the shadow tip.

What is left is mostly not the picker's to fix (rod video, r4b): the forceps are lost in 5.8 % of the frames, nearly
all with the tips behind the rod or outside the view; in 30 % the shadow is not seen but held, a few frames at a time
(255 stretches, median 4 frames, 8 of them run out) - at the rim of the view, where it falls outside, and where the
tool is high above the retina and its shadow wide and blurred, which the net scores 0.03-0.07. The latter needs
labelled frames of that kind, not post-processing.

(Numbers of this section and of r5/r6 below were taken with the old hold: 1 s, without conditions.)

### Holding a lost shadow
The offset tip -> shadow is the height above the retina. Kept while the tool moves, it shows a tool that went down as still
being high. Against the simulator's log (2026-12-17, next section) 57 % of the held shadows were more than 25 px off, and
34 % were held while the real shadow was outside the view. A shadow is now held only while all of this is true:
both shadow tips scored >= 0.2 when last seen, the tips moved < 15 px since, < 0.5 s passed, and the held tips are inside
the eye circle (0.97 of the radius). Whole chain with r4b, frames with the shadow in view, camera and trocars right:

| 3D tip, old -> new hold | r1 | r2 | r3 |
|---|---|---|---|
| shown | 86.2 -> 71.2 % | 86.6 -> 72.0 % | 84.8 -> 76.7 % |
| within 1 mm of the truth | 76.7 -> 68.5 % | 76.4 -> 68.7 % | 81.3 -> 76.1 % |
| **wrong by more than 1 mm** | **9.5 -> 2.7 %** | **10.2 -> 3.3 %** | **3.5 -> 0.6 %** |

The price is the first row: the 3D is missing more often, because most good holds go too. The thresholds were picked
on r1 and r2 and r3 agrees, but it is not a fully independent check: a first look at distance and age had included r3.

### Trying it in the weights: r5 (not published)
`scripts/gen_rod_rays.py` makes forceps-shadow labels for rod footage with the live detector (picker, light) as the
teacher: frames where all four tips are certain and on their rays, and gaps of up to 90 frames between two such
frames, bridged by interpolating the offset tip -> shadow - the model's own weak peak within 14 px of that, else the
interpolation if the offset changed < 20 px. Every label must lie on its jaw's ray, in the lit view and not on the rod
(a shadow tip on the rod is not there to see: the rod only shows the shaft's shadow as a dark band; the stream treats
a shadow pixel on the rod as a point of the rod). 716 certain + 243 bridged frames (the earlier round: 123), 12
bridged ones looked at, all on the visible shadow tip. `gen_rod.py --shadow-needs-tips` no longer labels a shadow
absent where the forceps-only model sees the tips but no shadow (82 frames).

r5a = the r4b recipe with that rod set, r5b = r4b fine-tuned on it; picked, with the rays:

| | r4b (v2) | r5a | r5b |
|---|---|---|---|
| rod video, blocks never trained on (1600 frames): forceps with a seen shadow / held | 67.6 / 31.4 % | 71.6 / 27.7 % | 71.7 / 28.3 % |
| ... shadow jumps | 22 | 14 | 22 |
| long rod clip before the rod video starts (878 frames, not trained on): seen shadow | 24.3 % | 28.1 % | 28.8 % |
| forceps video: seen shadow / held / jumps | 84.4 / 8.7 %, 29 | 82.6 / 12.8 %, 34 | 82.1 / 11.6 %, 43 |
| forceps video, 14 hand-labelled frames: shadow tips within 10 / 25 px | 89 / 100 % | 89 / 100 % | 89 / 100 % |
| container video | | unchanged | unchanged |

On the held-out rod blocks r5a sees the shadow in 91 frames where r4b only held one and loses it in 26; the 8 added
ones looked at are on the shadow tip. The forceps video did not gain anything from rod labels and came out slightly
worse - run-to-run noise, as the next round shows.

### r6: the forceps video labelled the same way, and how much is noise (not published)
The same teacher over the forceps video (`gen_rod_rays.py`, blocks 1000:1500 3100:3500 4000:4700 kept out, they hold
the 14 hand-labelled frames: 387 certain + 128 bridged frames), built into a second `--rod` folder with
`gen_rod.py --shadow-needs-tips --extra-wins --no-rod`. Runs: **r4s** = the r4b recipe again with `--seed 1` (what
two runs of one recipe differ by), **r6a** = r4b recipe on both folders with the forceps video's rod rows absent,
**r6c/r6d** = the same with those rows ignored (two seeds), **r6e/r6f** = r4b fine-tuned gently on them (8 epochs,
lr 1e-4, two seeds). Picked, with the rays; shares are of the frames with a forceps:

| never trained on | r4b (v2) | r4s | r6a | r6c / r6d | r6e / r6f |
|---|---|---|---|---|---|
| rod video blocks (1600): shadow seen | 67.6 % | 67.6 % | 71.8 % | 71.6 / 75.5 % | 73.5 / 74.4 % |
| ... from a peak >= 0.3 | 48.4 % | 46.9 % | | 55.0 / 55.5 % | 53.4 / 54.8 % |
| ... the rod itself found (frames) | 1344 | 1362 | 1236 | 1273 / 1267 | 1307 / 1321 |
| long clip before the rod video (878, a cube instead of the rod): shadow seen | 24.3 % | 27.5 % | 31.2 % | 26.2 / 33.4 % | 28.9 / 34.0 % |
| ... from a peak >= 0.5 | 19.5 % | 19.3 % | | 20.0 / 20.3 % | 19.9 / 20.0 % |
| ... seen and > 8 deg off the ray (frames) | 10 | 12 | | 17 / 40 | 27 / 48 |
| forceps video, held-out blocks (1600): shadow seen | 91.8 % | 88.0 % | 92.0 % | 91.3 / 91.1 % | 91.5 / 90.7 % |
| ... from a peak >= 0.5 | 62.0 % | 54.6 % | | 62.5 / 59.1 % | 58.9 / 53.0 % |
| forceps video, all frames: shadow seen / jumps | 84.4 %, 29 | 80.9 %, 27 | 85.0 %, 24 | 84.5 / 84.7 %, 20 / 14 | 85.2 / 85.5 %, 14 / 24 |
| 14 hand-labelled frames: shadow tips within 10 / 25 px | 89 / 100 % | 89 / 100 % | 89 / 100 % | 89 / 100 % both | 89 / 100 % both |

* Two runs of the same recipe differ by up to 4 points of "shadow seen" and 7 points of confident peaks on the
  forceps video: nothing smaller than that is a result. By that measure the forceps video is unchanged by all of it.
* The gain next to the rod is real: +5 to +7 points of shadows from a real peak on the blocks never trained on, in
  every run with the new labels and not in the control.
* It costs rod detections on those blocks (scores of 0.4-0.6 in r4b fall under the 0.3 threshold, the rod is plainly
  there): -8 % with the forceps video's rod rows absent, -5 % with them ignored (what `--no-rod` does now), -2 to
  -3 % with the gentle fine-tune.
* The other added detections are weak peaks, and of 8 doubtful ones looked at enlarged 4 are wrong: on a corner of
  the cube's shadow (3) and on the end of the rod's shadow (1). The cube is in no training frame.

None of them is published: better in one place, slightly worse in two, and the labels come from the model itself,
so a round can only spread what it already does where it is certain. What is missing is footage and ground truth of
the hard cases (tool high above the retina, shadows of other objects), not another round.

## Ground truth from the simulator's log (2026-12-17)
The simulator logs the pose of the eye, the forceps and the lamp. `gen_sim.py` casts each jaw tip from the lamp onto the
retina, which gives both shadow tips without asking any shadow detector - also where they overlap, are blurred or hidden.
About 1 px (median) from the shadows r4b is certain of; not valid while the tip touches the retina (< 0.15 mm).
```bash
python scripts/gen_sim.py run.mp4 --ckpt weights/last.pt --gt run.npz [--train-out data/run --skip A:B]   # log CSV next to the video
python scripts/eval_sim.py run.mp4 --gt run.npz --ckpt new.pt [--apart A:B]                               # scores per situation
```
Three recordings that r4b never saw (r1 10-53-27, r2 11-06-53, r3 11-28-54), the net's picked shadows without hold:

| r4b | r1 | r2 | r3 |
|---|---|---|---|
| both forceps tips within 10 px | 95 % | 94 % | 98 % |
| both shadow tips within 10 px | 61 % | 63 % | 72 % |
| shadow reported > 25 px off | 20 % | 17 % | 11 % |
| jaws open, shadows overlapping: both within 10 px | 5 % | 15 % | 0.4 % |

So the forceps is fine and the shadow is the weak spot. **Open: overlapping shadows.** When the tool is turned so that both
shadows fall on one spot, r4b puts them side by side or on the front one; no rule after the net repairs that.
**Why:** the old training labels often had both shadow tips on one spot while the jaws were open (rod4 130 of 562, rod5 326 of
1106, train18 122 of 1278 frames), so the net learnt it. `data.drop_merged` now ignores the contradicting pair.

### Fine-tuning on the recordings (not published: r4b stays)
`finetune.py` continues from r4b on two recordings plus the old data; the third recording is held out. Two recipes with two
seeds each (shadows hidden under the tool ignored, or taught at their true place). 3D of all frames with the shadow in view,
through the live code, calibration from the other two recordings:

| held out | model | right (< 1 mm) | wrong > 1 mm | wrong > 2 mm | < 1 mm above the retina: right / wrong |
|---|---|---|---|---|---|
| r1 | r4b | 77.4 % | 2.00 % | 0.75 % | 97.5 / 0 % |
| r1 | mean of the 4 runs | 94.7 % | 2.37 % | 1.55 % | 100 / 0 % |
| r1 | half r4b, half that mean | 91.3 % | 1.83 % | 1.52 % | 100 / 0 % |
| r1 | same, with thresholds | 84.8 % | 0.42 % | 0.28 % | 97.5 / 0 % |
| r3 | r4b | 80.8 % | 0.32 % | 0.14 % | 69.0 / 0.05 % |
| r3 | mean of the 4 runs | 89.8 % | 4.26 % | 1.16 % | 82.9 / 4.90 % |
| r3 | half r4b, half that mean | 87.3 % | 1.33 % | 0.30 % | 78.6 / 2.50 % |
| r3 | same, with thresholds | 81.7 % | 0.44 % | 0.12 % | 61.3 / 0.54 % |

Thresholds: the more certain shadow tip >= 0.25 and the other >= 0.1 (held and inferred tips exempt from the respective one).
They, and the share of r4b, were chosen on r1 and r3, so these numbers are slightly optimistic.

- The new models see far more shadows, but guess at faint ones; near the retina on r3 that means more wrong depths than r4b.
  Not acceptable, so nothing was published and the thresholds are not in the code.
- Averaging the weights with r4b's keeps most of the gain with fewer wrong depths and less change on the old videos
  (certain shadows of the old forceps video moved > 25 px: 8 -> 3 %).
- **The log is right near the retina** (checked, as the verdict hangs on it): where the net is certain of both shadow tips, its
  3D is 0.09-0.32 mm (median) from the log at 0.15-1 mm height, reading 0.02-0.19 mm lower, and 18 raw frames of r3 looked at
  agree. Weaker below 0.3 mm (few certain frames); under 0.15 mm is left out. Nearly closed jaws get one label between the tips.
- All 11 wrong frames < 1 mm of the half/half model with thresholds on r3 are "held" or "inferred" shadows, i.e. the rules
  after the net, which the thresholds partly exempt.
- A rule "a shadow tip on the jaw tip while the other is far off is wrong" removes some errors but also right frames.
- Remaining errors: very faint shadows placed too far along, and one shadow tip put on the jaw tip (optic disc).
- **Stricter rules after the net** (fixed before looking; no threshold tuned again; live replay, all errors counted):
  A = the thresholds apply before the hold, B = A and an inferred shadow is never held, C = B and a hidden tip is only
  inferred from one that is certain (0.5).

  | right / wrong > 1 mm / wrong > 2 mm | r1 | r3 | r3 < 1 mm: right / wrong |
  |---|---|---|---|
  | r4b as is | 76.8 / 2.58 / 1.33 | 80.8 / 0.37 / 0.19 | 69.0 / 0.05 |
  | half/half + A | 87.7 / 1.24 / 1.07 | 83.4 / 0.60 / 0.13 | 65.7 / 0.59 |
  | half/half + B | 86.9 / 1.24 / 1.07 | 82.5 / 0.45 / 0.07 | 63.5 / 0.20 |
  | half/half + C | 86.0 / 1.25 / 1.08 | 81.5 / 0.43 / 0.02 | 63.1 / 0.00 |

  C removes the wrong depths near the retina, also with a third or two thirds of the new weights (0 / 0.15 %), but the shadow
  is shown less there than with r4b, so it still does not pass. With r4b itself, B and C without the thresholds remove
  almost no errors and A costs 11 points of right frames < 1 mm on r3: r4b keeps its rules.

### Height tracker (passed the exam on r2, not in the live code yet)
With the tip and the light known, a shadow can only lie on one line, so the only unknown is the depth of the tool. The tracker
reads the shadow heatmaps at the place every depth implies (within ~6 % of the offset sideways, as the light is only known
roughly), holds both jaw tips within 0.62 mm of each other, and sums the evidence over time (causal Bayes filter, 0.1 mm steps). It shows a
position when 99 % of the probability lies within 1 mm. It replaces picker, hold and inferred tips for the shadow. What a heatmap score is
worth is learnt from recordings other than the scored one: one table for all depths; a table per depth zone overfitted.

Half/half model + tracker against r4b with the live rules. Settings were chosen on r1 and r3; r2 was run once, after setup and pass
criteria had been written down. right / wrong > 1 mm:

| | r1 r4b | r1 tracker | r3 r4b | r3 tracker | **r2 r4b** | **r2 tracker** |
|---|---|---|---|---|---|---|
| all | 76.8 / 2.58 | 83.2 / 0.75 | 80.8 / 0.37 | 85.6 / 0.22 | 80.6 / 2.56 | 82.8 / 0.43 |
| < 1 mm above the retina | 97.5 / 0 | 99.4 / 0 | 69.0 / 0.05 | 87.0 / 0.05 | 94.3 / 0.37 | 99.4 / 0.24 |
| 1-3 mm | 88.4 / 0 | 97.2 / 0.31 | 77.6 / 0.10 | 81.6 / 0.92 | 91.6 / 1.11 | 89.5 / 2.32 |

On r2 (5 s blocks) fewer wrong depths is beyond chance (-3.5 .. -1.1 points), more right ones is not (-0.5 .. +5.0).
- **Open: 1-3 mm.** More wrong depths than r4b on all three, mostly "touching" while the tool is 1-2.5 mm up. The raw frames show
  a gap between jaw and shadow, so the log is right. On r2 the shadow tips are inside another object's wide shadow there.
- **Whole jaw shadow, first try after the exam** (`line.py`, `trk5.py`: how dark the image is along the jaw shadow each depth implies,
  worth learnt from other recordings, weight .3). right / wrong > 1 mm: r1 86.6 / 0.84, r2 85.0 / 0.68, r3 87.3 / 0.06; wrong frames at
  1-3 mm 2 -> 1, 25 -> 13, 27 -> 5. But r2 has more wrong > 3 mm (0.29 -> 0.68 %) and out of view (11.2 -> 17.1 %), and the frames in the
  wide shadow still read ~0.3 mm: its edge is a dark line too. Next: a heatmap channel for the jaw shadow, labelled from the log.
- **Whole jaw shadow, learnt** (`ftl.py`, `nline.py`, `trk6.py`, same fixed tracker settings, line weight .3; one training seed). Two more channels, left / right
  jaw shadow, labelled from the log, 4 epochs from the split's own average, then half r4b. A = that; B = A + artificial dark bands over the shadow.
  right / wrong > 1 mm, model never saw the recording:

  | | r1 | r2 | r3 |
  |---|---|---|---|
  | exam tracker | 83.2 / 0.75 | 82.8 / 0.43 | 85.6 / 0.22 |
  | A, tips only | 89.2 / 0.68 | 86.9 / 0.62 | 88.0 / 0.15 |
  | **A, tips + line** | **94.1 / 0.57** | **90.6 / 0.37** | **90.9 / 0.05** |
  | B, tips + line | 94.1 / 0.92 | 90.2 / 0.43 | 91.3 / 0.10 |

  A at 1-3 mm: wrong frames 2 -> 2, 25 -> 33, 27 -> 2. Out of view, wrong: 0.6 -> 0.1, 11.2 -> 3.1, 0.9 -> 3.5 %. Below 1 mm on r2 wrong 0.24 -> 1.34 %.
  B does not help, dropped. Part of the gain is the longer training itself (tips-only row).
  43 of A's 58 wrong frames on r2 (in view) are one place (3867-3907, 3988-3995): both shadow tips inside another object's wide shadow, shown as touching at
  1-2 mm. The line channels hardly respond there, but the end of the thick shaft shadow (the junction) is in plain sight: use it as evidence next.
  Not an exam: r1-r3 were all looked at before. Needs a new recording before it goes live.
- **End of the shaft's shadow as extra evidence** (`step.py`, `jgen.py`, `ftj.py`, `njun.py`, `trk7.py`, weight .3). The shadow turns from thin to thick 2.15 mm behind
  the tips (2.12 / 2.21 / 2.13 on r1 / r2 / r3). The old `shadow_junction` labels mix this edge with the fork of the jaws; C = A's training + this edge from the log, D = mean of A and C.
  right / wrong > 1 mm, false touch = frames shown < 0.5 mm at a true height >= 1 mm (out of view included):

  | | r1 | r2 | r3 |
  |---|---|---|---|
  | A, tips + line | 94.1 / 0.57, 5 | 90.6 / 0.37, 79 | 90.9 / 0.05, 27 |
  | C, tips + line | 93.8 / 0.46, 5 | 89.8 / 0.30, 40 | 91.5 / 0.57, 87 |
  | **C, + shaft** | 95.0 / 0.24, 2 | 90.6 / 0.16, 17 | 91.9 / 0.67, 84 |
  | D, tips + line | 94.1 / 0.38, 6 | 90.8 / 0.35, 146 | 91.3 / 0.58, 83 |
  | D, + shaft | 94.9 / 0.38, 3 | 91.4 / 0.20, 125 | 91.6 / 0.79, 67 |

  With the network unchanged the clue gives more right frames and fewer false touches on every recording (A too), but more wrong ones at 1-3 mm on r3 (A 2 -> 29,
  C 63 -> 72, D 48 -> 73 frames). r2's place with the tips in another shadow: second part fixed, first part (3867-3907) partly.
  r3 with C: 52 of the wrong frames are one place (2405-2456) with a very faint shadow, all evidence weak; averaging (D) does not cure it.
  Next: show nothing when all evidence is weak. No more variants on r1-r3 without a new recording.
- **No depth when all evidence is weak** (`weak.py`): support = sum of the log-likelihood ratios of tips, jaw lines and shaft end at the shown depth, averaged causally over
  ~10 frames; hidden below a cut-off learnt on the other recordings (costs 2 % of their right frames, fixed before looking). C + shaft, without -> with the rule:

  | | r1 | r2 | r3 |
  |---|---|---|---|
  | right / wrong > 1 mm | 95.0 / 0.24 -> 92.5 / 0.20 | 90.6 / 0.16 -> 87.9 / 0.11 | 91.9 / 0.67 -> 90.9 / 0.33 |
  | false touch, frames | 2 -> 1 | 17 -> 6 | 84 -> 43 |
  | real touch (< 0.5 mm) shown | 100 -> 100 % | 99.3 -> 99.3 % | 95.6 -> 92.9 % |

  A 5 % cut-off leaves 1 / 3 / 6 false-touch frames but only 88.9 / 83.3 / 88.6 % right and 81.5 % of the real touches on r3. Choose on a new recording, not here.
  This (C + shaft + 2 % rule) is the frozen candidate for the next exam.
- Shadow out of view: a wrong depth is shown in 11.2 % of those frames on r2 (r4b 8.2 %).
- The light must be known to ~0.5 mm; 1 mm off sideways costs up to 32 points of right frames higher up (< 1 mm: no loss).
- r2 is used up: the next change needs a new recording as its exam. Old videos were not run through the tracker (no calibration or log).
- Code: `~/bober/kap/runs/sim/code` on maps (`evid2.py`, `hmm.py`, `hmm2.py`, `trk3.py`, `exam.py`), plan and result `work/EXAM_PLAN.txt`, `work/exam.txt`.

### Height tracker, live (off by default)
`src/mlseg/tracker.py` is the frozen candidate above. Switch: *Height tracker (experimental)* in the orchestrator's source
panel (works while running, is remembered), `POST /config {"tracker": true}` on the segmenter, or `make ml-cam TRACKER=1`.
Off, nothing changes. The switch only appears when `weights/tracker.pt` exists: `make weights` fetches it next to `last.pt`,
`make publish-tracker M="note"` publishes a new one (own versions, folder `tracker/` on the same host).

* It needs an eye circle and the calibration (read from the orchestrator every 2 s); until then the normal rules apply and
  the state next to the switch says what is missing.
* It hands on the two shadow points its height implies (shadow reason `tracked`). Not certain -> no shadow, nothing is
  pushed, the 3D view keeps the last position.
* Upside-down images: it steps aside, so the orchestrator's check still reports them.
* Cost on the Mac: ~9 ms per frame on top of ~70.

* Fewer frames per second: a frame's weight grows with the time since the last one (set at 30 fps, at most 1). With a fixed weight a
  slow computer gathered too little evidence and hid right heights. Same evidence replayed at 7.5 fps with the calibration of that day,
  right / wrong, fixed weight -> by time (only r2 was unseen by both networks):

  | | r1 | **r2** | r3 |
  |---|---|---|---|
  | t1 | 88.6 / 0.00 -> 95.5 / 0.12 % | 82.7 / 0.00 -> **88.8 / 0.02 %** | 87.6 / 0.12 -> 93.0 / 0.26 % |
  | with retina map | 94.6 / 0.04 -> 97.7 / 0.16 % | 91.2 / 0.02 -> **94.4 / 0.05 %** | 96.5 / 0.09 -> 98.5 / 0.09 % |

  Checked again with networks that never saw the recording and the eye's position found by the tracker itself, also 7.5 fps:
  t1 90.3 / 0.06 -> 96.0 / 0.06 (r1), 88.4 / 0.00 -> 93.2 / 0.00 (r2), 86.1 / 0.04 -> 91.5 / 0.04 % (r3); with retina map
  93.6 / 0.18 -> 97.6 / 0.18, 94.3 / 0.00 -> 96.5 / 0.16, 91.8 / 0.21 -> 93.9 / 0.13 %. The tables of live results below are
  from before this change.

* Both ways round: while the tracker works, every other frame goes into the network turned by 180 deg (`Segmenter.peaks(turned=)`,
  the heatmaps are turned back). A scene can be misread one way round for seconds: r3 frames 10690-10850 showed 3.5 mm at 1.9 mm
  true in all 4 replays with the image turned (`ROT=180`), and nothing in the 4 as recorded. No extra network runs, nothing to tune.
  Changed live code, 15 fps, unseen recordings, eye found by itself, right / wrong %:

  | | as recorded, before | turned, before | turned, now | as recorded, now |
  |---|---|---|---|---|
  | t1 r1 | 95.2 / 0.12 | 93.4 / 0.00 | 94.4 / 0.03 | |
  | t1 r2 | 93.0 / 0.02 | 92.6 / 0.02 | 93.0 / 0.06 | |
  | t1 r3 | 91.3 / 0.08 | 90.4 / 0.56 | 90.8 / 0.00 | 91.0 / 0.02 |
  | map r1 | 97.5 / 0.15 | 96.6 / 0.57 | 96.7 / 0.30 | |
  | map r2 | 96.2 / 0.19 | 96.0 / 0.06 | 96.2 / 0.11 | |
  | map r3 | 94.0 / 0.17 | 94.2 / 1.27 | 94.5 / 0.06 | 94.3 / 0.06 |

  Found on r3 and judged on the same three recordings: a new one has to confirm it. Two network runs per frame, averaged, were no better.

* The rod is tracked as before. Its ends / shadow found by r4b and by the tracker's weights (every 60th frame): r1 87 / 51 % and 88 / 65 %,
  r2 86 / 57 % and 88 / 68 %, 0.7-1.4 px apart (r3 shows hardly any rod).

#### Finding the eye's position (`autocal.py`)
The tracker needs light and camera to a few tenths of a mm, and the eye does not sit the same on two days. With the
calibration of 2026-11-09 on the recordings of 2026-12-17 (image turned) it got only 18.8 % of the heights right on r2 (87 % with a
calibration of that day) and showed nothing above 3 mm. So it first finds the eye itself:

* Clear, different frames are collected; from 100 on, the turn of the eye (3 numbers) and its place in the image (2) are fitted
  in the background (< 1 s), again with 1.6x more frames or after 60 s. Light, trocar and camera stay rigid to each other. Fitting
  them as well fits the image better and the height worse (0.5-0.7 mm instead of 0.11-0.15).
* A fit only counts if the earlier and the later half of its frames agree on the heights (0.25 mm).
* Until then everything is as without the tracker (same weights and rules), but slower: every other frame the second network runs, too.
* The orchestrator hands the result to the stream (`PUT /api/stream-calibration/eye`), so both use the same. It is not saved
  and ends with the tracker, a new calibration or a new eye circle. Eye moved: switch the tracker off and on, or set the circle again.

Whole live code, every 2nd frame, started from November's calibration at three places of each recording, weights that never
saw the recording. Height within 1 mm / wrong by more, false touch = frames shown < 0.5 mm that are 1 mm or higher:

| | today's rules (every frame) | tracker, once the eye is found | found after |
|---|---|---|---|
| r1 | 77.9 / 0.95 %, false touch 34 | 91.0 / 0.03 %, 1 | 40-71 s |
| r2 | 81.0 / 0.96 %, false touch 132 | 90.4 / 0.02 %, 0 | 55-62 s |
| r3 | 80.9 / 0.18 %, false touch 69 | 85.6 / 0.44 %, 0 | 21-125 s |
| real touch (< 0.5 mm) shown, r1 / r2 / r3 | 98.9 / 92.6 / 71.0 % | 100 / 99.3 / 79.7 % | |

(The columns do not cover the same frames: the right one starts when the eye is found, and sees half of the frames.) Median height
error 0.12-0.14 mm; sideways 0.4-0.65 mm as before, because a turn about the centre of a sphere hardly shows. The limits on the turn
were chosen on these recordings, and there is only this one pair of days: **not yet proven on a third day.**
A calibration of the day can still be loaded: `make calibration CAL=config/calibration_2026_12_17.json`.

#### Retina map (`retina.py`), second tracker weights, not the default
A frame divided by a picture of the same retina without shadows leaves only tool and shadows, even very faint ones. The map is made
while running, from earlier frames only: one frame every 2 s for 90 s, laid onto each other by the vessels, bright percentile
per pixel, in the background. Weights with a fourth input get that picture; the code sees it from the weights. They also find
the **sides of the shaft's shadow** and the **front corners of the shaft** on the tool. Both only guide the filter; a height is shown
only if the tips, the jaws or the end of the shaft's shadow support it. `tracker.pt` (t1) works as before.

Try it: `MLSEG_TRACKER_CKPT=services/mlseg/weights/tracker_map.pt make ml-cam TRACKER=1` (file not published yet).

Whole live code, as in the table above (weights that never saw the recording), on the frames where both have found the eye.
Height within 1 mm / wrong by more:

| | t1 | with retina map |
|---|---|---|
| r1 | 90.4 / 0.00 % | 94.4 / 0.11 % |
| r2 | 89.3 / 0.02 % | 94.3 / 0.04 % |
| r3 | 84.5 / 0.48 % | 92.4 / **1.60 %** |
| real touch (< 0.5 mm) shown, r1 / r2 / r3 | 100 / 99.3 / 79.7 % | 100 / 100 / 86.8 % |

* **Why it is not the default:** on r3 (from frame 10709) it shows ~3.5 mm for 4 s while the tool is at 2 mm. The tips' shadow lies right
  beside the tool there, too faint to see, and the visible end of the shaft's shadow, cut off by the tool, is taken for the jaws. t1 shows nothing there.
  No rule was made for this one place: r1-r3 have been used for development too often. Decide on a new recording.
* The map itself makes the difference (offline, same weights family, map withheld: 92.5 / 89.1 / 89.0 % right instead of 94.0 / 91.9 / 94.0).
* Tips and rod are found about as often as with t1. The eye is found later (first fit after 26-139 s instead of 21-125 s).
* No map in the first ~18 s. What lies still from the start (a rod nobody has touched) is part of the map until it is moved.
* Cost: ~20 ms per frame more than t1 on the (busy) Mac, plus the map in a background thread.
* One training run only. Training and evaluation on maps, `runs/sim/code`: `mapgen.py`, `ftm.py`, `packv.py`, `liveauto2.py`, `same.py`.

**Augmentation bug, fixed 2026-12-22:** `PointDataset` seeded its augmentation with `torch.initial_seed()`, which does not
change while the workers persist. Every frame had only as many different augmentations as there were workers (8), however
many epochs. All weights up to r6 were trained that way.

## Train (GPU server)
```bash
python scripts/gen_pseudo.py --ckpt <old.pt> --material material --detector-src ../detector/src --background data/background.png --out data/train6
python scripts/train.py --data data/train6 --out runs/x --pseudo 1 --epochs 60 [--fold 0 | --val-every 0]
python scripts/run_video.py --video v.mp4 --ckpt runs/x/last.pt --out runs/vid/v --detector-src ../detector/src --background data/background.png
```
`gen_pseudo.py` builds the set: hand labels (tips) + junctions from the classical detector where its tips agree within
3 px + confident model predictions on the videos + empty frames as negatives; uncertain keypoints are ignored in the loss.

## Results (41 hand-labelled frames, 1080² px)
| | mean tip error | note |
|---|---|---|
| 4-point model, 5-fold block CV | 1.1–1.5 px | PCK@5 = 100 % |
| 6-point model + pseudo-labels, folds 0 / 3 | 1.3–1.4 px | forceps junction ~1.6 px, shadow junction 2–5 px (vs detector) |

Container video (`forceps_lev1.mp4`, eye-circle normalised): the shadow was missed in 13.4 % of the frames where the
forceps was found; two rounds of hard-positive mining (model unsure, classical detector confirms the spot within 8 px,
`gen_pseudo.py --lo`) bring that to 4.9 % (3.4 % at score 0.3) with 0 false alarms on the 284 empty frames.

Further hard-positive sources (`gen_temporal.py`: confident before/after a gap; `gen_closed.py`: closed jaws, both tips on
the same point) and a plausibility filter on the detector's junction labels (a third were far down the shaft) lift the
shadow rate on `video.mp4` from 37.5 % to 48 % of forceps frames and on the container video to 98 %, 0 false alarms.
A ResNet50 was no better than the ResNet34 (kept: faster).

Shadow tips on the optic disc were the weak spot (the disc is bright yellow, few real examples). `relight.py` cuts the disc's
gain out of the empty background image and multiplies it onto training frames (a shadow darkens multiplicatively), mostly
at the shadow tips (`train.py --relight data/background.png`). Synthetic test (labelled frames, disc relit under the shadow
tips, held-out fold): shadow found 46 % -> 96 %, median error 11 -> 2.6 px; on the real videos, shadow centre < 100 px from
the disc: 92 -> 97 % (container video), 51 -> 71 % (`video.mp4`).

On `video.mp4` the model is correct where it disagrees with the classical detector (red objects, tool partly out of
view). Known gaps: closed jaws (only one tip visible -> no full pair), junction accuracy of the shadow, and
generalisation is only judged qualitatively outside the labelled video – label a few hard `video.mp4` frames to fix that.

## Active-learning loop (getting better with more data)
```bash
python scripts/run_video.py --video new.mp4 --ckpt runs/x/last.pt --out runs/vid/new --step 3 --detector-src ../detector/src --background data/background.png --clip 0
python scripts/select_uncertain.py --video new.mp4 --npz runs/vid/new.npz --out review/ --n 40   # LabelMe files, points pre-filled
# correct the points in labelme (move only what is wrong), copy the .json/.png next to material/frame_*.json, then
python scripts/gen_pseudo.py ... && python scripts/train.py ... --fold N      # compare against the CV numbers above
```
Keep a fixed, hand-labelled test set that is never trained on; only promote a new model if it beats the old one there.

## Shadow recall on `video.mp4` (hand-annotated presence set)
Without labels for `video.mp4` I annotated, by eye on raw frames, whether the forceps / its shadow is visible in every 60th
frame (`ann.py` kept on the server: 62 frames with a visible shadow, 8 tool frames without one, 9 empty). Measured recall of
"at least one shadow tip reported" (accuracy of the reported tips: 1-3 px vs. a few tips read off zoomed grid crops, n=5):

| model | shadow thr 0.3 | thr 0.1 |
|---|---|---|
| 6 pt model + hard positives (p12) | 56 % | 60 % |
| + disc relight + shadow relocation augmentation (p13) | 68 % | 79 % |
| + more verified hard positives, 3 rounds (p17) | 82 % | 90 % |
| + shadows of `video.mp4` itself in the relocation bank, 10 hand-read frames (p18, shipped) | 86 % (both tips 84 %) | 94 % (both tips 90 %) |

False alarms on empty frames stay at 0; on tool frames without a visible shadow 1-2 of 8. Held-out-block CV: ~1 px.
`shadow relocation` (`shadowreloc.py`): the real shadow of a labelled frame is divided out (empty background of that video)
and multiplied back next to the forceps tips, rotated/scaled, labels moved with it - this teaches "shadow tip a few px from the
forceps tip", the configuration of frames ~3000-4300 of `video.mp4`.

The service reports a shadow only when *both* tips pass the threshold (the "both tips" numbers are what it delivers).
Ten shadow tips were read off zoomed grid crops by hand (+-5 px) and added as labelled frames (`frame_m*`); they sit between the
test frames (frame ids = 30 mod 60), so the test set stays disjoint but its neighbours are in training.

Still missing (~6-10 %): very faint, thin shadow tips right next to the forceps tips in `video.mp4` frames ~3400-4300
(listed in `material/review_vid`, exported with `select_uncertain.py`). Self-training cannot reach them (the model gives no
trace there); a few corrected frames can. The classical detector is *not* a useful second opinion there (it confuses forceps
and shadow tips in about half of these frames).

## Known failure mode (open): lower shadow tip on the forceps prong
In some open-jaw frames of `video.mp4` (3150, 3210, 3330) the left (lower) shadow tip is reported ~35 px away: on the forceps'
own prong, or collapsed onto the right tip. The heatmap has the right peak too (p ~0.25) but a stronger wrong one. Hand-read labels
(`train19`, `frame_m*`, 24 frames, weight x20, `--real-weight 20 --repeat 20`) fix the frames the model has seen, but do not
carry to unseen ones (hold-out: 3 of 5 still ~35 px off), and a colour rule to tell prong from shadow does not separate them
(both reddish grey). Only more real labels of this configuration will fix it. `p20` (weight x20) is a candidate on the
server (`~/luis/segml/mlseg/runs/p20_full`): recall 87 % / 95 % (thr 0.3 / 0.1), less flicker, one extra false alarm on
`video.mp4`'s empty frames; its CV could not be compared cleanly (hand-read frames fall into one fold). Shipped before the rod: p18 (now r4, see Rod).

## Rod (red capsule) and its shadow
Rod models (8 channels) add `rod_end` and `rod_shadow_end`: the rod is a symmetric capsule, so both ends share one
heatmap (two peaks, decoded as the two strongest peaks >= 6 heatmap px apart), the same for the two ends of its shadow.
`MLDetector` pairs the shadow ends to the rod ends (both ends of a shadow are shifted by about the same offset; the wrong
pairing differs by ~2x the rod), the live worker pushes `rod_a_px`/`rod_b_px` + `rod_a_shadow_px`/`rod_b_shadow_px`,
and the stream reconstructs each end from its shadow like a forceps tip (`rod_a`/`rod_b`). 6-channel checkpoints still
work (no rod). Labels and checks for `data/video/rod.mp4` (7631 frames, 1080², rod in almost every frame):

* **rod ends** - colour finder (`rodcv.find_rod`: G/R < 0.13, the rod is the only saturated red), ignored when an end
  touches the forceps (it may continue underneath, a third of the frames).
* **rod-shadow ends** - a global search confuses the dark capsule with the forceps shaft/shadow, so: every 79th frame
  read by eye on grid crops (+-15 px), snapped by `rodcv.fit_shadow` (capsule template on a vessel-free darkness map,
  rod/forceps pixels unknown; cap apex = half-contrast point on the axis profile); 65 frames in `labels/rod_shadows.json`
  (shadow hidden or merged -> not labelled). Then self-training (`gen_rod_selftrain.py`): a predicted shadow becomes a
  label only if the independent capsule fit lands within 5 px of both predicted ends (52 -> 799 -> 1074 frames).
* **forceps rows** in rod frames from p18 (confident -> present / clearly nothing -> absent / else ignored); the
  forceps-only sets get the rod rows as absent.

```bash
python scripts/gen_rod.py --video rod.mp4 --ckpt p18.pt --shadows labels/rod_shadows.json [--extra extra.json] \
    --out data/rod --val-out data/rod_val --holdout 2400:3200 6000:6800
python scripts/train.py --data data/train18 --pseudo 1 ... --init p18.pt --rod data/rod --rod-val data/rod_val
python scripts/gen_rod_selftrain.py --ckpt runs/x/last.pt --video rod.mp4 --holdout 2400:3200 6000:6800 --out extra.json
python scripts/eval_rod.py --ckpt runs/x/last.pt --val data/rod_val --video rod.mp4 --holdout 2400:3200 6000:6800
```

Held out (never trained on, not even as pseudo labels): frames 2400-3200 and 6000-6800 of `rod.mp4`.
Rod accuracy vs. the colour finder (67 frames), rod-shadow accuracy vs. the 13 hand-read frames of the held-out blocks;
"rod + shadow" = share of every 5th held-out frame (320) with both found (the shadow is clearly visible in only ~65 % of
them, by eye on 20 annotated frames: otherwise under the rod/forceps or merged with the forceps shadow); "fit agrees" =
found shadows where an independent capsule fit lands within 5 px of both predicted ends (a lower bound, the fit fails
where the shadow runs under the rod/forceps).

| model | rod median / max | rod found (320 frames) | shadow found / median / <=5 px | rod + shadow thr 0.1 / 0.2 | fit agrees |
|---|---|---|---|---|---|
| r1: p18 + 52 hand-read shadows | 1.1 / 6.1 px | 82 % | 77 % / 3.5 px / 80 % | 63 / 46 % | 42 % |
| r2: + 799 self-trained shadows | 1.0 / 6.1 px | 85 % | 85 % / 2.9 px / 91 % | 70 / 57 % | 56 % |
| r3: + 1074 self-trained shadows | 1.2 / 5.3 px | 86 % | 85 % / 2.5 px / 86 % | 72 / 64 % | 63 % |
| r4: + overlap (below), shipped | 1.3 / 5.7 px | 84 % | 100 % / 2.3 px / 85 % | 76 / 69 % | 59 % |

"Rod found" misses are mostly a rod held by the forceps (one end hidden: no full rod is reported).

**Forceps shadow inside the rod shadow.** While the forceps grasps the rod, its shadow tips lie in the rod's shadow;
two shadows of one light merge, so the tips are not visible at all and nobody can label them. r3 lost the forceps
shadow there (and, without a hold, the whole forceps): on held-out rod frames with the forceps found, its shadow was
found in 49 %. Two fixes:
* `MLDetector` keeps the last tip-to-shadow offset for up to `MLSEG_SHADOW_HOLD_S` when only the shadow is missing
  (since 2026-12-22 under [conditions](#holding-a-lost-shadow)).
* r4 learns to infer the hidden tips from the visible shaft shadow: `--overlay 0.6` lays a real rod shadow
  (`rodshadow.py`, cut out of the darkness map, merged as the darker of both, labels stay at the true tips) across the
  forceps shadow tips of forceps-only frames; plus forceps-shadow labels across short gaps (`gen_rod_temporal.py`, 123).

`eval_overlap.py` on the held-out blocks - synthetic: rod shadows of held-out labelled frames laid over frames where
r3 sees the forceps shadow clearly (139, truth = r3 there; same kind of overlay as in training, so optimistic);
real: frames with the forceps tips within 60 px of a found rod shadow:

| model | synthetic found / median / <=5 px | real overlap: shadow found | all forceps frames: shadow found |
|---|---|---|---|
| r3 | 61 % / 22.5 px / 48 % | 46 % (84) | 49 % |
| r4a (`--overlay 0.3`) | 97 % / 1.7 px / 77 % | 69 % (122) | 63 % |
| r4b (`--overlay 0.6`, shipped) | 99 % / 1.6 px / 81 % | 74 % (123) | 64 % |

Forceps on the old footage (same scripts as above), p18 / r3 / r4b: `video.mp4` presence set thr 0.1 both shadow tips
0.90 / 0.87 / 0.92, thr 0.3 0.84 / 0.77 / 0.84, false shadow on empty frames 0.11 / 0.00 / 0.00; `video.mp4` shadow
found (thr 0.1) 0.79 / 0.77 / 0.82 with on/off switches 116 / 94 / 60; container video unchanged (0.996, 0 false
alarms). p18 and r3 stay available as `weights/p18.pt`, `weights/r3.pt`.

**Rod shadow off the light's rays (2026-12-24).** The strongest two peaks of `rod_shadow_end` are sometimes on the forceps' shadow.
Live, both shadow ends must now lie on the rays light -> rod end (`picking.Light`, learned while running, its limit for the forceps
taken over unchanged; no calibration needed), else no rod shadow is reported and the live worker keeps the rod where it was last seen.
Points of the live tracker code on r1 / r2 (frames with rod and shadow found; judged with that day's calibration and the rod's fixed
length): clearly wrong (> 40 px off or length > 40 % off) t1 17.1 -> 4.3 % / 17.4 -> 4.2 %, map net 13.0 -> 5.0 % / 16.0 -> 5.3 %;
of 10 582 right ones none is lost. What remains lies on the ray, at the wrong distance.

**The rod's shadow where the network misses it (`rodpose.py`, 2026-12-26; `make ml-cam TRACKER=1 ROD=1`, off by default).**
Two parts, switched together by `ROD=1` (`last_rod.pt`, `tracker_rod.pt`, `MLSEG_ROD_RULE=1`); without it everything is as before.
* *Weights* fine-tuned on 4 800 frames of the simulator recordings with checked labels of the rod and its shadow; the forceps' heatmaps
  were held to those of the weights before.
* *Rule*, only with the height tracker on. It starts with the first frame: with the stored calibration until today's eye is found, and
  with the length of the simulator's rod (2.88 mm) until it is learnt from about 30 clear views. (Until 27 Dec 2026 it waited for
  both, about a minute, once four.) An image upside down for the calibration, lengths that disagree, or five clear views of quite
  another length: everything as without the rule. A rod end in the image can be at any depth, the other one is
  then at the rod's length from it: about 200 poses, each with a computed shadow. They are weighed by the image (dark all along the
  shadow, bright just past its ends; rod, metal and rim say nothing; where the rod covers its shadow, the 2-6 px strip that shows
  beside it stops where the hidden end is), by the network's peaks, and by how far the rod can have moved
  since the last frame. Reported only while 95 % of the belief lies within 18 px for both ends. Where the network sees both ends, on the
  light's rays, at the right length and within 50 px of the computed place, they are taken as they are.
* *Memory of where it lay* (`_Rest`). A covered rod end is reported where the cover starts, 40 px short, which used to spoil a shadow in
  full sight. Now two of the four ends (rod, shadow) seen where they were, and none clearly elsewhere, mean the rod lies still: covered ends
  stay, the others are averaged (1.3 s; the further off, the faster, so movement is not delayed). Both shadow ends seen clearly go before
  what is remembered. An end that can only be computed glides to a new estimate. While it rests, the remembered place is reported even if
  the computation has no clear answer; it is forgotten after 2 s without a match.
* A rod end covered and the rod not where it was: its pose cannot be computed. If the network sees both shadow ends clearly (>= 0.5),
  they are reported without the rod (r1 96.4 -> 96.7 % right, r2 95.7 -> 96.6 %; wrong pictures 3.3 and 2.4 -> 2.5 %). Taking a sure
  network's answer instead of a computed one was tried too: r1 3.1 -> 5.8 % wrong pictures, dropped.
* Needs `TRACKER=1` and both weights files; make says so. `ROD=0` is the same as leaving it out.

Known limits, seen on drawn pictures: a very faint or missing shadow is often placed under the rod with confidence; after a sudden jump
with one shadow end in sight the other can be on the wrong side (60-130 px); the 30 views the length is learnt from can be 30 frames of one
still picture, so a wrong shadow in that one gives a wrong length until as many good frames have come.

**Development scores, not a test**: the rule was made and tuned looking at both recordings, and part of the labels come from a similar
computation or were moved towards the method's answer after a look at the picture. A new recording with independent labels is the real test.
Every 4th frame, right = within 15 px, wrong picture = with an end > 15 px off, eye found by the tracker itself:

| | live today (t1, no rule) | new weights, no rule | with the rule |
|---|---|---|---|
| r1: shadow ends right | 71.0 % | - | 95.3 % (t1 weights) |
| r1: wrong pictures (of 1137) | 6.2 % | - | 3.1 % |
| r2: shadow ends right | 74.0 % | 75.9 % | 94.6 % (new weights) |
| r2: wrong pictures (of 1024) | 2.6 % | 1.5 % | 2.6 % |
| r1, user's labels only: ends right / wrong pictures (of 433) | 38.2 / 3.5 % | - | 96.1 / 0.2 % |
| r2, user's labels only: ends right / wrong pictures (of 140) | 21.7 / 5.7 % (8) | 22.4 / 2.1 % (3) | 78.9 / 3.6 % (5) |

Since it starts at once (27 Dec 2026, same recordings; five wrong labels of r2 left out): r1 95.3 / 3.1 -> 96.4 / 3.3 %, r2 94.8 / 2.4 ->
95.7 / 2.4 %; in the first minute r1 86.2 / 1.1 -> 97.7 / 3.4 %, r2 70.6 / 5.7 -> 89.4 / 5.7 %. A calibration 1.5 mm off gave the same.
Judged with the tracker's network from the first frame; live, `last_rod.pt` runs until the eye is found.

So in r2 the rule finds many more ends, but wrong ends did not get fewer: 2.6 % live, 1.5 % with the new weights alone, 2.6 % with the
rule. The user's labels are few and hard cases, and most are copies of a checked picture to its neighbours (r2: about 30 checked or set
directly), so a few pictures decide those percentages. The new tracker weights never saw r2 (r1 they did, hence t1 there);
`last_rod.pt` was trained on all three recordings. `make weights ROD=1` fetches both (`rod1`, `tr1`; the defaults stay as they are).

A shadow end under the rod (r1, 127-219 s): median 6 px
from where it was marked by eye, without the strip 33 px (the wrong one of the two tilts). About 14 ms per frame. While
the rod lies still the shadow moves 0.15 px (r1) and 0.17 px (r2) per judged picture (median; without the memory 0.5 and 2.3). Weak spots: the end under
the rod wanders by 20 px when the forceps' shadow crosses it (r1, 125 s); forceps moving the rod (r2, 430-445 s: found in 2 of 3 frames). A first version without the image (length and
one end only) placed ends on bright retina for a minute (r1, 127-219 s).

**3D check against the video and calibration** (`scripts/fit_calibration.py` -> `config/rod_calibration.json`).
*Superseded scale and camera, see "Scale and camera" below: the free fit shrinks the scene ~3x.*
With `config/default_calibration.json` (made for the forceps footage) the 3D scene of `rod.mp4` is wrong: only 3 % of the
rod ends inside the eye, the rigid rod's length varies 10-20 mm, and while the forceps visibly carries the rod (rod and
tips move together, frames 3040-3062 and 3968-4034) tips and rod are 1.8 mm apart. The script tracks the video with the
live detector, fits the light tip and the eye radius in px (constant rod length, everything inside the eye, contact
while carried) and the forceps trocar (the point all shaft axes pass through). Result: rod length +-5 %, all points inside
the eye, tip-to-rod 0.10 / 0.25 mm in the two carried stretches (calibration units, eye 24 mm); fitted on the first
half of the video only, the carried stretch of the second half still comes out at 0.25 mm. In the viz (eye 12 mm) the
tips are 0.05-0.09 mm from the rod axis there, i.e. touching it; far apart in the image -> ~9 mm apart in 3D.
Limits: the light pipe is hand-held and moves (its image position, from object->shadow lines, wanders by up to ~400 px
between 10 s windows), so one calibration is a compromise; the light's depth is only weakly determined (two fits differ,
contact barely changes); the stream's camera is orthographic, the simulator's wide-field optics is not - the fit absorbs
that in a large eye radius (1875 px for the 1080 px circle), so absolute sizes are smaller than the real instruments.

**Scale and camera.** Left free, the eye radius absorbs the wide-field optics (1875 px) and the reconstructed scene is
~3x too small next to the real-size instruments of the viz (rod 1.1 x 0.15 mm beside a 0.64 mm shaft). The optic disc
gives the image scale: ~85 px for ~1.8 mm -> 0.021 mm/px -> the 12 mm eye is ~600 px (`--eye-radius-px 600`). The
stream's orthographic camera does not fit a wide-angle fundus view: the rod's reconstructed length spreads +-8 % and the
forceps shaft axes meet outside the eye. A pinhole camera c eye radii from the eye centre (`camera_distance`, optional
in the stream and the orchestrator, 0 = orthographic as before) fits much better; scanning c on rod.mp4 (light at its
trocar, refitted for each c):

| c | rod length IQR | rod within +-30 % | light trocar | forceps trocar (shaft axes) |
|---|---|---|---|---|
| orthographic | +-8 % | 91 % | 57 deg | outside the eye |
| 2.0 | +-5 % | 94 % | 45 deg | 41 deg |
| **2.2** | **+-4 %** | **93 %** | **33 deg** | **52 deg** |
| 2.6 | +-3 % | 94 % | 39 deg | misses the eye |

(sampled frames; angles from the straight-down axis, pars plana ~45-50 deg). `config/rod_calibration.json` uses c = 2.2
(`--camera-distance 2.2 --light-at-trocar 0.3 1.5 --contact-weight 0`): both trocars come out at plausible places
without clamping, and over all 1783 tracked frames the rod is within +-30 % of its median length in 91 % (orthographic:
88 %), 0.3 % of its ends below the retina. The reconstructed rod is 2.9 mm long (`ROD_LENGTH_MM` in the viz): it floats
well above the retina, so the image (optic-disc scale, ~3.9 mm) shows it enlarged.

**Contact decided in the image** (`detector/contact.py`, independent of the calibration). The live worker flags
`rod_contact` when the forceps tips lie on the rod and either the forceps shadow meets the rod's shadow at the same place
along the rod (same image point + same shadow -> same 3D point; within 1.3 rod widths) or the rod moves along with the
tips (it floats still unless pushed). Two frames in a row start it; it is kept while the shadow is merged into the rod's
shadow (grasping) and ends when the tips leave the rod or the shadows separate (2.5 widths). On contact the stream moves
the rod (as a whole) so its axis passes through the tips' midpoint, and the viz makes the rod glow ("Forceps touches
rod" in the distance panel) - a hit in the video is a hit in the viz with any calibration. On `rod.mp4` it flags 32
stretches: every stretch in which the forceps pushes, turns or carries the rod (checked frame by frame), no isolated
frames; a tip that lies on the rod in the image but hovers above it (its shadow elsewhere) is not flagged.

## Orientation of the source (capture cards)
The 3D stage (`services/stream`) is calibrated for the simulator's own orientation (trocars measured from its trajectory log,
see the top-level README): Haag-Streit logo upright bottom left, instruments from the upper left, shadow down/left, optic disc
right of the centre. The capture card delivers exactly that, so run it with `ROT=0`. The model needs no rotation either: on
`mapskap1_…11-00-43` (native orientation) it finds the forceps tips in 99 % and the shadow in 86 % of the frames with the tip in
view (`make sim-eval`). Footage turned by 180° against that (logo upside down, instruments from the lower right, like the old
sample `forceps_lev1.mp4`) gives a tip *behind* the retina ("0.00 mm critical proximity") although the 2D points are right:
`make ml-cam ROT=180` (`ROTATE=180` for the detector/segmenter, applied before the eye circle, preview and autocircle), then
`make circle`. The orchestrator notices this from the shadows and stops the 3D, see [docs/3d.md](../../docs/3d.md#image-upside-down).
