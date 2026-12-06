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
`MLSEG_ROD_MIN_SCORE` (0.3) / `MLSEG_ROD_SHADOW_MIN_SCORE` (0.2) for the rod, `MLSEG_SHADOW_HOLD_S` (1.0: forceps tips seen but
not their shadow -> keep the last tip-to-shadow offset this long, reported as shadow reason `held`, thin rings in the live
view), `MLSEG_PICK` (1; 0 = each channel's strongest peak as before, see below), `MLSEG_LIGHT` (1; 0 = picking without the
light's rays, see below). Speed: ~10 ms/frame on GPU,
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
* `MLDetector` keeps the last tip-to-shadow offset for `MLSEG_SHADOW_HOLD_S` (1 s) when only the shadow is missing.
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
`make circle`.
