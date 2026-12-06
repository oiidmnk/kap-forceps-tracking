"""Export unaltered video frames and empty LabelMe templates for manual review."""
import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--trim-start", type=float, default=38)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    singles = [38, 44, 55, 66, 77, 88, 99, 110, 121, 133, 144, 155]
    samples = {round(t * fps): "overview" for t in singles}
    for center in (66, 121):
        for offset in (-.2, -.1, 0, .1, .2):
            samples[round((center + offset) * fps)] = f"sequence_{center}s"
    manifest, thumbs = [], []
    for index, group in sorted(samples.items()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise SystemExit(f"Cannot decode frame {index}")
        name = f"frame_{index:06d}.png"
        cv2.imwrite(str(output / name), image)
        template = {
            "version": "5.0.0", "flags": {"reviewed": False, "forceps_closed": False,
                                             "shadow_uncertain": False},
            "shapes": [], "imagePath": name, "imageData": None,
            "imageHeight": image.shape[0], "imageWidth": image.shape[1],
        }
        (output / Path(name).with_suffix(".json")).write_text(json.dumps(template, indent=2))
        manifest.append({"image": name, "group": group, "original_frame": index,
                         "original_seconds": index / fps,
                         "trimmed_seconds": index / fps - args.trim_start})
        if index in {round(t * fps) for t in singles}:
            thumb = cv2.resize(image, (300, 300))
            cv2.putText(thumb, f"{index / fps:g}s / {index:06d}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            thumbs.append(thumb)
    cap.release()
    cv2.imwrite(str(output / "overview.jpg"), np.vstack([
        np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]))
    (output / "manifest.json").write_text(json.dumps({"source": Path(args.video).name,
        "fps": fps, "trim_start_seconds": args.trim_start, "frames": manifest}, indent=2))
    (output / "instructions.txt").write_text(
        "Label the original-size PNGs, not overview.jpg. Keep filenames and image size unchanged.\n"
        "Use point annotations: left_tip, right_tip, left_shadow, right_shadow.\n"
        "Tips are the distal ends of the two physical jaws, not the shaft or jaw junction.\n"
        "Look from shaft toward tips: left_tip is the jaw on your left (when pointing screen-left,\n"
        "this is the lower jaw). Match left_shadow to that SAME jaw, regardless of screen position.\n"
        "Do not guess invisible/merged/uncertain points: omit their shapes. Set forceps_closed\n"
        "or shadow_uncertain as appropriate, and reviewed=true when finished.\n"
        "Optional: forceps_junction and shadow_junction points where the jaws join the shaft.\n"
        "The JSON files are empty LabelMe templates; add point shapes with shape_type=point,\n"
        "label=the name above, points=[[x,y]], group_id=null, flags={}. Coordinates are pixels\n"
        "from the top-left of the unscaled image. Other annotation formats are welcome too.\n"
        "First label the 12 overview frames. Then the two five-frame sequences, preserving jaw\n"
        "identity across frames. manifest.json maps frames to original and trimmed timestamps.\n"
        "Return the labeled PNG/JSON pairs together. Empty templates are NOT ground truth.\n")
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            z.write(path, path.name)
    print(f"Exported {len(manifest)} frames to {archive}")


if __name__ == "__main__":
    main()
