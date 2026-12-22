import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from detector.background import Background
from detector.config import Settings
from detector.geometry import analyze
from detector.pipeline import Detector
from detector.service import create_app

ROOT = Path(__file__).resolve().parents[3]
FRAME = ROOT / "data/annotated/frame_000042.png"
BG = ROOT / "data/background.png"
needs_data = pytest.mark.skipif(not (FRAME.exists() and BG.exists()), reason="sample data missing")


def synthetic_fork():
    """A tool entering from the right with two jaws opening to the left (tip at ~ (300, 300))."""
    m = np.zeros((1080, 1080), np.uint8)
    cv2.fillConvexPoly(m, np.array([[420, 296], [420, 312], [900, 340], [900, 280]], np.int32), 1)   # shaft
    cv2.fillConvexPoly(m, np.array([[300, 280], [420, 296], [420, 300]], np.int32), 1)             # upper jaw
    cv2.fillConvexPoly(m, np.array([[300, 330], [420, 308], [420, 312]], np.int32), 1)             # lower jaw
    return m


def test_geometry_synthetic_fork():
    j = analyze(synthetic_fork())
    assert j.ok, j.reason
    assert abs(j.junction[0] - 420) < 6
    # image-y larger = the tool's "left" when heading towards -x
    assert j.left_tip[1] > j.right_tip[1]
    assert abs(j.left_tip[0] - 300) < 8 and abs(j.right_tip[0] - 300) < 8


def test_geometry_empty_mask():
    assert not analyze(np.zeros((1080, 1080), np.uint8)).ok


def test_geometry_keeps_distal_end_when_tool_crosses_retina():
    mask = cv2.warpAffine(synthetic_fork(), np.float32([[1, 0, -250], [0, 1, 300]]), (1080, 1080))
    jaws = analyze(mask)
    assert jaws.ok, jaws.reason
    assert abs(jaws.left_tip[0] - 50) < 8
    assert abs(jaws.right_tip[0] - 50) < 8
    assert abs(jaws.junction[0] - 170) < 8


def test_geometry_ignores_long_shaft_groove():
    mask = synthetic_fork()
    cv2.line(mask, (480, 300), (800, 300), 0, 4)
    jaws = analyze(mask)
    assert jaws.ok, jaws.reason
    assert abs(jaws.junction[0] - 420) < 8


def closed_tool(length=500, blunt=False):
    """A tool entering from the right that tapers to one point at (300, 300) - or is cut off bluntly there."""
    m = np.zeros((1080, 1080), np.uint8)
    cv2.fillConvexPoly(m, np.array([[300, 300], [420, 288], [300 + length, 280], [300 + length, 320], [420, 312]],
                                   np.int32), 1)
    if blunt:
        m[:, :420] = 0
    return m


def test_geometry_closed_jaws_give_one_tip_for_both():
    j = analyze(closed_tool())
    assert j.ok and j.reason == "jaws closed" and j.junction is None
    assert j.left_tip == j.right_tip
    assert abs(j.left_tip[0] - 300) < 4 and abs(j.left_tip[1] - 300) < 4


def test_geometry_blunt_end_or_lone_jaw_is_not_a_closed_tip():
    assert not analyze(closed_tool(blunt=True)).ok
    lone = np.zeros((1080, 1080), np.uint8)                 # one thin jaw running off to the side of a shaft
    cv2.fillConvexPoly(lone, np.array([[420, 296], [420, 312], [900, 340], [900, 280]], np.int32), 1)
    cv2.line(lone, (300, 250), (420, 300), 1, 5)
    assert not analyze(lone).ok


def retina_view(size=400, shift=(0, 0), angle=0.0, seed=7):
    """A textured 'retina' seen through a fixed round view with a dark rim, black outside and a logo in a corner.
    `shift`/`angle` move the retina only."""
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.integers(0, 255, (size * 2, size * 2), dtype=np.uint8), (0, 0), 3)
    big = cv2.normalize(big, None, 0, 60, cv2.NORM_MINMAX)
    for _ in range(60):                                         # "vessels"
        p, q = rng.integers(0, size * 2, 2), rng.integers(0, size * 2, 2)
        cv2.line(big, tuple(map(int, p)), tuple(map(int, q)), 0, 2)
    m = cv2.getRotationMatrix2D((size, size), angle, 1)
    m[:, 2] += (shift[0] - size / 2, shift[1] - size / 2)
    texture = cv2.warpAffine(big, m, (size, size)).astype(np.int32)
    image = np.clip(np.stack((texture // 2 + 20, texture + 40, texture + 150), axis=2), 0, 255).astype(np.float32)
    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(xx - size / 2, yy - size / 2)
    image *= np.clip((size * 0.47 - radius) / 25, 0, 1)[..., None]      # the rim of the view: fixed
    image = image.astype(np.uint8)
    cv2.putText(image, "HS", (4, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return image


def test_aligned_background_follows_the_retina_but_not_the_view():
    still, moved = retina_view(), retina_view(shift=(9, -6), angle=1.5)
    v = lambda img: cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32), (0, 0), 1.5)
    core = (slice(90, 310), slice(90, 310))
    plain = Background(None, 400)
    plain.set_image(still)
    bg = Background(None, 400, align=True)
    bg.set_image(still)
    ref, modeled = bg.reference(moved)
    assert modeled and bg.alignment == "aligned"
    assert np.hypot(*(bg._warp @ [200, 200, 1] - [200 + 9, 200 - 6])) < 1.0
    assert bg.offset_px == pytest.approx(np.hypot(9, 6), abs=1.0)
    # The reference lies on the moved retina (a fixed one does not) ...
    assert np.mean(np.abs(ref[core] - v(moved)[core])) < 0.4 * np.mean(np.abs(plain.reference(moved)[0][core] - v(moved)[core]))
    # ... while the view's rim, the black outside and the logo stay where they are.
    assert bg.disc == plain.disc
    outside = np.hypot(*(np.mgrid[:400, :400] - 200)) > 400 * 0.47 - 15
    assert np.allclose(ref[outside], plain.v[outside], atol=1.0)


def test_aligned_background_extends_into_retina_that_comes_into_view():
    bg = Background(None, 400, align=True)
    bg.set_image(retina_view())
    seen = int(bg._seen.sum())
    moved = retina_view(shift=(30, 0))
    for _ in range(12):
        bg.reference(moved)
        bg.adapt(moved, np.zeros((400, 400), np.uint8))
    p = bg._pad
    assert int(bg._seen.sum()) > seen + 2000
    assert not bg._seen[p + 370:p + 400, p:p + 60].any()        # the logo is never taken for retina


def test_aligned_background_falls_back_to_the_fixed_reference_when_the_retina_is_lost():
    bg = Background(None, 400, align=True)
    bg.set_image(retina_view())
    other = retina_view(seed=99)
    for _ in range(Background.MAX_MISSES + 2):
        ref, modeled = bg.reference(other)
    assert modeled and bg.alignment == "lost" and ref is bg.v


def test_background_learned_while_the_retina_moves_keeps_its_vessels():
    samples = [retina_view(shift=(i - 15, (i - 15) // 2)) for i in range(30)]
    sharp = lambda bg: float(cv2.Laplacian(bg.v[100:300, 100:300], cv2.CV_32F).var())
    learned = {}
    for align in (False, True):
        bg = Background(None, 400, align=align)
        for sample in samples:
            bg.add_sample(sample)
        assert bg.state == "static"
        learned[align] = sharp(bg)
    assert learned[True] > 2 * learned[False]


@pytest.mark.parametrize("align", [False, True])
def test_what_is_taken_for_a_shadow_fades_unless_it_is_the_tool(align):
    still = retina_view()
    learned = still.copy()
    cv2.circle(learned, (150, 150), 18, (60, 80, 250), -1)       # an object in view while the reference was learned
    bg = Background(None, 400, align=align)
    bg.set_image(learned)
    ghost = np.zeros((400, 400), np.uint8)
    cv2.circle(ghost, (150, 150), 26, 1, -1)                     # where it was, the retina now looks like a shadow
    tool = np.zeros((400, 400), np.uint8)
    cv2.rectangle(tool, (230, 230), (290, 250), 1, -1)           # the real shadow, found as the tool
    shadowed = still.copy()
    shadowed[230:250, 230:290] = shadowed[230:250, 230:290] * 0.6
    v = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    off = lambda: float(np.mean(np.abs(bg.reference(shadowed)[0] - v(still))[140:160, 140:160]))
    before = off()
    for _ in range(240):
        bg.reference(shadowed)
        bg.adapt(shadowed, ghost | tool, tool)
    assert off() < 0.35 * before                                 # the ghost is gone
    ratio = v(shadowed)[235:245, 240:280] / bg.reference(shadowed)[0][235:245, 240:280]
    assert np.median(ratio) < 0.7                                # the tool's shadow is still one


def test_exposure_change_is_not_a_shadow():
    still = retina_view()
    bg = Background(None, 400, exposure=True)
    bg.set_image(still)
    darker = (still * 0.8).astype(np.uint8)
    ref, _ = bg.reference(darker)
    assert bg.gain == pytest.approx(0.8, abs=0.03)
    ratio = cv2.cvtColor(darker, cv2.COLOR_BGR2HSV)[100:300, 100:300, 2] / ref[100:300, 100:300]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.03)


def test_motion_prior_follows_translation_and_clears_missing_tools():
    from detector.tracking import MotionTracker
    from detector.pipeline import Detection, ToolPose
    rng = np.random.default_rng(4)
    image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    detected = Detection(ToolPose(True, left_tip=(70, 90), right_tip=(95, 90)), ToolPose(False))
    tracker = MotionTracker()
    tracker.update(image, detected)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 8], [0, 1, 4]]), (200, 200))
    prediction = tracker.predict(moved)
    assert np.allclose(prediction["forceps"], [[78, 94], [103, 94]], atol=1)
    tracker.update(moved, Detection(ToolPose(False), ToolPose(False)))
    assert tracker.predict(moved) == {}


@needs_data
def test_detects_annotated_frame():
    gt = {s["label"]: np.array(s["points"][0]) for s in json.loads(FRAME.with_suffix(".json").read_text())["shapes"]}
    d = Detector(Settings(background_path=str(BG)))
    det = d.detect(cv2.imread(str(FRAME)))
    assert det.forceps.ok and det.shadow.ok
    for got, lab in [(det.forceps.left_tip, "left_tip"), (det.forceps.right_tip, "right_tip"),
                     (det.shadow.left_tip, "left_shadow"), (det.shadow.right_tip, "right_shadow")]:
        assert np.linalg.norm(np.array(got) - gt[lab]) < 15
    assert set(det.orchestrator_points()) == {"left_tip_px", "right_tip_px", "left_shadow_px", "right_shadow_px"}


@needs_data
def test_non_square_frame_maps_back_to_original_pixels():
    img = cv2.imread(str(FRAME))
    wide = cv2.copyMakeBorder(img, 0, 0, 200, 200, cv2.BORDER_CONSTANT)      # 1480 x 1080
    d = Detector(Settings(background_path=str(BG)))
    a, b = d.detect(img), d.detect(wide)
    assert np.allclose(np.array(a.forceps.left_tip) + [200, 0], b.forceps.left_tip, atol=3)


@needs_data
def test_segment_endpoint_matches_orchestrator_contract():
    client = TestClient(create_app(Settings(background_path=str(BG), source="", state_path="")))
    r = client.post("/segment", files={"image": ("f.png", FRAME.read_bytes(), "image/png")})
    assert r.status_code == 200
    names = {i["class_name"] for i in r.json()["instances"]}
    assert names == {"tip_left", "tip_right", "shadow_left", "shadow_right"}
    assert client.get("/health").json()["weights_available"] is True


def test_uploaded_mp4_becomes_persisted_live_source(tmp_path, monkeypatch):
    video_dir = tmp_path / "video"
    monkeypatch.setenv("VIDEO_DIR", str(video_dir))
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    writer.write(np.full((64, 64, 3), 100, np.uint8))
    writer.release()
    state_path = tmp_path / "state" / "config.json"
    app = create_app(Settings(background_path="", source="previous.mp4", state_path=str(state_path)))
    app.state.runtime.update(circle={"cx": 32, "cy": 32, "r": 25})
    client = TestClient(app)
    response = client.post("/source/upload", files={"file": ("../../clip.MP4", video.read_bytes(), "video/mp4")})
    assert response.status_code == 200
    config = response.json()
    stored = Path(config["source"])
    assert stored == video_dir / "clip.MP4"
    assert stored.read_bytes() == video.read_bytes()
    assert config["circle"] is None and app.state.detector.roi is None
    assert app.state.runtime.reset_count == 1
    assert stored.as_posix() in client.get("/sources").json()["files"]
    restored = create_app(Settings(background_path="", state_path=str(state_path)))
    assert restored.state.runtime.source == str(stored)
    duplicate = client.post("/source/upload", files={"file": ("clip.MP4", video.read_bytes(), "video/mp4")})
    assert duplicate.status_code == 200
    assert duplicate.json()["source"] == str(video_dir / "clip (2).MP4")
    assert stored.read_bytes() == video.read_bytes()
    assert sorted(Path(source).name for source in client.get("/sources").json()["files"]) == ["clip (2).MP4", "clip.MP4"]
    response = client.post("/config", json={"source": str(stored)})
    assert response.status_code == 200 and response.json()["source"] == str(stored)


def test_invalid_video_upload_preserves_source_and_removes_partial_file(tmp_path, monkeypatch):
    video_dir = tmp_path / "video"
    monkeypatch.setenv("VIDEO_DIR", str(video_dir))
    state_path = tmp_path / "state" / "config.json"
    app = create_app(Settings(background_path="", source="previous.mp4", state_path=str(state_path)))
    client = TestClient(app)
    for filename, content in [("image.png", b"image"), ("empty.mp4", b""), ("broken.mp4", b"not a video")]:
        response = client.post("/source/upload", files={"file": (filename, content)})
        assert response.status_code == 400
        assert app.state.runtime.source == "previous.mp4"
        assert app.state.runtime.reset_count == 0
    assert list(video_dir.glob("*")) == []


def test_video_library_excludes_staged_uploads_and_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_DIR", str(tmp_path))
    (tmp_path / "saved.mp4").write_bytes(b"existing video")
    (tmp_path / ".upload.mp4").write_bytes(b"partial video")
    (tmp_path / "directory.mp4").mkdir()
    app = create_app(Settings(background_path="", state_path=""))
    files = TestClient(app).get("/sources").json()["files"]
    assert files == [str(tmp_path / "saved.mp4")]


def test_missing_source_retries_can_be_cancelled_for_upload(monkeypatch):
    from detector import sources

    cancelled = False
    released = []

    class MissingCapture:
        def isOpened(self):
            return False

        def release(self):
            released.append(True)

    def cancel_after_retry(delay):
        nonlocal cancelled
        cancelled = True

    monkeypatch.setattr(sources, "open_capture", lambda source: MissingCapture())
    monkeypatch.setattr(sources.time, "sleep", cancel_after_retry)
    assert list(sources.frames("missing.mp4", should_stop=lambda: cancelled)) == []
    assert released == [True]


def test_background_learning_from_samples():
    bg = Background(None, 64)
    frame = np.full((64, 64, 3), (40, 60, 140), np.uint8)
    for i in range(29):
        assert not bg.add_sample(frame)
    assert bg.add_sample(frame) and bg.state == "static"


def test_detect_without_background_does_not_crash():
    d = Detector(Settings(background_path=""))
    out = d.detect(np.zeros((1080, 1920, 3), np.uint8))
    assert not out.forceps.ok and not out.shadow.ok


def test_eye_disc_found_in_small_retina_circle():
    from detector.background import find_eye_disc
    img = np.zeros((1080, 1080, 3), np.uint8)
    cv2.circle(img, (600, 500), 300, (40, 70, 180), -1)
    cx, cy, r = find_eye_disc(img)
    assert abs(cx - 600) < 12 and abs(cy - 500) < 12 and abs(r - 300) < 12


def _frame_with_retina(w=1920, h=1080, cx=975, cy=555, r=340):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (cx, cy), r, (40, 70, 180), -1)
    cv2.circle(img, (cx - r - 40, cy), 60, (200, 200, 200), -1)        # something outside the circle
    return img


def test_normalize_is_square_black_outside_circle():
    d = Detector(Settings(background_path=""))
    d.roi = (975.0, 555.0, 340.0)
    out = d.normalize(_frame_with_retina())
    assert out.shape == (1080, 1080, 3)
    assert out[540, 540].tolist() != [0, 0, 0]                 # circle content kept
    assert out[5, 5].tolist() == [0, 0, 0] and out[1075, 1075].tolist() == [0, 0, 0]   # corners black
    assert out.max(axis=2)[540, :40].max() > 0                 # circle touches the left edge, content there


def test_normalize_handles_circle_partly_outside_frame():
    d = Detector(Settings(background_path=""))
    d.roi = (100.0, 100.0, 300.0)
    assert d.normalize(_frame_with_retina()).shape == (1080, 1080, 3)


def test_runtime_config_roundtrip(tmp_path):
    from detector.runtime import RuntimeConfig
    p = tmp_path / "c.json"
    rt = RuntimeConfig("a.mp4", str(p))
    rt.update(source="0", circle={"cx": 10, "cy": 20, "r": 50})
    again = RuntimeConfig("zzz", str(p))
    assert again.source == "0" and again.circle == (10.0, 20.0, 50.0)
    with pytest.raises(ValueError):
        rt.update(circle={"cx": 1, "cy": 1, "r": 5})


def test_config_endpoints(tmp_path):
    client = TestClient(create_app(Settings(background_path="", source="", state_path=str(tmp_path / "c.json"))))
    with client:
        assert client.get("/config").json()["circle"] is None
        r = client.post("/config", json={"circle": {"cx": 500, "cy": 400, "r": 300}, "source": "0"})
        assert r.status_code == 200 and r.json()["circle"]["r"] == 300 and r.json()["normalized_size"] == 1080
        assert client.post("/config", json={"circle": {"cx": 1, "cy": 1, "r": 2}}).status_code == 400
        assert client.post("/config", json={"clear_circle": True}).json()["circle"] is None
        assert "files" in client.get("/sources").json()


def test_reset_endpoint_bumps_reset_counter(tmp_path):
    app = create_app(Settings(background_path="", source="", state_path=str(tmp_path / "c.json")))
    with TestClient(app) as client:
        before = app.state.runtime.reset_count
        assert client.post("/reset").status_code == 200
        assert app.state.runtime.reset_count == before + 1


def test_hard_reset_discards_background(tmp_path):
    from detector.live import LiveWorker
    from detector.runtime import RuntimeConfig
    cfg = Settings(background_path=str(BG) if BG.exists() else "", source="x", state_path="")
    det = Detector(cfg)
    rt = RuntimeConfig("x", None)
    w = LiveWorker(det, cfg, rt)
    w._apply(*rt.snapshot())                       # first apply keeps the loaded background
    if BG.exists():
        assert det.bg.state == "static"
    rt.restart()
    w._apply(*rt.snapshot())
    assert det.bg.state == "none" and det.bg.v is None


def test_saved_different_source_does_not_reuse_shipped_background():
    from detector.live import LiveWorker
    from detector.runtime import RuntimeConfig
    cfg = Settings(background_path=str(BG), source="old.mp4", state_path="")
    detector = Detector(cfg)
    runtime = RuntimeConfig("new.mp4", None)
    worker = LiveWorker(detector, cfg, runtime)
    worker._apply(*runtime.snapshot())
    assert detector.bg.v is None


def test_frames_gives_up_on_unopenable_source_when_asked_to_stop():
    import time
    from detector.sources import frames
    errors, t0 = [], time.monotonic()
    stop_at = t0 + 0.5
    out = list(frames("/definitely/not/here.mp4", should_stop=lambda: time.monotonic() > stop_at, on_error=errors.append))
    assert out == [] and errors and "file not found" in errors[0]
    assert time.monotonic() - t0 < 3


def test_config_rejects_missing_file(tmp_path):
    client = TestClient(create_app(Settings(background_path="", source="", state_path=str(tmp_path / "c.json"))))
    with client:
        r = client.post("/config", json={"source": "/Users/someone/Desktop/video.mp4"})
        assert r.status_code == 400 and "copy the video to data/video" in r.json()["detail"]
        assert client.post("/config", json={"source": "rtsp://cam/stream"}).status_code == 200
        assert client.post("/config", json={"source": "0"}).status_code == 200


FORCEPS_POINTS = {"left_tip_px": [100.0, 100.0], "right_tip_px": [130.0, 100.0],
                  "left_shadow_px": [200.0, 300.0], "right_shadow_px": [240.0, 300.0]}


def test_shadow_pairing_follows_the_last_push_until_the_detector_insists():
    from detector.live import ShadowPairing, Smoother
    smooth, pairing = Smoother(1.0), ShadowPairing(patience=3)
    flipped = {**FORCEPS_POINTS, "left_shadow_px": FORCEPS_POINTS["right_shadow_px"],
               "right_shadow_px": FORCEPS_POINTS["left_shadow_px"]}
    assert smooth(pairing(FORCEPS_POINTS, smooth)) == FORCEPS_POINTS
    assert smooth(pairing(flipped, smooth)) == FORCEPS_POINTS          # a flip of the labels is undone
    closed = {**FORCEPS_POINTS, "right_shadow_px": [201.0, 300.0]}
    assert pairing(closed, Smoother(1.0)) == closed                    # nothing to compare with: as detected
    for _ in range(3):
        assert smooth(pairing(flipped, smooth)) == FORCEPS_POINTS
    assert smooth(pairing(flipped, smooth)) == flipped                 # the detector keeps saying so: give way


def test_push_offers_both_pairings_only_when_asked_and_follows_the_choice():
    from detector.live import LiveWorker
    from detector.runtime import RuntimeConfig
    import dataclasses

    class Client:
        def __init__(self, selected):
            self.sent, self.selected = [], selected

        def post(self, url, json):
            self.sent.append(json)
            reply = {"selected": self.selected, "stream_result": {"error": None, "fit": {"residual_px": 4.0,
                                                                                         "implausible": None}}}
            return type("Reply", (), {"status_code": 200, "raise_for_status": lambda self: None, "json": lambda self: reply})()

    base = Settings(background_path="", state_path="", orchestrator_url="http://orchestrator.test")
    worker = LiveWorker(Detector(base), base, RuntimeConfig("", None))
    client = Client(0)
    worker._push(client, dict(FORCEPS_POINTS))
    assert client.sent == [FORCEPS_POINTS] and worker.stats["fit"]["residual_px"] == 4.0

    cfg = dataclasses.replace(base, pairing=True, smoothing=1.0)
    worker = LiveWorker(Detector(cfg), cfg, RuntimeConfig("", None))
    client = Client(1)
    worker._push(client, dict(FORCEPS_POINTS))
    first, second = client.sent[0]["candidates"]
    assert first == FORCEPS_POINTS and second["left_shadow_px"] == FORCEPS_POINTS["right_shadow_px"]
    assert worker._smooth.last["left_shadow_px"] == FORCEPS_POINTS["right_shadow_px"]   # continues from the choice
    worker._push(client, {"rod_a_px": [1.0, 1.0], "rod_b_px": [2.0, 2.0], "rod_a_shadow_px": [3.0, 3.0],
                          "rod_b_shadow_px": [4.0, 4.0], "rod_contact": False})
    assert "candidates" not in client.sent[-1]                          # rod only: nothing to pair


def test_push_passes_on_why_the_orchestrator_refuses_the_3d():
    from detector.live import LiveWorker
    from detector.runtime import RuntimeConfig

    class Client:
        def post(self, url, json):
            return type("Reply", (), {"status_code": 409, "json": lambda self: {"detail": "image upside down"}})()

    cfg = Settings(background_path="", state_path="", orchestrator_url="http://orchestrator.test")
    worker = LiveWorker(Detector(cfg), cfg, RuntimeConfig("", None))
    with pytest.raises(RuntimeError, match="image upside down"):         # run() shows it as push_error
        worker._push(Client(), dict(FORCEPS_POINTS))


def test_height_tracker_switch(tmp_path):
    """Only offered by a backend that has one; switching it neither restarts the source nor is forgotten."""
    state = str(tmp_path / "c.json")
    cfg = Settings(background_path="", source="", state_path=state)
    with TestClient(create_app(cfg)) as client:
        assert client.get("/config").json()["tracker"]["available"] is False
        assert client.post("/config", json={"tracker": True}).status_code == 400
        assert client.post("/config", json={"tracker": False}).status_code == 200

    class Tracking(Detector):
        tracker_available, on = True, False

        def set_tracker(self, on):
            self.on = on

        def tracker_status(self):
            return {"available": True, "enabled": self.on, "state": "off"}

    app = create_app(cfg, Tracking(cfg))
    with TestClient(app) as client:
        assert client.get("/config").json()["tracker"]["enabled"] is False
        version = app.state.runtime.version
        assert client.post("/config", json={"tracker": True}).json()["tracker"]["enabled"] is True
        assert app.state.runtime.version == version
    again = Tracking(cfg)
    create_app(cfg, again)
    assert again.on is True


def test_held_computed_shadows_stay_on_the_retina():
    from detector.live import Smoother
    s = Smoother(1.0)
    pts = {"left_shadow_px": [1, 1], "right_shadow_px": [2, 2]}
    assert s({**pts, "shadow_on_retina": True})["shadow_on_retina"] is True
    assert s({"rod_a_px": [5, 5]})["shadow_on_retina"] is True         # held from the push before
    assert "shadow_on_retina" not in s(pts)                              # seen shadows again
