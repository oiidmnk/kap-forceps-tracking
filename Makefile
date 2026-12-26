PY := .venv/bin/python

.PHONY: setup test eval up down logs live-cam live-url sim-eval render background ml-live ml-cam cams circle calibration ml-down classic weights publish-weights publish-tracker
CAM ?= 0
SIM ?= TestRuns/mapskap1_2026-10-22_11-00-43+0200_forcepstraining_lev1/mapskap1_2026-10-22_11-00-43+0200_forcepstraining_lev1.mp4
ROT ?= 0
# ROD=1: the networks trained on the rod's shadow and the rod rule (services/mlseg, rodpose.py); empty: as before
ROD ?=
ROD_ON := $(filter-out 0,$(ROD))
setup:            ## local dev env (python>=3.10)
	$(or $(PYTHON),python3) -m venv .venv && .venv/bin/pip install -q -U pip && .venv/bin/pip install -q -e "services/detector[dev]"
test:
	.venv/bin/pip install -q aiohttp websockets jinja2
	.venv/bin/pytest -q services/detector
	PYTHONPATH=services .venv/bin/pytest -q services/orchestrator/tests
	PYTHONPATH=services/stream .venv/bin/pytest -q services/stream/tests
eval:             ## accuracy vs. the LabelMe annotations in data/annotated
	$(PY) scripts/evaluate.py
sim-eval: .venv-ml services/mlseg/weights/last.pt  ## 3D accuracy vs. the simulator's trajectory log (SIM=<video>, CSV next to it; DET=classic) -> artifacts/sim_gt_*
	.venv-ml/bin/python scripts/eval_sim_gt.py "$(SIM)" --detector $(or $(DET),ml)
up:               ## full stack: detector -> orchestrator -> stream -> viz
	docker compose up -d --build
	@echo "detector http://localhost:8000  orchestrator http://localhost:8090  viz http://localhost:8080"
down:
	docker compose down
logs:
	docker compose logs -f --tail 50
live-cam:         ## local webcam/capture card (index 0) -> stack running in docker; learns the background
	VIDEO_DIR="$(CURDIR)/data/video" DETECTOR_STATE=.detector_state.json SOURCE=$${CAM:-0} BACKGROUND_PATH= ORCHESTRATOR_URL=http://localhost:8090 .venv/bin/uvicorn detector.service:app --port 8001
live-url:         ## URL=rtsp://... or http://... MJPEG
	VIDEO_DIR="$(CURDIR)/data/video" DETECTOR_STATE=.detector_state.json SOURCE=$(URL) BACKGROUND_PATH= ORCHESTRATOR_URL=http://localhost:8090 .venv/bin/uvicorn detector.service:app --port 8001
services/mlseg/weights/last.pt:
	scripts/fetch_model.sh
weights:          ## fetch the latest (or V=<version>) model weights and the height tracker's from musicanalyzer.cc; ROD=1: those for ROD=1, too
	scripts/fetch_model.sh $(V)
	scripts/fetch_model.sh --tracker
	$(if $(ROD_ON),scripts/fetch_model.sh --rod && scripts/fetch_model.sh --tracker-rod)
publish-weights:  ## publish services/mlseg/weights/last.pt as a new version: make publish-weights V=v3 M="note"
	scripts/publish_model.sh $(if $(V),-v $(V)) $(if $(M),-m "$(M)")
publish-tracker:  ## publish services/mlseg/weights/tracker.pt (height tracker) as a new version of its own: make publish-tracker V=t2 M="note"
	scripts/publish_model.sh --tracker $(if $(V),-v $(V)) $(if $(M),-m "$(M)")
ml-live: $(if $(ROD_ON),rod-weights) services/mlseg/weights/last.pt  ## learned segmenter, native (uses the Apple GPU via MPS) on :8002; SOURCE=file|url|cam idx, PUSH=1 to feed the orchestrator
	test -d .venv-ml || (/opt/homebrew/bin/python3.14 -m venv .venv-ml && .venv-ml/bin/pip install -q torch torchvision timm opencv-python-headless numpy fastapi httpx "uvicorn[standard]" python-multipart)
	VIDEO_DIR="$(CURDIR)/data/video" PYTHONPATH=services/mlseg/src:services/detector/src MLSEG_CKPT=services/mlseg/weights/$(if $(ROD_ON),last_rod,last).pt \
	MLSEG_TRACKER_CKPT=$${MLSEG_TRACKER_CKPT:-services/mlseg/weights/$(if $(ROD_ON),tracker_rod,tracker).pt} MLSEG_ROD_RULE=$(ROD_ON) DETECTOR_STATE=.segmenter_state.json \
	MLSEG_TRACKER=$(or $(TRACKER),0) SOURCE=$${SOURCE:-data/video/forceps_lev1.mp4} ROTATE=$${ROTATE:-0} BACKGROUND_PATH= ORCHESTRATOR_URL=$${PUSH:+http://localhost:8090} \
	.venv-ml/bin/uvicorn mlseg.service:app --port 8002
cams:             ## list capture devices (index + resolution) - the ML venv is created by ml-live/ml-cam
	test -d .venv-ml || $(MAKE) .venv-ml
	.venv-ml/bin/python scripts/list_cams.py
.venv-ml:
	/opt/homebrew/bin/python3.14 -m venv .venv-ml && .venv-ml/bin/pip install -q torch torchvision timm opencv-python-headless numpy fastapi httpx "uvicorn[standard]" python-multipart
rod-weights:
	@for f in last_rod tracker_rod; do test -f services/mlseg/weights/$$f.pt || { echo "ROD=1 needs services/mlseg/weights/$$f.pt: make weights ROD=1"; exit 1; }; done
	@case "$(TRACKER)" in ""|0) echo "note: the rod rule only works with the height tracker: add TRACKER=1 or switch it on in the live view";; esac
ml-cam: $(if $(ROD_ON),rod-weights) ## ONE COMMAND: capture card (CAM=<index>, default 0) -> learned segmenter (Apple GPU) -> orchestrator -> viz.  ROT=180 if the image stands on its head, KEEP=1 keeps the saved eye circle, TRACKER=1 starts with the height tracker on, ROD=1 uses the new rod networks and the rod rule
	@docker info >/dev/null 2>&1 || { echo "Docker/OrbStack is not running - start it first (orb start)"; exit 1; }
	docker compose stop detector
	docker compose up -d --no-deps orchestrator stream viz
	$(if $(KEEP),,rm -f .segmenter_state.json)
	@until curl -sf localhost:8090/api/status >/dev/null; do sleep 1; done
	@curl -s -X PUT localhost:8090/api/source/detector-url -H 'content-type: application/json' -d '{"url":"http://host.docker.internal:8002"}' >/dev/null && echo "orchestrator -> segmenter on :8002"
	@$(MAKE) --no-print-directory calibration
	@echo "live view http://localhost:8002   calibration + eye circle http://localhost:8090   viz http://localhost:8080   (Ctrl+C stops the segmenter)"
	SOURCE=$(CAM) PUSH=1 ROTATE=$(ROT) $(MAKE) ml-live
circle:           ## fit the eye circle automatically on the running segmenter (retina must be in view); needed after ml-cam
	curl -s -X POST localhost:8002/config -H 'content-type: application/json' -d "{\"circle\":$$(curl -s localhost:8002/autocircle)}"
CAL ?= config/default_calibration.json
calibration:      ## CAL=<json>, default config/default_calibration.json (trocars, light, camera, eye/jaw size) -> running orchestrator + stream; keeps the eye circle
	@curl -sf localhost:8090/api/calibration | python3 -c 'import json, sys; cur = json.load(sys.stdin); new = json.load(open("$(CAL)")); [new.pop(k) for k in ("eye_center_px", "eye_radius_px")]; print(json.dumps({**cur, **new}))' \
	  | curl -sf -X PUT localhost:8090/api/calibration -H 'content-type: application/json' -d @- >/dev/null && echo "calibration ($(CAL)) -> orchestrator"
	-@curl -sf -X POST localhost:8090/api/apply-calibration >/dev/null && echo "calibration -> stream"
ml-down:          ## stop segmenter + dockerised orchestrator/stream/viz
	-lsof -ti tcp:8002 | xargs kill
	docker compose stop orchestrator stream viz
classic:          ## back to the classical detector (docker) as the stack's detector
	-lsof -ti tcp:8002 | xargs kill
	docker compose up -d detector orchestrator stream viz
	@until curl -sf localhost:8090/api/status >/dev/null; do sleep 1; done
	curl -s -X PUT localhost:8090/api/source/detector-url -H 'content-type: application/json' -d '{"url":"http://detector:8000"}'
render:           ## overlay video + csv of the sample video -> artifacts/
	mkdir -p artifacts && $(PY) scripts/render_video.py data/video/forceps_lev1.mp4 artifacts/result
background:       ## rebuild data/background.png (median of a tool-free-ish video)
	$(PY) scripts/make_background.py data/video/forceps_lev1.mp4 data/background.png
