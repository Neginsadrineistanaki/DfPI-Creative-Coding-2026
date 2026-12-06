# Painted body twin → movement-completed space MVP

This separate prototype imports the existing `scripts/05_build_interface.py` pose functions without launching or changing that interface. It uses the same local YOLO weights, figure catalogue and pose references. The original app can stay on port 7860.

## Launch

From the project root:

```sh
python3 scripts/pose_space_mvp/app.py
```

Open http://127.0.0.1:7862. This development sandbox could not bind a local web port, so the server is **not running**. The actual callbacks and Blender bridge were exercised directly; webcam browser permissions and rendering still need a browser check on your machine.

1. Upload a full-body photo, or choose Webcam and allow camera access.
2. Click **Find my painted body twin**. The largest fully measurable body is matched against sufficiently visible painted figures, with a score and measured explanation.
3. Change pose (webcam), or upload another pose image while keeping the same matched painting.
4. Click **Complete space with my movement**. A fresh pose is extracted; the painting stays fixed and the scene parameters change. An independent Blender snapshot and preview are returned.

The webcam stream provides a live skeleton preview. Matching and geometry changes happen on button clicks, avoiding scene updates for every camera frame. No frames are uploaded to an external service.

## Blender connection

The agent installed a local file watcher through Blender MCP in the currently open Blender session. Keep Blender open. It only operates on its own `Pose_To_Space_MVP` scene and `MVP_` data, and saves copies without changing Blender's current file path or active scene. Previous scenes stay intact. The requested initial `outputs/pose_to_space_mvp.blend` is intentionally unfinished; each completion writes a new UUID-named file under `outputs/pose_space_mvp/`.

After restarting Blender, ask the agent to use Blender MCP to run:

```python
from pathlib import Path
root = Path('/Users/neg/Desktop/Where_Does_My_Body_Belong')
namespace = {'__name__': 'pose_space_mvp_blender'}
exec(compile((root/'scripts/pose_space_mvp/blender_space.py').read_text(), 'mvp_blender', 'exec'), namespace)
namespace['install_watcher']()
```

No external socket, Blender remote-code endpoint, or automatic startup script was added. Requests and responses are local JSON files under `analysis/pose_space_mvp/`. To stop the watcher through Blender MCP:

```python
callback = bpy.app.driver_namespace.get('pose_space_mvp_timer')
if callback and bpy.app.timers.is_registered(callback):
    bpy.app.timers.unregister(callback)
```

## Mapping and evidence

- Arm span / torso length → width: `clamp(1.6 + 0.75 * ratio, 2.0, 5.5)` metres.
- Visible body height / torso length → boundary height: `clamp(2.6 * ratio / 3.2, 2.1, 4.0)` metres.
- Torso tilt → axis and movement-floor direction, limited to ±30°.
- Mean knee bend → raised movement floor, limited to 0–0.24 metres.

These are design mappings of **2D proportions**, not inferred physical body measurements. Occluded required joints block completion instead of receiving fabricated values. Matching masks low-confidence joints and requires shared torso landmarks. The score is `1 / (1 + RMS normalized landmark distance)`, a heuristic similarity rather than a probability or identity judgment. It is not directly comparable to the older app's score.

Initial body state was re-estimated from `outputs/interface_pose_preview.jpg`, the existing annotated preview. It is explicitly marked as a saved annotated image, **not a newly captured live body**. A new upload/capture replaces it. Painted figure pose sets come from `analysis/pose_references.csv`. Spatial seed proportions come from that matched figure; material colours are quantized from the painting's coloured pixels, excluding neutral background when possible. Two boundaries, a floor and a directional strip remain intentionally incomplete, with the right side open.

## New artifacts

- `analysis/current_body_state.json`: landmarks, confidence, features, match and scene parameters.
- `analysis/pose_space_mvp/`: JSON requests/status and integration test report.
- `outputs/pose_to_space_mvp.blend`: initial unfinished scene, saved through Blender MCP.
- `outputs/pose_space_mvp/unfinished.png` and `completed.png`: render previews.
- `outputs/pose_space_mvp/movement_<uuid>.blend`: separate completion snapshots.
- `scripts/pose_space_mvp/app.py`: isolated upload/webcam interface and handlers.
- `scripts/pose_space_mvp/core.py`: measurable features, matching and parameter mappings.
- `scripts/pose_space_mvp/blender_space.py`: Blender geometry and watcher.
- `scripts/pose_space_mvp/test_core.py`: mapping and occlusion checks.
- `scripts/pose_space_mvp/check_integration.py`: actual callback/Blender integration check using the saved annotated image.

Run unit checks with `python3 -m unittest discover -s scripts/pose_space_mvp -p 'test_*.py' -v`. Run the integration check only while the Blender watcher is installed; it creates one additional completion snapshot and restores the initial unfinished state and honest bootstrap provenance afterward.
