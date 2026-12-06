# Where Does My Body Belong — Studio

Double-click **Open Studio.command** in the project folder. The unified interface opens in your browser at http://127.0.0.1:7861. The earlier app on port 7860 and all Blender files are preserved.

The interface has three tabs:

- **Body & space:** upload or webcam, live skeleton, best painted-body twin with score and explanation, more figure matches, movement completion, space export, and the actual Blender viewport.
- **Paintings:** all 212 verified figure paintings and 186 human-absent paintings, searchable by title, artist or filename. Pagination reaches the entire catalogue. The dataset menu also exposes the extracted pose previews. A selected painting can become the spatial reference while preserving the matched body twin.
- **Studies:** every top-level saved Blender study, downloads and existing render previews. Use the Blender scene selector in Body & space to inspect any scene already open in Blender without loading another file over the current project.

Style: black background, Helvetica/Arial, white text, square edges, simple rules. No external web fonts, gradients or decorative cards.

## Live Blender view

A publisher installed through Blender MCP takes a screenshot of the actual 3D editor every two seconds. Orbiting, zooming and scene changes in Blender appear in the interface. The view includes Blender's viewport overlays and controls; it is a live periodically refreshed editor view, not an interactive embedded Blender viewport or video stream. The panel labels stale or disconnected frames. Pause display refresh with the checkbox. Scene selection changes only the active view; it does not edit or save existing scenes.

The publisher currently runs in the open Blender session. After restarting Blender, reinstall it through Blender MCP:

```python
from pathlib import Path
source = Path('/Users/neg/Desktop/Where_Does_My_Body_Belong/studio/blender_live.py')
ns = {'__name__': 'body_studio_live'}
exec(compile(source.read_text(), str(source), 'exec'), ns)
ns['install']()
```

Movement completion uses the MVP watcher installed in the same Blender session (see the MVP README for restart instructions). It saves new UUID-named files under `outputs/pose_space_mvp/`; no previous study is overwritten.

## State and files

- `studio/interface.py`, `style.css`: unified interface.
- `studio/blender_live.py`: read-only viewport publisher plus explicit scene-view requests.
- `analysis/studio/blender_live.json`: connection, scene list and frame freshness.
- `analysis/studio/view_request.json`: optional scene-view request, created on selection.
- `analysis/studio/selected_painting.json`: spatial reference selection, separate from the original `selected_scene.json`.
- `outputs/studio/viewport_0.png`, `viewport_1.png`: rotating live editor frames.

This sandbox cannot bind a local web server. The launcher is ready for the local desktop; the web interface is **not currently running**. Construction, catalogue pagination and the live Blender publisher were checked here. A fresh webcam session and browser layout still need a desktop check. The original interface code and all existing Blender files were not modified.

## Startup ownership

`Open Studio.command` starts only `studio/start.py` on port 7861. Startup takes a process lock, reopens a verified existing Studio instead of launching a second copy, and reports the actual OS bind error if listening is denied or another application occupies the port. The legacy interface is built only by `build_legacy_app()` and launches only when its script is run directly (port 7860). The standalone earlier MVP launches only when directly invoked (port 7862). Importing their pose functions constructs no legacy UI and starts no server.

The exact launcher was executed during the fix. This environment denied the socket bind with `EPERM`, so a real listening server could not be verified here. Startup unit tests cover one launch on 7861, reuse of an existing Studio, occupied ports, permission denial, and importing the pipeline without constructing a Gradio UI.
