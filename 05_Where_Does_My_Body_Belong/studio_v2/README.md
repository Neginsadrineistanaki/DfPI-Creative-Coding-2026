# Where Does My Body Belong? · Studio v2

From the project root, use the Python environment that runs the original Studio.
The guided shell uses Gradio 6. Photo matching also uses the existing
Ultralytics, PyTorch, NumPy and Pillow dependencies and local pose weights.

```sh
python3 -B -m studio_v2.app
```

Open http://127.0.0.1:7863. Each page load starts a new session. Upload a
full-body photo or select the camera icon, allow webcam access, and press the
shutter button to capture a frame. Then select **Find my painted body**.
Stage 1 converts HEIC and HEIF captures using macOS `sips`. Install
`pillow-heif` in the Studio Python environment to enable software decoding
when `sips` cannot read a capture.
**Use a saved sample** lets you try the entire flow without running inference.
Accept the match or search the human-absent catalogue and choose another
world. Search uses the title, artist, filename and the original collection
search terms. Accepting or selecting a painting opens Stage 4 and requests
the initial scene. The palette and dominant edges shape an irregular ground,
six curved ribbons and translucent veils, and a central opening sized
from the painting's low-detail area. The folded landmark follows the
matched figure and the painting's contrast, or the contrast alone when
the painting has no figure.
After **World created** appears with the Blender render and saved path,
select **Enter this world** to open Stage 5. If creation fails, Stage 4
shows Blender's error and offers **Retry Blender creation**.

Open Blender with the existing Blender MCP add-on running on its local port
(9876 by default, configurable through `BLENDER_MCP_PORT`). Studio v2
installs its scene updater through that add-on when a participant enters.
Each session saves a scene at `analysis/studio_v2/worlds/<session-id>/world.blend`.
Blender shows four named viewport handles in the painting world. The Control
Map shows **Central Crest**, **Left Ribbon**, **Right Ribbon**
and **Central Opening**. The last zone shapes the ribbons framing the opening.

In Stage 5, select a zone in the **Control Map**, then select **Start Live
Capture**, allow webcam access and keep part of your body in view. If the
preview opens but no frames arrive, select **Record** in the webcam panel.
Studio v2 targets four pose updates per second and uses the hip midpoint,
shoulder midpoint, weighted upper-body centroid, or person-box centre,
in that order. The first valid pose sets the reference position for the selected
zone. Horizontal motion stretches and rotates it. Vertical motion changes its
height and opening. Speed changes its thickness, and shoulder angle controls
asymmetry. The Control Map highlights the active zone and the readout shows
tracking status, Body X and Y, and deformation amount.

Switch zones during capture to set a new reference pose while retaining earlier
changes. **Reset Selected Zone** restores the selected zone, and **Reset All
Zones** restores the whole set. **Stop Live Capture** waits for Blender to
confirm the save. If Blender disconnects, start its MCP add-on and restart
capture to send the retained zone settings.

If streaming is unavailable, select a zone and open **Two-snapshot fallback**.
Take a webcam snapshot, select **Capture starting position**, move, then take
a second snapshot and select **Capture ending position**. The pose difference
sets the selected zone's deformation.

Session JSON in `analysis/studio_v2/sessions/` stores painting selections,
pose landmarks, deformation settings and the current stage. Gradio handles webcam
frames and uploaded images in its local temporary cache. Reloading the page
starts a fresh session.

### Stage 6 · Set the Light

Install MediaPipe in the same Python environment as Studio and download
the [official Hand Landmarker model](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
before starting the app.

```sh
python3 -m pip install mediapipe
curl --fail --location https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
  --output studio_v2/hand_landmarker.task
```

Set `STUDIO_V2_HAND_MODEL` to use a model stored elsewhere. In Stage 6,
select **Key**, **Fill** or **Accent** in the **Control Map**, then select
**Start Light Control** and show one hand. Opening or closing your hand
changes the selected light's intensity. Switch lights to adjust another one.
Each light holds its last level when your hand leaves the frame. **Stop Light Control** saves the lighting
with the deformed world. Continue after the save or select **Skip light
control** to move on without completing the lighting step.

### Stage 7 · Colour the World with Sound

Choose **Start Sound Control** and allow microphone access. Near silence
softens the colours, quiet sounds reveal the painting palette, and louder
sounds increase saturation and add a soft glow. The browser sends a
derived sound level only. **Stop Sound Control** saves the current colour
with the session world. If the microphone is unavailable, use **Manual
colour control** or continue with the existing palette. **Sculpt the World with Your Hands**
is Stage 8 of 10.

### Stage 8 · Sculpt the World with Your Hands

Select **Start Hand Sculpting**, allow webcam access, and move one hand
to grow material through the painting world. Open your hand to widen
and soften the form. A second visible hand controls the membrane width.
**Stop Hand Sculpting** saves `HandSculpture_A` in the session world.
In Stage 9, a second participant can select a zone in the same Control Map
and choose **Start Second Body Control**. They can also grow
`HandSculpture_B`. Stage 10 saves the shared world with both sculptures
when present.

Run the tests from the project root. They use temporary storage and exercise
the Gradio configuration and callbacks without starting a server or Blender.

```sh
python3 -B -m unittest discover -s studio_v2 -v
```
