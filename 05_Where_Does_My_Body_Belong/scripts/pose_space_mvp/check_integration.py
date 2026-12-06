"""Exercise actual UI handlers through the Blender file bridge, without a browser."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import app
root=app.ROOT
source=np.array(Image.open(root/'outputs/interface_pose_preview.jpg').convert('RGB'))
initial=json.loads(app.BODY.read_text())
annotated,painting,match,preview,state,status=app.match_ui(source)
assert state is not None,status
assert Path(preview).is_file()
completed,state,message,saved=app.complete_ui(source,None,'Upload',state)
assert Path(saved).is_file() and Path(completed).is_file()
report=dict(match=state['match'],painting=state['painting']['title'],parameters=state['space_parameters'],completed_file=saved,preview=completed,ui_handlers_passed=True,source='saved annotated preview used as test input')
(root/'analysis/pose_space_mvp/integration_report.json').write_text(json.dumps(report,indent=2))
# Preserve honest provenance for the bootstrap current-body state.
app.atomic(app.BODY,initial)
request=app.submit('prepare',initial)
app.wait_for_blender(request)
print(json.dumps(report,indent=2))
