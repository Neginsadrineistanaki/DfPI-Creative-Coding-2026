"""Separate MVP UI. Launch: python3 scripts/pose_space_mvp/app.py"""
from pathlib import Path
import csv, json, importlib.util, math, threading, time, uuid, argparse
from datetime import datetime, timezone
import gradio as gr
import numpy as np
from PIL import Image
from core import features, parameters, masked_distance, explain

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('existing_pose_pipeline',ROOT/'scripts/05_build_interface.py')
PIPE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PIPE)
PIPE.MODEL_NAME=str(ROOT/'yolo26n-pose.pt')
BODY=ROOT/'analysis/current_body_state.json'
IPC=ROOT/'analysis/pose_space_mvp'
LOCK=threading.Lock()
with (ROOT/'analysis/pose_references.csv').open() as f:
    REFERENCES=list(csv.DictReader(f))

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def palette(path):
    image=Image.open(path).convert('RGB').resize((100,100))
    pixels=[p for p in image.getdata() if max(p)-min(p)>35 and 35<sum(p)/3<220]
    if len(pixels)<30: pixels=list(image.getdata())
    strip=Image.new('RGB',(len(pixels),1));strip.putdata(pixels)
    im=strip.quantize(colors=5)
    colors=sorted(im.getcolors(),reverse=True);values=im.getpalette()
    return [[max(.06,min(.8,values[i*3+j]/255)) for j in (0,1,2)] for _,i in colors[:3]]

def extract(source):
    if source is None:raise ValueError('Upload a body image or capture a webcam frame first.')
    prediction=PIPE.predict_pose(np.ascontiguousarray(source[:,:,::-1]) if isinstance(source,np.ndarray) else source)
    persons=PIPE.extract_persons(prediction,source)
    if not persons:raise ValueError('No clear body detected. Include arms, hips, knees and feet.')
    xy=PIPE.tensor_to_list(prediction.keypoints.xy);conf=PIPE.tensor_to_list(prediction.keypoints.conf)
    # Prefer the largest measurable person, avoiding incidental passers-by.
    candidates=[]
    for person in persons:
        i=person['person_index']
        try:f=features(xy[i],conf[i])
        except ValueError:continue
        pts=xy[i];area=(max(p[0] for p in pts)-min(p[0] for p in pts))*(max(p[1] for p in pts)-min(p[1] for p in pts))
        candidates.append((area,person,f,xy[i],conf[i]))
    if not candidates:raise ValueError('A full body with visible wrists, hips, knees and ankles is required; hidden joints are not guessed.')
    _,person,f,points,confidence=max(candidates,key=lambda item:item[0])
    return prediction,person,f,points,confidence

def analyse(source,provenance='fresh upload or webcam frame',prepare=True):
    with LOCK:
        prediction,person,f,points,confidence=extract(source)
        ranked=[]
        for row in REFERENCES:
            refconf=json.loads(row['keypoint_confidences_json'])
            distance=masked_distance(person['vector'],json.loads(row['pose_vector_json']),confidence,refconf)
            if not math.isfinite(distance) or not Path(row['image_path']).is_file():continue
            try:rf=features(json.loads(row['keypoints_json']),refconf)
            except ValueError:continue
            ranked.append((distance,row,rf))
        if not ranked:raise ValueError('No sufficiently visible full-body figure reference is available.')
        distance,row,rf=min(ranked,key=lambda item:item[0])
        state=dict(schema_version=1,captured_at=datetime.now(timezone.utc).isoformat(),source=provenance,
            person_index=person['person_index'],keypoints_px=points,keypoint_confidences=confidence,
            features=f,space_parameters=parameters(f),
            painting=dict(filename=row['filename'],image_path=row['image_path'],title=row['title'],artist=row['artist'],pose_id=row['pose_id'],palette=palette(row['image_path']),spatial_seed=dict(width_m=round(max(2.4,min(4.2,2.4+.35*rf['arm_span_torso_ratio'])),3),height_m=round(max(2.2,min(3.5,2.6*rf['body_height_torso_ratio']/3.2)),3),path_angle_deg=round(max(-15,min(15,rf['torso_tilt_deg'])),3),floor_rise_m=0)),
            match=dict(similarity=1/(1+distance),distance=distance,score_definition='1/(1 + RMS normalized pose distance), shared visible joints; heuristic, not a probability',explanation=explain(f,rf)))
        atomic(BODY,state)
        if prepare:submit('prepare',state)
        return state,PIPE.annotated_rgb(prediction)

def submit(action,state):
    request_id=uuid.uuid4().hex
    atomic(IPC/'request.json',dict(id=request_id,action=action,state=state))
    return request_id

def wait_for_blender(request_id,timeout=90):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        path=IPC/'status.json'
        if path.exists():
            status=json.loads(path.read_text())
            if status.get('id')==request_id:
                if status['status']=='error':raise ValueError(status['message'])
                return status
        time.sleep(.3)
    raise ValueError('Blender did not respond. Reinstall the MVP watcher using the README instructions, then retry.')

def description(state):
    p=state['painting'];m=state['match']
    return f"### {p['title']} — {p['artist']}\nSimilarity: **{m['similarity']:.1%}** (pose score, not probability).\n\n{m['explanation']}\n\nSource: {state['source']}"

def match_ui(source):
    try:
        state,annotated=analyse(source,prepare=False)
        request_id=submit('prepare',state);status=wait_for_blender(request_id)
        return annotated,state['painting']['image_path'],description(state),status['preview'],state,'Unfinished space ready. The right side stays open.'
    except Exception as error:
        return None,None,str(error),None,None,'Capture a clear full-body pose and retry.'

def complete_ui(upload,camera,mode,state):
    if not state:raise gr.Error('Find your painted body twin first.')
    source=camera if mode=='Webcam' else upload
    try:
        with LOCK:
            _,person,f,points,confidence=extract(source)
            updated=json.loads(json.dumps(state));updated.update(features=f,space_parameters=parameters(f),keypoints_px=points,keypoint_confidences=confidence,
                captured_at=datetime.now(timezone.utc).isoformat(),source='movement button: '+mode.lower(),person_index=person['person_index'])
            # Keep the painting that seeded this unfinished space; only the body changes it.
            atomic(BODY,updated)
            request_id=submit('complete',updated);status=wait_for_blender(request_id)
        return status['preview'],updated,f"Movement applied: {updated['space_parameters']}\nSaved: {status['saved_file']}",status['saved_file']
    except Exception as error:raise gr.Error(str(error))

def make_app():
    initial=json.loads(BODY.read_text()) if BODY.exists() else None
    with gr.Blocks(title='Painted body twin → space MVP') as app:
        gr.Markdown('# My body finds a painted body twin\nThen completes the painting as space. Isolated MVP; the original interface remains on port 7860.')
        session=gr.State(initial)
        with gr.Row():
            with gr.Column():
                mode=gr.Radio(['Upload','Webcam'],value='Upload',label='Body source')
                upload=gr.Image(sources=['upload'],type='numpy',label='Upload a full-body image')
                camera=gr.Image(sources=['webcam'],type='numpy',streaming=True,label='Live webcam / capture')
                live=gr.Image(label='Live pose preview')
                find=gr.Button('Find my painted body twin',variant='primary')
            with gr.Column():
                annotated=gr.Image(label='Extracted body pose')
                painting=gr.Image(value=initial['painting']['image_path'] if initial else None,label='Top matching figure painting')
                match=gr.Markdown(description(initial) if initial else 'Upload or capture a pose to begin.')
        view=gr.Image(value=str(ROOT/'outputs/pose_space_mvp/unfinished.png') if (ROOT/'outputs/pose_space_mvp/unfinished.png').exists() else None,label='Unfinished / movement-completed Blender space')
        gr.Markdown('Arm span → width · body height proportion → vertical scale · torso tilt → path direction · leg bend → floor rise. The right side stays open. These are 2D proportions, not calibrated body measurements.')
        complete=gr.Button('Complete space with my movement',variant='primary')
        status=gr.Textbox(label='Space status',interactive=False)
        download=gr.File(label='Completed Blender file')
        def preview(frame):
            with LOCK:
                if frame is None:return None
                result=PIPE.predict_pose(np.ascontiguousarray(frame[:,:,::-1]))
                return PIPE.annotated_rgb(result)
        camera.stream(preview,camera,live,stream_every=.8,concurrency_limit=1)
        find.click(lambda u,c,m:match_ui(c if m=='Webcam' else u),[upload,camera,mode],[annotated,painting,match,view,session,status],concurrency_limit=1)
        complete.click(complete_ui,[upload,camera,mode,session],[view,session,status,download],concurrency_limit=1)
    return app

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bootstrap',action='store_true');args=parser.parse_args()
    if args.bootstrap:
        state,_=analyse(str(ROOT/'outputs/interface_pose_preview.jpg'),'saved annotated interface preview; re-estimated, not a fresh capture',prepare=False)
        print(json.dumps(dict(painting=state['painting'],match=state['match'],features=state['features']),indent=2))
    else:
        make_app().queue().launch(server_name='127.0.0.1',server_port=7862,inbrowser=False,allowed_paths=[str(ROOT)])
