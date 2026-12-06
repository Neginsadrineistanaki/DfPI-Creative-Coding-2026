"""One local workspace for body matching, datasets, Blender and saved studies."""
from pathlib import Path
import sys, json, math, time, uuid, argparse
import gradio as gr
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/pose_space_mvp'))
import app as mvp
from core import masked_distance, features
PIPE=mvp.PIPE
PAGE_SIZE=40
CSS=(ROOT/'studio/style.css').read_text()
CATALOG=PIPE.CATALOG
POSE_PREVIEWS=[]
for path in sorted((ROOT/'outputs/pose_preview').glob('*.jpg')):
    original=PIPE.record_for_path(path.name.split('_',1)[-1])
    if original:
        POSE_PREVIEWS.append({**original,'path':str(path),'source_image_path':original['path'],'dataset_label':'Pose previews','dataset_key':'pose_previews'})


def browse(query='',dataset='All datasets',page=0):
    q=str(query or '').lower().strip()
    source=POSE_PREVIEWS if dataset=='Pose previews' else CATALOG
    records=[r for r in source if (dataset=='All datasets' or r['dataset_label']==dataset) and (not q or q in ' '.join(str(r.get(k,'')) for k in ('title','artist','filename')).lower())]
    pages=max(1,math.ceil(len(records)/PAGE_SIZE));page=max(0,min(int(page),pages-1))
    current=records[page*PAGE_SIZE:(page+1)*PAGE_SIZE]
    return [(r['path'],PIPE.gallery_caption(r)) for r in current],current,page,f'{len(records)} paintings · page {page+1} / {pages}'


def choose(records,event:gr.SelectData):
    index=event.index[0] if isinstance(event.index,tuple) else event.index
    if not isinstance(index,int) or not 0<=index<len(records):return None,'No painting selected',None
    r=records[index]
    caption=' — '.join(x for x in (r['title'] or r['filename'],r['artist']) if x)
    return r['path'],caption,r


def scene_request(name):
    if not name:raise gr.Error('Choose a scene first.')
    mvp.atomic(ROOT/'analysis/studio/view_request.json',dict(id=uuid.uuid4().hex,scene=name))
    return f'Opening {name} in Blender.'


def live_view(enabled=True):
    if not enabled:return gr.skip(),'Blender view paused',gr.skip()
    path=ROOT/'analysis/studio/blender_live.json'
    if not path.exists():return gr.skip(),'Blender feed is disconnected',gr.skip()
    try:
        status=json.loads(path.read_text());age=time.time()-status['timestamp']
        choices=status.get('scenes',[])
        dropdown=gr.update(choices=choices)
        if age>8:return gr.skip(),f'Blender feed stopped · last update {int(age)} seconds ago',dropdown
        if status.get('status')!='live':return gr.skip(),status.get('message','Blender viewport unavailable'),dropdown
        with Image.open(status['frame']) as image:frame=image.convert('RGB').copy()
        return frame,f"Live · {status['scene']} · updated {int(age)}s ago",dropdown
    except (OSError,ValueError,KeyError):return gr.skip(),'Waiting for Blender frame',gr.skip()


def rank_paintings(state,source):
    width,height=PIPE.get_source_size(source)
    vector=PIPE.normalise_pose(state['keypoints_px'],state['keypoint_confidences'],width,height)['vector']
    ranked=[]
    for r in mvp.REFERENCES:
        conf=json.loads(r['keypoint_confidences_json'])
        d=masked_distance(vector,json.loads(r['pose_vector_json']),state['keypoint_confidences'],conf)
        if not math.isfinite(d) or not Path(r['image_path']).exists():continue
        try:features(json.loads(r['keypoints_json']),conf)
        except ValueError:continue
        ranked.append((d,r))
    ranked.sort(key=lambda item:item[0]);seen=set();records=[];gallery=[]
    for d,r in ranked:
        if r['filename'] in seen:continue
        seen.add(r['filename']);record=PIPE.record_for_path(r['image_path'])
        if record:
            records.append(record);gallery.append((record['path'],f"{record['title'] or record['filename']} · {1/(1+d):.1%}"))
        if len(gallery)==12:break
    return gallery,records


def find_twin(upload,camera,mode):
    source=camera if mode=='Webcam' else upload
    try:
        state,pose=mvp.analyse(source,prepare=False)
        gallery,records=rank_paintings(state,source)
        # Matching remains useful even if Blender is disconnected.
        request=mvp.submit('prepare',state)
        try:
            status=mvp.wait_for_blender(request,timeout=25)
            view=status['preview'];message='Unfinished space ready. Move, then complete it.'
        except ValueError:
            view=gr.skip();message='Body matched. Blender has not responded yet.'
        title=state['painting']['title'];artist=state['painting']['artist']
        text=f"{title}{' — '+artist if artist else ''}\n\n{state['match']['similarity']:.1%} pose similarity\n\n{state['match']['explanation']}"
        return pose,state['painting']['image_path'],text,state,gallery,records,view,message
    except Exception as error:
        return gr.skip(),gr.skip(),str(error),None,[],[],gr.skip(),'Use a full-body image with visible arms and legs.'


def context(record,state):
    if not record:raise gr.Error('Select a painting from the catalogue.')
    mvp.atomic(ROOT/'analysis/studio/selected_painting.json',record)
    if not state:return 'Painting selected. Find your body twin before creating the space.',gr.skip(),state
    import copy
    updated=copy.deepcopy(state)
    # Context selection changes the spatial reference while retaining the body-twin match.
    updated['body_twin_painting']=updated.get('body_twin_painting',updated['painting'])
    updated['painting']={**updated['painting'],'filename':record['filename'],'image_path':record.get('source_image_path',record['path']),'title':record['title'],'artist':record['artist'],'palette':mvp.palette(record.get('source_image_path',record['path']))}
    request=mvp.submit('prepare',updated)
    try:
        result=mvp.wait_for_blender(request,25)
        return 'Spatial reference updated. Your body twin is retained.',result['preview'],updated
    except ValueError:return 'Reference selected. Waiting for Blender.',gr.skip(),updated


def saved_studies():
    paths=sorted((ROOT/'outputs').glob('*.blend'))
    return paths


def make_app():
    initial=json.loads(mvp.BODY.read_text()) if mvp.BODY.exists() else None
    catalogue,records,page,total=browse()
    figures=sum(r['dataset_key']=='figure_paintings' for r in CATALOG)
    absent=sum(r['dataset_key']=='human_absent_paintings' for r in CATALOG)
    state_path=ROOT/'analysis/studio/blender_live.json'
    scenes=json.loads(state_path.read_text()).get('scenes',[]) if state_path.exists() else []
    with gr.Blocks(title='Where Does My Body Belong?') as studio:
        gr.HTML(f'<header class="studio-header"><div><h1>Where Does My Body Belong?</h1><p>Find a painted body twin. Complete the painting as space.</p></div><div class="index">{figures} figures / {absent} spaces / {len(mvp.REFERENCES)} poses</div></header>',elem_id='body-studio-header')
        session=gr.State(initial);match_records=gr.State([]);catalog_records=gr.State(records);page_state=gr.State(page);selected_record=gr.State(None)
        with gr.Tabs():
            with gr.Tab('Body & space'):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1,min_width=260):
                        gr.Markdown('### Your body')
                        mode=gr.Radio(['Upload','Webcam'],value='Upload',label='Source',show_label=False)
                        upload=gr.Image(sources=['upload'],type='numpy',label='Full-body image',height=300)
                        camera=gr.Image(sources=['webcam'],type='numpy',streaming=True,label='Camera',height=300,visible=False)
                        pose=gr.Image(label='Pose',height=240)
                        find=gr.Button('Find my painted body twin',variant='primary')
                    with gr.Column(scale=1,min_width=260):
                        gr.Markdown('### Painted body twin')
                        twin=gr.Image(value=initial['painting']['image_path'] if initial else None,label='Closest figure',height=380)
                        details=gr.Markdown(f"{initial['painting']['title']}\n\n{initial['match']['similarity']:.1%} pose similarity\n\n{initial['match']['explanation']}\n\nInitial pose: saved preview." if initial else 'No body matched yet.')
                    with gr.Column(scale=2,min_width=400):
                        gr.Markdown('### Blender')
                        feed=gr.Image(label='Live viewport',height=500,interactive=False)
                        connection=gr.Markdown('Connecting to Blender…',elem_classes='section-note')
                        with gr.Row():
                            scene=gr.Dropdown(choices=scenes,value=scenes[0] if scenes else None,label='Open scene',scale=3)
                            show_scene=gr.Button('View scene',scale=1)
                        enabled=gr.Checkbox(value=True,label='Refresh live view every 2 seconds')
                        complete=gr.Button('Complete space with my movement',variant='primary')
                        note=gr.Markdown('Arm span → width · height → scale · tilt → direction · knees → floor rise',elem_classes='section-note')
                status=gr.Textbox(label='Status',interactive=False)
                with gr.Accordion('Space preview and export',open=False):
                    render=gr.Image(label='Latest space render',height=380)
                    download=gr.File(label='Download completed Blender space')
                gr.Markdown('### More figure matches')
                matches=gr.Gallery(columns=6,height=280,object_fit='contain',label='Pose matches',allow_preview=False)
            with gr.Tab('Paintings'):
                with gr.Row():
                    search=gr.Textbox(label='Search',placeholder='Title, artist or filename',scale=3)
                    dataset=gr.Dropdown(choices=['All datasets','Figure paintings','Human-absent paintings','Pose previews'],value='All datasets',label='Dataset',scale=2)
                    search_button=gr.Button('Search',scale=1)
                count=gr.Markdown(total)
                gallery=gr.Gallery(value=catalogue,columns=6,height=650,object_fit='contain',label='All paintings',allow_preview=False)
                with gr.Row():
                    prev=gr.Button('Previous');nxt=gr.Button('Next')
                with gr.Row():
                    selected=gr.Image(label='Selected painting',height=350)
                    with gr.Column():
                        caption=gr.Markdown('Select a painting.')
                        use=gr.Button('Use as spatial reference')
                        context_status=gr.Markdown()
            with gr.Tab('Studies'):
                gr.Markdown('### Saved Blender studies\nAll versions are kept. Choose an open scene to view it in Blender, or download a saved file.')
                with gr.Row():
                    studies=gr.Dropdown(choices=[(p.stem,str(p)) for p in saved_studies()],label='Saved file',scale=3)
                    get_file=gr.Button('Download file',scale=1)
                study_file=gr.File(label='Blender file')
                previews=[(str(p),p.stem.replace('_',' ')) for p in sorted((ROOT/'outputs').glob('*preview.png'))]
                previews.extend((str(p),p.stem) for p in (ROOT/'outputs/pose_space_mvp').glob('*.png'))
                gr.Gallery(value=previews,columns=3,height=500,object_fit='contain',label='Study previews')
        timer=gr.Timer(2)
        timer.tick(live_view,enabled,[feed,connection,scene],queue=False,show_progress='hidden')
        studio.load(live_view,enabled,[feed,connection,scene],queue=False)
        mode.change(lambda v:(gr.update(visible=v=='Upload'),gr.update(visible=v=='Webcam')),mode,[upload,camera],queue=False)
        def live_pose(frame):
            if frame is None:return None
            with mvp.LOCK:
                return PIPE.annotated_rgb(PIPE.predict_pose(np.ascontiguousarray(frame[:,:,::-1])))
        camera.stream(live_pose,camera,pose,stream_every=.8,concurrency_limit=1)
        find.click(find_twin,[upload,camera,mode],[pose,twin,details,session,matches,match_records,render,status],concurrency_limit=1)
        complete.click(mvp.complete_ui,[upload,camera,mode,session],[render,session,status,download],concurrency_limit=1)
        show_scene.click(scene_request,scene,status,queue=False)
        def reset(q,d):return browse(q,d,0)
        for event in (search_button.click,search.submit,dataset.change):
            event(reset,[search,dataset],[gallery,catalog_records,page_state,count])
        prev.click(lambda q,d,p:browse(q,d,p-1),[search,dataset,page_state],[gallery,catalog_records,page_state,count])
        nxt.click(lambda q,d,p:browse(q,d,p+1),[search,dataset,page_state],[gallery,catalog_records,page_state,count])
        gallery.select(choose,catalog_records,[selected,caption,selected_record])
        matches.select(choose,match_records,[selected,caption,selected_record])
        use.click(context,[selected_record,session],[context_status,render,session],concurrency_limit=1)
        def existing_file(path):
            allowed={str(p) for p in saved_studies()}
            if path not in allowed:raise gr.Error('Choose a saved study.')
            return path
        get_file.click(existing_file,studies,study_file)
    return studio


def build_theme():
    # Pass concrete Color/Size objects: Gradio's shortcut resolver expects registry
    # entries with .name and can fail when a string reaches that resolver.
    theme=gr.themes.Soft(
        primary_hue=gr.themes.colors.gray,
        secondary_hue=gr.themes.colors.gray,
        neutral_hue=gr.themes.colors.gray,
        text_size=gr.themes.sizes.text_md,
        spacing_size=gr.themes.sizes.spacing_md,
        radius_size=gr.themes.sizes.radius_md,
        font=['Helvetica','Arial','sans-serif'],
        font_mono=['Helvetica','Arial','sans-serif'])
    theme.set(
        body_background_fill='#000',body_background_fill_dark='#000',body_text_color='#fff',body_text_color_dark='#fff',
        background_fill_primary='#000',background_fill_primary_dark='#000',background_fill_secondary='#090909',background_fill_secondary_dark='#090909',
        block_background_fill='#000',block_background_fill_dark='#000',block_border_color='#333',block_border_color_dark='#333',
        button_primary_background_fill='#fff',button_primary_background_fill_dark='#fff',button_primary_text_color='#000',button_primary_text_color_dark='#000')
    return theme


def launch(port=7861):
    # Gradio 6 accepts the theme and CSS at launch, not in Blocks().
    make_app().queue().launch(server_name='127.0.0.1',server_port=port,inbrowser=True,allowed_paths=[str(ROOT)],css=CSS,theme=build_theme(),footer_links=[],show_error=True)

if __name__=='__main__':
    from start import main
    raise SystemExit(main())
