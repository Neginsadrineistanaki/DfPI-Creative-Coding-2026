"""Install via Blender MCP. Publishes the actual viewport without editing scene data."""
import bpy,json,time
from pathlib import Path
ROOT=Path('/Users/neg/Desktop/Where_Does_My_Body_Belong')
FOLDER=ROOT/'outputs/studio'
CONTROL=ROOT/'analysis/studio/view_request.json'
STATUS=ROOT/'analysis/studio/blender_live.json'

def install():
    FOLDER.mkdir(parents=True,exist_ok=True);STATUS.parent.mkdir(parents=True,exist_ok=True)
    old=bpy.app.driver_namespace.get('body_studio_live')
    if old and bpy.app.timers.is_registered(old):bpy.app.timers.unregister(old)
    seen={'id':None,'frame':0}
    def tick():
        status={'timestamp':time.time(),'scenes':[s.name for s in bpy.data.scenes]}
        try:
            window=bpy.context.window or next(iter(bpy.context.window_manager.windows),None)
            if window is None:raise RuntimeError('No Blender window is open')
            if CONTROL.exists():
                req=json.loads(CONTROL.read_text())
                if req.get('id')!=seen['id']:
                    seen['id']=req.get('id')
                    target=bpy.data.scenes.get(req.get('scene',''))
                    if target is None:raise ValueError('Scene is not open in Blender')
                    window.scene=target
                    if target.camera:
                        for area in window.screen.areas:
                            if area.type=='VIEW_3D':area.spaces.active.region_3d.view_perspective='CAMERA'
            areas=[a for a in window.screen.areas if a.type=='VIEW_3D']
            if not areas:raise RuntimeError('Open a 3D viewport in Blender to resume the feed')
            area=max(areas,key=lambda a:a.width*a.height)
            # screenshot_area captures the editor as seen in Blender, including orbit/zoom.
            frame=FOLDER/('viewport_%d.png'%(seen['frame']%2))
            with bpy.context.temp_override(window=window,area=area):
                outcome=bpy.ops.screen.screenshot_area(filepath=str(frame),check_existing=False)
            if 'FINISHED' not in outcome:raise RuntimeError('Viewport capture unavailable')
            seen['frame']+=1
            status.update(status='live',scene=window.scene.name,frame=str(frame),frame_number=seen['frame'])
        except Exception as e:status.update(status='unavailable',message=str(e))
        tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(status));tmp.replace(STATUS)
        return 2.0
    bpy.app.driver_namespace['body_studio_live']=tick
    bpy.app.timers.register(tick,first_interval=.2)
    return 'Viewport publisher installed; 2 second refresh'
