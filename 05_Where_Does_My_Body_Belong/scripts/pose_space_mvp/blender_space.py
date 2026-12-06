"""Run through Blender MCP; the local timer only accepts this MVP's request schema."""
import bpy, math, json, os, time
from pathlib import Path
from mathutils import Vector
ROOT=Path('/Users/neg/Desktop/Where_Does_My_Body_Belong')
REQUEST=ROOT/'analysis/pose_space_mvp/request.json'
STATUS=ROOT/'analysis/pose_space_mvp/status.json'
NAME='Pose_To_Space_MVP'

def build(state, completed=False, destination=None):
    previous=bpy.context.window.scene
    scene=bpy.data.scenes.get(NAME)
    if scene is None:
        scene=bpy.data.scenes.new(NAME)
        collection=bpy.data.collections.new('MVP_Only_Architecture')
        scene.collection.children.link(collection)
        scene['mvp_owned']=True
    if not scene.get('mvp_owned'): raise ValueError('Scene name belongs to another project.')
    collection=scene.collection.children[0]
    for obj in list(scene.objects):
        if any(obj.name in s.objects for s in bpy.data.scenes if s!=scene):
            raise ValueError('MVP object is linked to protected scene.')
    for obj in list(scene.objects):
        data=obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if data and data.users==0:
            if isinstance(data,bpy.types.Mesh): bpy.data.meshes.remove(data)
            elif isinstance(data,bpy.types.Camera): bpy.data.cameras.remove(data)
            elif isinstance(data,bpy.types.Light): bpy.data.lights.remove(data)
    palette=state['painting']['palette']
    def material(label,color):
        name='MVP_'+label
        m=bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes=True;m.diffuse_color=(*color,1)
        p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=.8
        return m
    floor=material('Floor',palette[0]);wall=material('Boundaries',palette[1]);accent=material('Axis',palette[2])
    def box(name,size,loc,mat):
        x,y,z=[s/2 for s in size]
        vertices=[(a*x,b*y,c*z) for a,b,c in [(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)]]
        faces=[(0,4,6,2),(1,3,7,5),(0,1,5,4),(2,6,7,3),(0,2,3,1),(4,5,7,6)]
        mesh=bpy.data.meshes.new(name+'_Mesh');mesh.from_pydata(vertices,[],faces);mesh.update()
        o=bpy.data.objects.new(name,mesh);collection.objects.link(o);o.location=loc;mesh.materials.append(mat)
        bevel=o.modifiers.new('Adjustable_Edge_Bevel','BEVEL');bevel.width=.015;bevel.segments=3
        return o
    p=state['space_parameters'] if completed else state['painting']['spatial_seed']
    w,h,angle,rise=p['width_m'],p['height_m'],p['path_angle_deg'],p['floor_rise_m']
    box('MVP_Floor',(w,4,.15),(0,0,-.075),floor)
    box('MVP_Left_Boundary',(.15,4,h),(-w/2,0,h/2),wall)
    box('MVP_Rear_Boundary',(w*.55,.15,h),(-w*.225,2,h/2),wall)
    axis=box('MVP_Main_Axis',(.07,3.5,.016),(0,0,.012),accent)
    axis.rotation_euler.z=math.radians(angle)
    if completed:
        platform=box('MVP_Movement_Floor',(min(1.3,w*.5),1.5,max(.02,rise)),(.1,.85,max(.02,rise)/2),accent)
        platform.rotation_euler.z=math.radians(angle)
    # Right side is deliberately entirely open. Rear opening remains unfilled.
    img=bpy.data.images.load(state['painting']['image_path'],check_existing=True)
    if not img.packed_file:img.pack()
    panel=box('MVP_Painting_Reference',(.72,.06,.72*img.size[1]/img.size[0]),(-w*.225,1.88,1.45),accent)
    # Display the painting on a thin inset surface with explicit UVs.
    width=.64;height=width*img.size[1]/img.size[0]
    me=bpy.data.meshes.new('MVP_Reference_UV');me.from_pydata([(-width/2,0,-height/2),(width/2,0,-height/2),(width/2,0,height/2),(-width/2,0,height/2)],[],[(0,1,2,3)]);me.uv_layers.new()
    for poly in me.polygons:
        for li,uv in zip(poly.loop_indices,[(0,0),(1,0),(1,1),(0,1)]):me.uv_layers.active.data[li].uv=uv
    o=bpy.data.objects.new('MVP_Reference_Image',me);collection.objects.link(o);o.location=panel.location+Vector((.001,-.035,0))
    m=bpy.data.materials.get('MVP_Painting_Image') or bpy.data.materials.new('MVP_Painting_Image');m.use_nodes=True
    n=m.node_tree.nodes;n.clear();tex=n.new('ShaderNodeTexImage');tex.image=img;e=n.new('ShaderNodeEmission');e.inputs[1].default_value=.7;out=n.new('ShaderNodeOutputMaterial')
    m.node_tree.links.new(tex.outputs[0],e.inputs[0]);m.node_tree.links.new(e.outputs[0],out.inputs[0]);me.materials.append(m)
    def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    d=bpy.data.cameras.new('MVP_Camera');o=bpy.data.objects.new('MVP_Camera',d);collection.objects.link(o);o.location=(6,-7,5);aim(o,(0,.25,1));d.type='ORTHO';d.ortho_scale=8;scene.camera=o
    for name,loc,energy,color in [('Warm',(-2,-3,5),650,(1,.83,.65)),('Cool',(3,2,4),450,(.7,.85,1))]:
        d=bpy.data.lights.new('MVP_'+name,'AREA');d.energy=energy;d.size=4;d.color=color
        o=bpy.data.objects.new('MVP_'+name,d);collection.objects.link(o);o.location=loc;aim(o,(0,0,1))
    world=bpy.data.worlds.get('MVP_World') or bpy.data.worlds.new('MVP_World');world.use_nodes=True
    world.node_tree.nodes['Background'].inputs[1].default_value=.35;scene.world=world
    scene.unit_settings.system='METRIC';scene.render.engine='CYCLES';scene.cycles.samples=16
    scene.render.resolution_x=900;scene.render.resolution_y=750;scene.render.resolution_percentage=100
    scene['body_state_json']=json.dumps(state);scene['completed_with_movement']=completed
    scene['open_side']='right';scene['parameters_json']=json.dumps(p)
    # Save a copy so the current working file path and active scene remain intact.
    bpy.context.window.scene=scene
    try:
        if destination:
            destination=Path(destination)
            if destination.exists():raise FileExistsError(str(destination))
            bpy.ops.wm.save_as_mainfile(filepath=str(destination),copy=True)
        preview=ROOT/'outputs/pose_space_mvp'/('completed.png' if completed else 'unfinished.png')
        scene.render.filepath=str(preview)
        bpy.ops.render.render(write_still=True,scene=scene.name)
    finally:
        bpy.context.window.scene=previous
    return str(preview)

def install_watcher():
    old=bpy.app.driver_namespace.get('pose_space_mvp_timer')
    if old and bpy.app.timers.is_registered(old):bpy.app.timers.unregister(old)
    seen={'id':None}
    def tick():
        if not REQUEST.exists():return .5
        try:
            req=json.loads(REQUEST.read_text());request_id=req['id']
            if request_id==seen['id']:return .5
            seen['id']=request_id
            if req['action'] not in ('prepare','complete'):raise ValueError('Invalid MVP action')
            completed=req['action']=='complete'
            destination=ROOT/'outputs/pose_space_mvp'/('movement_'+request_id+'.blend') if completed else None
            preview=build(req['state'],completed,destination)
            status=dict(id=request_id,status='ok',preview=preview,saved_file=str(destination) if destination else None)
        except Exception as error:
            status=dict(id=seen['id'],status='error',message=str(error))
        temporary=STATUS.with_suffix('.tmp');temporary.write_text(json.dumps(status));temporary.replace(STATUS)
        return .5
    bpy.app.driver_namespace['pose_space_mvp_timer']=tick
    bpy.app.timers.register(tick,first_interval=.5)
