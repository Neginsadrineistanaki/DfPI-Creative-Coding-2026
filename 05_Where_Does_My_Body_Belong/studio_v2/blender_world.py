"""Runs inside Blender via the existing MCP add-on. Owns only Studio v2 data."""

import json
import math
import re
import time
from pathlib import Path
from uuid import UUID

import bpy
from mathutils import Vector

if __name__ != 'studio_v2_blender':
    from studio_v2.spatial import BUILD_POINTS, LIGHT_LOOKS, build_position, cool_painting_colour, sound_colour


def material(name, color, opacity=1, roughness=.65):
    item = bpy.data.materials.new(name)
    item.diffuse_color = (*color, opacity)
    item.use_nodes = True
    shader = item.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = roughness
    shader.inputs['Alpha'].default_value = opacity
    if opacity < 1:
        item.surface_render_method = 'DITHERED'
    return item


def surface_object(scene, name, vertices, faces, position, shader, thickness, role):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for face in mesh.polygons:
        face.use_smooth = True
    mesh.materials.append(shader)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = position
    obj['studio_v2_role'] = role
    shell = obj.modifiers.new('Surface thickness', 'SOLIDIFY')
    shell.thickness = thickness
    shell.offset = -1 if role == 'ground' else 0
    return obj


def ground_surface(width, depth, direction):
    vertices = [(0, 0, 0)]
    segments = 64
    for ring in (.28, .58, .82, 1):
        for index in range(segments):
            angle = math.tau * index / segments
            radius = ring * (1 + .075 * math.cos(3 * angle - direction)
                             + .038 * math.sin(5 * angle + direction))
            vertices.append((width * .56 * radius * math.cos(angle),
                             depth * .57 * radius * math.sin(angle),
                             .045 * ring * math.sin(2 * angle + direction)))
    faces = [(0, 1 + i, 1 + (i + 1) % segments) for i in range(segments)]
    for ring in range(3):
        inner = 1 + ring * segments
        outer = inner + segments
        for i in range(segments):
            following = (i + 1) % segments
            faces.append((inner + i, outer + i, outer + following, inner + following))
    return vertices, faces


def loft(point, columns=24, rows=5):
    vertices = [point(2 * i / (columns - 1) - 1, j / (rows - 1))
                for i in range(columns) for j in range(rows)]
    faces = [(i, i + rows, i + rows + 1, i + 1)
             for i in range(len(vertices) - rows) if i % rows != rows - 1]
    return vertices, faces


def ribbon_surface(length, height, bend, lean, phase):
    def point(u, v):
        taper = .34 + .66 * (1 - abs(u + .14 * math.sin(phase)) ** 1.6)
        crest = .81 + .19 * math.sin(2.6 * u + phase)
        return (length * .5 * u * (1 - .22 * v),
                bend * u * u + .12 * math.sin(4 * u + phase) + v * (lean + .26 * u),
                .03 + v * height * max(.23, taper) * crest)
    return loft(point)


def crest_surface(height, handedness):
    def point(u, v):
        angle = handedness * (2.55 * v + 1.05 * u)
        radius = (.30 + .44 * math.sin(math.pi * v)) * (1 + .24 * u)
        return (radius * math.cos(angle) + .31 * v,
                radius * math.sin(angle),
                .025 + height * v * (1 - .21 * abs(u)) + .09 * (u + 1))
    return loft(point, columns=21, rows=21)


def field_geometry(layout):
    """Place an uneven crescent of ribbons around an unoccupied central opening."""
    width, depth = layout['width'], layout['depth']
    negative = layout.get('negative_space', 1 - layout['density'])
    direction = layout.get('direction', 0)
    strength = layout.get('direction_strength', 0)
    turn = .28 * strength * math.cos(2 * direction)
    radius = .31 + .13 * negative
    axes = (-.22, .28, 1.23, 1.63, 2.78, 3.25)
    accents = layout.get('accents') or [
        {'detail': layout['density'], 'direction': direction, 'color': i % 5} for i in range(len(axes))
    ]
    pieces = []
    for index, (axis, accent) in enumerate(zip(axes, accents)):
        detail = accent['detail']
        axis += turn + .085 * math.sin(index * 2.1 + direction)
        phase = index * 1.73 + direction
        membrane = index % 2 == 1
        distance = radius * (1 + .10 * math.sin(index * 2.4 + direction)) + (.025 if membrane else 0)
        direction_bias = math.sin(2 * (accent['direction'] - axis))
        vertices, faces = ribbon_surface(
            min(width, depth) * (.25 + .16 * detail + .045 * math.sin(phase)),
            .95 + 1.6 * detail + .75 * (1 + math.sin(phase)),
            .22 + .32 * (1 + math.sin(phase + .9)),
            .12 + .34 * direction_bias, phase,
        )
        pieces.append({
            'name': f'Veil {index + 1}' if membrane else f'Pigment Fold {index + 1}',
            'role': 'membrane' if membrane else 'ribbon',
            'zone': 'OPENING' if index in (0, 5) else 'RIBBONS',
            'vertices': vertices, 'faces': faces,
            'position': (width * distance * math.cos(axis), depth * distance * math.sin(axis), .01),
            'yaw': axis - math.pi / 2 + .19 * strength * direction_bias,
            'thickness': (.012 + .027 * detail) if membrane else (.07 + .085 * detail),
            'opacity': (.46 + .20 * detail) if membrane else 1,
            'color': accent['color'],
        })
    figure = layout.get('figure_anchor', (.5, .5))
    focus = layout.get('contrast_anchor', figure)
    placement = [.7 * a + .3 * b for a, b in zip(figure, focus)]
    azimuth = math.atan2(.5 - placement[1], placement[0] - .5)
    if azimuth < -.32:
        azimuth = -.32 if placement[0] >= .5 else 3.44
    distance = radius * .96
    vertices, faces = crest_surface(2.5 + .8 * layout['density'], 1 if math.cos(2 * direction) >= 0 else -1)
    landmark = {
        'name': 'Folded Crest', 'role': 'landmark', 'zone': 'CREST', 'vertices': vertices, 'faces': faces,
        'position': (width * distance * math.cos(azimuth), depth * distance * math.sin(azimuth), .02),
        'yaw': direction, 'thickness': .085, 'opacity': 1,
    }
    return ground_surface(width, depth, direction), pieces, landmark


def select_eevee(scene):
    try:
        scene.render.engine = 'BLENDER_EEVEE'
    except TypeError:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'


def create_scene(identifier, layout):
    scene = bpy.data.scenes.new(f'Studio v2 {identifier}')
    scene['studio_v2_session'] = identifier
    scene['studio_v2_spatial_field'] = True
    select_eevee(scene)
    width, depth = layout['width'], layout['depth']
    palette = layout['palette']
    ground, ribbons, crest = field_geometry(layout)
    ground_color = tuple(.07 + .55 * channel for channel in palette[0])
    field = surface_object(scene, 'Painting Ground · Spatial Field', *ground, (0, 0, 0),
                           material('Field pigment', ground_color, roughness=.82), .14, 'ground')
    field['studio_v2_zone'] = 'FIELD'
    crest_color = max(palette, key=lambda color: sum(abs(a - b) for a, b in zip(color, palette[0])))
    crest_color = tuple(.16 + .79 * channel for channel in crest_color)
    for piece in [*ribbons, crest]:
        color = palette[piece['color']] if piece['role'] != 'landmark' else crest_color
        if piece['role'] == 'membrane':
            color = tuple(.13 + .79 * channel for channel in color)
        shader = material(piece['name'], color, piece['opacity'], .42 if piece['role'] == 'membrane' else .62)
        obj = surface_object(scene, piece['name'], piece['vertices'], piece['faces'], piece['position'],
                             shader, piece['thickness'], piece['role'])
        obj.rotation_euler.z = piece['yaw']
        obj['studio_v2_zone'] = piece['zone']
    camera = bpy.data.cameras.new('Painting Camera')
    camera.type = 'ORTHO'
    camera.ortho_scale = max(width, depth) * 1.75 + 2
    view = bpy.data.objects.new('Painting Camera', camera)
    scene.collection.objects.link(view)
    view.location = (width * .8, -9, 7)
    view.rotation_euler = (Vector((0, 0, .65)) - view.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = view
    scene.world = bpy.data.worlds.new('Painting Atmosphere')
    scene.world.color = (.18, .18, .18)
    prepare_scene(scene)
    return scene


NEUTRAL = {'scale': 1, 'opening': 1, 'height': 1, 'rotation': 0, 'tilt': 0, 'energy': 0}
CONTROL_NAMES = {zone: f'ControlPoint_{zone}' for zone in ('FIELD', 'RIBBONS', 'CREST', 'OPENING')}
REGION_COLORS = {'FIELD': (.70, .37, .19), 'RIBBONS': (.15, .65, .72),
                 'CREST': (.83, .28, .50), 'OPENING': (.53, .43, .89)}
LIGHT_SPECS = {
    'Key': ('Painting Key', (-3, -4, 7), 1400),
    'Fill': ('Painting Fill', (4, 2, 6), 850),
    'Accent': (None, (0, 4, 4), 250),
}


def prepare_scene(scene):
    """Install spatial controls once per scene, including legacy worlds."""
    if scene.get('studio_v2_control_map') == 3:
        return
    members = {zone: [] for zone in CONTROL_NAMES}
    existing_lamps = {}
    existing_controls = {}
    for obj in list(scene.objects):
        role = obj.get('studio_v2_role')
        if obj.get('studio_v2_control_point'):
            existing_controls[obj['studio_v2_control_point']] = obj
            continue
        if role == 'body_path' or obj.name.partition('.')[0] == 'BodyPath':
            obj.hide_viewport = obj.hide_render = True
            continue
        if role == 'growth':
            obj.hide_viewport = obj.hide_render = True
        if obj.type == 'LIGHT':
            existing_lamps[obj.get('studio_v2_light_point') or obj.name.partition('.')[0]] = obj
        if role in ('landmark', 'ribbon', 'membrane', 'ground'):
            for attr in ('location', 'rotation_euler', 'scale'):
                key = 'studio_v2_base_' + ('rotation' if attr == 'rotation_euler' else attr)
                if key not in obj:
                    obj[key] = list(getattr(obj, attr))
                setattr(obj, attr, tuple(obj[key]))
            shell = obj.modifiers['Surface thickness']
            if 'studio_v2_base_thickness' not in obj:
                obj['studio_v2_base_thickness'] = shell.thickness
            shell.thickness = obj['studio_v2_base_thickness']
            zone = obj.get('studio_v2_zone')
            if zone not in CONTROL_NAMES:
                # Older painting worlds precede the explicit geometry assignment.
                if role == 'ground':
                    zone = 'FIELD'
                elif role == 'landmark':
                    zone = 'CREST'
                elif obj.name.partition('.')[0] in ('Pigment Fold 1', 'Veil 6'):
                    zone = 'OPENING'
                else:
                    zone = 'RIBBONS'
            obj['studio_v2_zone'] = zone
            if zone == 'RIBBONS':
                bend = obj.modifiers.get('Studio ribbon bend')
                if bend is None:
                    bend = obj.modifiers.new('Studio ribbon bend', 'SIMPLE_DEFORM')
                bend.deform_method = 'BEND'
                bend.deform_axis = 'Z'
                bend.angle = 0
            members[zone].append(obj)

    missing = [zone for zone, objects in members.items() if not objects]
    if missing:
        raise ValueError(f'Painting world has no Blender targets for {", ".join(missing)}.')
    scene['studio_v2_zone_registry'] = json.dumps({
        zone: [obj.name for obj in objects] for zone, objects in members.items()
    })

    for zone, name in CONTROL_NAMES.items():
        objects = members[zone]
        x, y = (0, 0)
        if objects and zone not in ('FIELD', 'OPENING'):
            x, y = (sum(obj.location[axis] for obj in objects) / len(objects) for axis in (0, 1))
        marker = existing_controls.get(zone)
        if marker is None:
            marker = bpy.data.objects.new(name, None)
            scene.collection.objects.link(marker)
        marker['studio_v2_pivot'] = (x, y)
        marker.location = (x, y - 1.15 if zone == 'FIELD' else y, 1.8 if zone == 'CREST' else .48)
        marker.empty_display_type = 'SPHERE'
        marker.empty_display_size = .38
        marker.color = (*REGION_COLORS[zone], 1)
        marker.show_name = False
        marker.hide_render = True
        marker['studio_v2_control_point'] = zone
        marker['studio_v2_control_name'] = name

    for point, (legacy_name, location, power) in LIGHT_SPECS.items():
        name = f'LightPoint_{point}'
        obj = existing_lamps.get(point) or existing_lamps.get(legacy_name)
        if obj is None:
            lamp = bpy.data.lights.new(name, 'AREA')
            lamp.energy, lamp.size = power, 5
            obj = bpy.data.objects.new(name, lamp)
            scene.collection.objects.link(obj)
            obj.location = location
            obj.rotation_euler = (-Vector(location)).to_track_quat('-Z', 'Y').to_euler()
        obj.show_name = False
        lamp = obj.data
        lamp['studio_v2_base_energy'] = lamp.get('studio_v2_base_energy', lamp.energy)
        if point not in existing_lamps:
            lamp.energy = lamp['studio_v2_base_energy']
        obj['studio_v2_light_point'] = point
        obj['studio_v2_control_name'] = name
    scene['studio_v2_zones'] = {}
    scene['studio_v2_control_map'] = 3


def zone_registry(scene):
    registry = json.loads(scene['studio_v2_zone_registry'])
    objects = {obj.name: obj for obj in scene.objects}
    for zone in CONTROL_NAMES:
        names = registry.get(zone, [])
        if not names or any(name not in objects or objects[name].get('studio_v2_zone') != zone for name in names):
            raise ValueError(f'{zone} has missing Blender targets. Rebuild the painting world.')
    return registry, objects


def apply_zone(zone, targets, controls):
    yaw = math.radians(controls['rotation'])
    scale, opening, height, tilt, energy = (
        controls[key] for key in ('scale', 'opening', 'height', 'tilt', 'energy'))
    for obj in targets:
        x, y, z = obj['studio_v2_base_location']
        rx, ry, rz = obj['studio_v2_base_rotation']
        sx, sy, sz = obj['studio_v2_base_scale']
        thickness = obj['studio_v2_base_thickness']
        location = (x, y, z)
        if zone == 'FIELD':
            rotation = (rx + .28 * (opening - 1), ry + .35 * tilt + .35 * yaw, rz)
            size = (sx * scale, sy * opening, sz)
        elif zone == 'RIBBONS':
            rotation = (rx, ry + .20 * tilt, rz + yaw)
            size = (sx * scale, sy * opening, sz)
            obj.modifiers['Studio ribbon bend'].angle = max(-.85, min(.85, .85 * yaw + .44 * (opening - 1) + .3 * tilt))
            thickness *= 1 + energy
        elif zone == 'CREST':
            rotation = (rx, ry + .25 * tilt, rz + yaw)
            size = (sx, sy, sz * height)
            thickness *= 1 + 4 * energy
        else:  # OPENING has its own disjoint set of aperture edges.
            radius = opening * (.8 + .2 * scale)
            spread = 1 + .22 * tilt * (1 if x >= 0 else -1)
            location = (x * radius * spread, y * radius * spread, z)
            rotation = (rx, ry, rz + .45 * yaw)
            size = (sx * scale, sy, sz)
        obj.location = location
        obj.rotation_euler = rotation
        obj.scale = size
        obj.modifiers['Surface thickness'].thickness = thickness


def apply_controls(scene, zones, lights):
    registry, objects = zone_registry(scene)
    previous = scene.get('studio_v2_zones', {})
    for zone in CONTROL_NAMES:
        target = zones.get(zone, NEUTRAL)
        if target != dict(previous.get(zone, NEUTRAL)):
            apply_zone(zone, (objects[name] for name in registry[zone]), target)
    scene['studio_v2_zones'] = zones
    for obj in scene.objects:
        point = obj.get('studio_v2_light_point')
        if point in lights:
            lamp = obj.data
            energy = lamp['studio_v2_base_energy'] * lights[point]
            if lamp.energy != energy:
                lamp.energy = energy


def world_shaders(scene):
    materials = {item for obj in scene.objects if obj.type == 'MESH'
                 and 'studio_v2_base_location' in obj
                 for item in obj.data.materials if item and item.use_nodes}
    for item in materials:
        shader = item.node_tree.nodes.get('Principled BSDF')
        if shader is not None:
            yield item, shader


def apply_sound_colour(scene, level):
    for item, shader in world_shaders(scene):
        base = shader.inputs['Base Color']
        strength = shader.inputs.get('Emission Strength')
        if 'studio_v2_sound_base_colour' not in item:
            item['studio_v2_sound_base_colour'] = list(base.default_value)
            item['studio_v2_sound_base_emission'] = strength.default_value if strength is not None else 0
        original = item['studio_v2_sound_base_colour']
        rgb = sound_colour(original[:3], level)
        base.default_value = (*rgb, original[3])
        item.diffuse_color = (*rgb, item.diffuse_color[3])
        emission = shader.inputs.get('Emission Color')
        if emission is not None and strength is not None:
            baseline = item['studio_v2_sound_base_emission']
            emission.default_value = base.default_value
            strength.default_value = baseline + .16 * max(0, (level - .72) / .28)
    scene['studio_v2_sound_colour'] = level


def light_focus(point, layout):
    x, y = LIGHT_LOOKS[point][2]
    return (x * layout['width'], y * layout['depth'], .8)


def configure_light_focus(scene, layout):
    if scene.get('studio_v2_light_focus'):
        return
    for obj in scene.objects:
        point = obj.get('studio_v2_light_point')
        if point in LIGHT_LOOKS:
            colour, location, _, power, size = LIGHT_LOOKS[point]
            obj.location = location
            obj.rotation_euler = (Vector(light_focus(point, layout)) - Vector(location)).to_track_quat('-Z', 'Y').to_euler()
            obj.data.color = colour
            obj.data.size = size
            obj.data['studio_v2_base_energy'] = power
            obj.data.energy = power
    scene['studio_v2_light_focus'] = True


def guide_mesh(mesh):
    rings, sides = 8, 16
    radius = .13
    vertices, faces = [(0, 0, radius)], []
    for ring in range(1, rings):
        latitude = math.pi * ring / rings
        for side in range(sides):
            longitude = math.tau * side / sides
            vertices.append((radius * math.sin(latitude) * math.cos(longitude),
                             radius * math.sin(latitude) * math.sin(longitude),
                             radius * math.cos(latitude)))
    vertices.append((0, 0, -radius))
    for side in range(sides):
        nxt = (side + 1) % sides
        faces.append((0, 1 + side, 1 + nxt))
        for ring in range(rings - 2):
            a = 1 + ring * sides
            faces.append((a + side, a + side + sides, a + nxt + sides, a + nxt))
        last = 1 + (rings - 2) * sides
        faces.append((len(vertices) - 1, last + nxt, last + side))
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for face in mesh.polygons:
        face.use_smooth = True


def stage_marker(collection, view, point, location, colour):
    prefix = {'zones': 'Zone', 'lights': 'Light', 'build': 'Build'}[view]
    name = f'{prefix}Marker_{point}'
    shader = material(name, colour)
    node = shader.node_tree.nodes.get('Principled BSDF')
    node.inputs['Emission Color'].default_value = (*colour, 1)
    mesh = bpy.data.meshes.new(name)
    guide_mesh(mesh)
    mesh.materials.append(shader)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.location = location
    obj.hide_render = True
    obj['studio_v2_stage_marker'] = view
    obj['studio_v2_stage_point'] = point
    obj['studio_v2_control_name'] = name
    obj['studio_v2_round_guide'] = True
    return obj


def clean_scene_objects(scene):
    for obj in scene.objects:
        obj.show_name = obj.show_wire = obj.show_all_edges = obj.show_in_front = False
        role = obj.get('studio_v2_role', '')
        if obj.type == 'EMPTY' or (obj.type == 'FONT' and
                (role in ('debug', 'debug_text') or obj.name.lower().startswith('debug'))):
            for layer in scene.view_layers:
                if obj.name in layer.objects:
                    obj.hide_set(True, view_layer=layer)


def ensure_guide_markers(scene, layout):
    if scene.get('studio_v2_presentation'):
        return
    collection = next((item for item in scene.collection.children
                       if item.get('studio_v2_guides')), None)
    if collection is None:
        collection = bpy.data.collections.new('GuideMarkers')
        collection['studio_v2_guides'] = True
        scene.collection.children.link(collection)
    existing = {(obj.get('studio_v2_stage_marker'), obj.get('studio_v2_stage_point')): obj
                for obj in scene.objects if obj.get('studio_v2_stage_marker')}
    controls = {obj['studio_v2_control_point']: obj for obj in scene.objects if obj.get('studio_v2_control_point')}
    for view, names in (('zones', CONTROL_NAMES), ('lights', LIGHT_LOOKS), ('build', BUILD_POINTS)):
        for point in names:
            obj = existing.get((view, point))
            if obj is not None:
                if obj.name not in collection.objects:
                    collection.objects.link(obj)
                if obj.name in scene.collection.objects:
                    scene.collection.objects.unlink(obj)
                if not obj.get('studio_v2_round_guide'):
                    obj.data.clear_geometry()
                    guide_mesh(obj.data)
                    obj['studio_v2_round_guide'] = True
            else:
                if view == 'zones':
                    location, colour = controls[point].location, REGION_COLORS[point]
                elif view == 'lights':
                    location, colour = light_focus(point, layout), LIGHT_LOOKS[point][0]
                else:
                    x, y, _ = build_position(point, layout)
                    location, colour = (x, y, .22), (.37, .79, .66)
                obj = stage_marker(collection, view, point, location, colour)
            obj.hide_select = obj.hide_render = obj.hide_viewport = True
    clean_scene_objects(scene)
    scene['studio_v2_presentation'] = True
    scene['studio_v2_point_view'] = ''
    scene['studio_v2_selected_point'] = ''


def show_stage_points(scene, view, selected, layout):
    ensure_guide_markers(scene, layout)
    if (scene.get('studio_v2_point_view'), scene.get('studio_v2_selected_point')) == (view or '', selected or ''):
        return
    for obj in scene.objects:
        kind = obj.get('studio_v2_stage_marker')
        if not kind:
            continue
        obj.hide_viewport = kind != view
        active = kind == view and obj.get('studio_v2_stage_point') == selected
        obj.scale = (1.35 if active else .7,) * 3
        shader = obj.data.materials[0].node_tree.nodes.get('Principled BSDF')
        shader.inputs['Emission Strength'].default_value = 4 if active else .85
    scene['studio_v2_point_view'] = view or ''
    scene['studio_v2_selected_point'] = selected or ''


def sculpture_geometry(sections):
    """Sweep a closed, broad membrane along each continuous gesture."""
    vertices, faces = [], []
    sides = 10
    strokes = []
    for section in sections:
        if section['start'] or not strokes:
            strokes.append([])
        strokes[-1].append(section)
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        first = len(vertices)
        for index, section in enumerate(stroke):
            point = section['position']
            before = stroke[max(0, index - 1)]['position']
            after = stroke[min(len(stroke) - 1, index + 1)]['position']
            tangent = [b - a for a, b in zip(before, after)]
            length = math.hypot(*tangent)
            tx, ty, tz = (value / length for value in tangent) if length > 1e-6 else (1, 0, 0)
            horizontal = math.hypot(tx, ty)
            sx, sy = (-ty / horizontal, tx / horizontal) if horizontal > 1e-6 else (1, 0)
            up = (-tz * sy, tz * sx, tx * sy - ty * sx)
            softness = .45 + .55 * section['softness']
            for side in range(sides):
                angle = math.tau * side / sides
                across = math.copysign(abs(math.cos(angle)) ** softness, math.cos(angle)) * section['width'] / 2
                rise = math.copysign(abs(math.sin(angle)) ** softness, math.sin(angle)) * (
                    section['height'] + .55 * section['depth']) / 2
                pleat = section['depth'] * math.sin(2 * angle) * .28
                vertices.append((point[0] + sx * (across + section['lean'] * rise) + up[0] * rise + tx * pleat,
                                 point[1] + sy * (across + section['lean'] * rise) + up[1] * rise + ty * pleat,
                                 point[2] + up[2] * rise + tz * pleat))
        for index in range(len(stroke) - 1):
            lower = first + index * sides
            upper = lower + sides
            for side in range(sides):
                following = (side + 1) % sides
                faces.append((lower + side, lower + following, upper + following, upper + side))
        faces.append(tuple(reversed(range(first, first + sides))))
        faces.append(tuple(range(len(vertices) - sides, len(vertices))))
    return vertices, faces


def sculpture_objects(scene):
    return {obj.get('studio_v2_sculpture_id') or f"HandSculpture_{obj['studio_v2_sculpture_slot']}_01": obj
            for obj in scene.objects if obj.get('studio_v2_role') == 'sculpture'}


def update_sculptures(scene, sculptures, layout=None):
    existing = sculpture_objects(scene)
    for identifier, state in sculptures.items():
        if identifier in ('A', 'B'):
            identifier = f'HandSculpture_{identifier}_01'
        match = re.fullmatch(r'HandSculpture_([AB])_[0-9]{2,}', identifier)
        if not match:
            raise ValueError('Invalid sculpture ID.')
        obj = existing.get(identifier)
        if obj is not None and obj.get('studio_v2_sculpture_complete'):
            continue
        if obj is None:
            source = next(obj for obj in scene.objects if obj.get('studio_v2_role') == 'landmark')
            mesh = bpy.data.meshes.new(identifier)
            mesh.materials.append(source.data.materials[0])
            obj = bpy.data.objects.new(identifier, mesh)
            scene.collection.objects.link(obj)
            obj['studio_v2_role'] = 'sculpture'
            obj['studio_v2_sculpture_slot'] = match[1]
            if state.get('build_point'):
                obj.location = build_position(state['build_point'], layout)
        obj['studio_v2_sculpture_id'] = identifier
        sections = state.get('sections', ())
        if obj.get('studio_v2_section_count', 0) != len(sections):
            vertices, faces = sculpture_geometry(sections)
            mesh = obj.data
            mesh.clear_geometry()
            mesh.from_pydata(vertices, [], faces)
            mesh.update()
            for polygon in mesh.polygons:
                polygon.use_smooth = True
            obj['studio_v2_section_count'] = len(sections)
        obj['studio_v2_sculpture_complete'] = state.get('complete', True)

    registered = {f'HandSculpture_{key}_01' if key in ('A', 'B') else key for key in sculptures}
    for identifier, obj in existing.items():
        if identifier not in registered and obj.get('studio_v2_sculpture_complete') is False:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)


def save_scene(scene, destination):
    temporary = destination.with_suffix('.tmp.blend')
    renamed = []
    try:
        # Blender names are global across loaded scenes. The isolated saved scene
        # must still use the canonical names for its own participant objects.
        names = [(obj, identifier) for identifier, obj in sculpture_objects(scene).items()]
        names.extend((obj, obj['studio_v2_control_name']) for obj in scene.objects
                     if obj.get('studio_v2_control_name'))
        for obj, name in names:
            if obj.name == name:
                continue
            incumbent = bpy.data.objects.get(name)
            if incumbent is not None:
                renamed.append((incumbent, incumbent.name))
                incumbent.name = f'Studio v2 temporary {name}'
            renamed.append((obj, obj.name))
            obj.name = name
        bpy.data.libraries.write(str(temporary), {scene}, fake_user=True)
        temporary.replace(destination)
    finally:
        for obj, name in reversed(renamed):
            obj.name = name
        temporary.unlink(missing_ok=True)


def show_scene(scene, lighting=False):
    if (lighting or scene.get('studio_v2_spatial_field')) and scene.render.engine == 'BLENDER_WORKBENCH':
        select_eevee(scene)
    window = bpy.context.window or next(iter(getattr(bpy.context.window_manager, 'windows', ())), None)
    if window is None:
        return
    window.scene = scene
    clean_scene_objects(scene)
    for area in window.screen.areas:
        if area.type == 'VIEW_3D' and area.spaces.active.region_3d is not None:
            view = area.spaces.active
            view.shading.color_type = 'MATERIAL'
            view.shading.show_object_outline = False
            view.overlay.show_overlays = False
            view.overlay.show_extras = False
            view.overlay.show_relationship_lines = False
            view.overlay.show_floor = False
            view.overlay.show_axis_x = view.overlay.show_axis_y = False
            view.overlay.show_cursor = False
            view.overlay.show_wireframes = False
            view.overlay.show_text = False
            view.show_gizmo = False
            if lighting or scene.get('studio_v2_spatial_field'):
                view.shading.type = 'RENDERED'
            view.region_3d.view_perspective = 'CAMERA'


def render_preview(scene, destination):
    temporary = destination.with_name('.preview.png')
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    engine = scene.render.engine
    if not scene.get('studio_v2_spatial_field'):
        scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.color_type = 'MATERIAL'
    scene.render.image_settings.file_format = 'PNG'
    filepath = scene.render.filepath
    scene.render.filepath = str(temporary)
    try:
        if 'FINISHED' not in bpy.ops.render.render(write_still=True, scene=scene.name):
            raise RuntimeError('Blender cancelled the world preview render.')
        temporary.replace(destination)
    finally:
        scene.render.engine = engine
        scene.render.filepath = filepath
        temporary.unlink(missing_ok=True)


def standalone_scene(identifier, folder):
    scene = next((item for item in bpy.data.scenes if item.get('studio_v2_session') == identifier), None)
    if scene is None and (folder / 'world.blend').is_file():
        with bpy.data.libraries.load(str(folder / 'world.blend')) as (source, target):
            target.scenes = source.scenes
        scene = next((item for item in target.scenes if item and
                      item.get('studio_v2_session') == identifier), None)
        if scene is not None:
            # Blender may add suffixes when loading another session's canonical names.
            scene['studio_v2_zone_registry'] = json.dumps({
                zone: [obj.name for obj in scene.objects if obj.get('studio_v2_zone') == zone]
                for zone in CONTROL_NAMES
            })
    return scene


def projected_world_bounds(scene, right, up):
    corners = [obj.matrix_basis @ Vector(corner) for obj in scene.objects
               if obj.get('studio_v2_zone') in CONTROL_NAMES for corner in obj.bound_box]
    horizontal = [point.dot(right) for point in corners]
    vertical = [point.dot(up) for point in corners]
    return min(horizontal), max(horizontal), min(vertical), max(vertical)


def apply_guest_palette(scene):
    if scene.get('studio_v2_cool_palette'):
        return
    for item, shader in world_shaders(scene):
        base = shader.inputs['Base Color']
        original = item.get('studio_v2_sound_base_colour', base.default_value)
        rgb = cool_painting_colour(original[:3])
        base.default_value = (*rgb, original[3])
        item.diffuse_color = (*rgb, item.diffuse_color[3])
        if 'studio_v2_sound_base_colour' in item:
            item['studio_v2_sound_base_colour'] = list(base.default_value)
    if 'studio_v2_sound_colour' in scene:
        apply_sound_colour(scene, scene['studio_v2_sound_colour'])
    scene['studio_v2_cool_palette'] = True


def frame_shared_world(scene, host, guest):
    # Project the actual transformed surfaces onto the fixed camera axes.
    axes = host.camera.rotation_euler.to_matrix()
    right, up = axes @ Vector((1, 0, 0)), axes @ Vector((0, 1, 0))
    left_a, right_a, bottom_a, top_a = projected_world_bounds(host, right, up)
    left_b, right_b, bottom_b, top_b = projected_world_bounds(guest, right, up)
    gap = max(.15, (right_a - left_a) * .045)
    distance = right_a - left_b + gap
    scene['studio_v2_guest_offset'] = tuple(right * distance)

    # Set the shared orthographic framing once, without moving either camera.
    camera = scene.camera
    combined_right = right_b + distance
    bottom, top = min(bottom_a, bottom_b), max(top_a, top_b)
    aspect = scene.render.resolution_x / scene.render.resolution_y
    width = max(host.camera.data.ortho_scale, 1.12 * max(combined_right - left_a, (top - bottom) * aspect))
    camera.data.ortho_scale = width
    camera.data.shift_x = ((left_a + combined_right) / 2 - camera.location.dot(right)) / width
    camera.data.shift_y = ((bottom + top) / 2 - camera.location.dot(up)) / width
    scene['studio_v2_adjacent_worlds'] = True


def create_shared_scene(identifier, host, guest):
    scene = bpy.data.scenes.new(f'Studio v2 Shared {identifier}')
    scene['studio_v2_shared'] = identifier
    scene['studio_v2_spatial_field'] = True
    select_eevee(scene)
    scene.world = host.world
    scene.render.resolution_x = host.render.resolution_x
    scene.render.resolution_y = host.render.resolution_y

    # Keep the viewpoint and camera transform from Stage 4. Frame both fields
    # with a single orthographic lens, set once when the shared view is created.
    camera = host.camera.copy()
    camera.data = host.camera.data.copy()
    scene.collection.objects.link(camera)
    scene.camera = camera
    frame_shared_world(scene, host, guest)

    for slot in ('A', 'B'):
        world = bpy.data.collections.new(f'World_{slot}')
        world['studio_v2_participant'] = slot
        scene.collection.children.link(world)
        for name in ('GuideMarkers', 'Receivers'):
            child = bpy.data.collections.new(name)
            child['studio_v2_world_group'] = name
            world.children.link(child)
    return scene


def sync_shared_scene(scene, host, guest, *, reposition=False):
    worlds = {world['studio_v2_participant']: world for world in scene.collection.children}
    sources = (('B', guest),) if scene.get('studio_v2_host_frozen') else (('A', host), ('B', guest))
    for slot, source in sources:
        world = worlds[slot]
        guides, receivers = (next(child for child in world.children
                                  if child.get('studio_v2_world_group') == name)
                             for name in ('GuideMarkers', 'Receivers'))
        mirrors = {obj.get('studio_v2_shared_source'): obj for obj in world.all_objects}
        for obj in source.objects:
            sculpture = obj.get('studio_v2_sculpture_slot')
            if obj.type not in ('MESH', 'LIGHT') or (sculpture and sculpture != slot):
                continue
            if sculpture and not obj.get('studio_v2_section_count'):
                continue
            guide = obj.get('studio_v2_stage_marker')
            key = obj.name
            mirror = mirrors.get(key)
            if mirror is not None and sculpture and mirror.get('studio_v2_sculpture_complete') and not reposition:
                continue
            if mirror is None:
                mirror = obj.copy()
                mirror['studio_v2_shared_source'] = key
                if obj.type == 'LIGHT':
                    world.objects.link(mirror)
                    # Keep each participant's lamps on their own surfaces.
                    mirror.light_linking.receiver_collection = receivers
                elif guide:
                    guides.objects.link(mirror)
                else:
                    receivers.objects.link(mirror)
            mirror.matrix_basis = obj.matrix_basis
            if sculpture:
                mirror['studio_v2_sculpture_complete'] = obj.get('studio_v2_sculpture_complete', True)
                if obj.get('studio_v2_sculpture_id'):
                    mirror['studio_v2_sculpture_id'] = obj['studio_v2_sculpture_id']
            if slot == 'B':
                mirror.location += Vector(scene['studio_v2_guest_offset'])
            mirror.hide_viewport = obj.hide_viewport or bool(guide and slot == 'A')
            if not guide and obj.type == 'MESH':
                for name, field in (('Surface thickness', 'thickness'), ('Studio ribbon bend', 'angle')):
                    if name in obj.modifiers:
                        setattr(mirror.modifiers[name], field, getattr(obj.modifiers[name], field))
    scene['studio_v2_host_frozen'] = True


def shared_scene(identifier, host, guest):
    scene = next((item for item in bpy.data.scenes if item.get('studio_v2_shared') == identifier), None)
    if scene is None:
        scene = create_shared_scene(identifier, host, guest)
    reposition = not scene.get('studio_v2_adjacent_worlds')
    if reposition:
        frame_shared_world(scene, host, guest)
    sync_shared_scene(scene, host, guest, reposition=reposition)
    return scene


def write_response(status, response):
    temporary = status.with_suffix('.tmp')
    temporary.write_text(json.dumps(response), encoding='utf-8')
    temporary.replace(status)


def install(directory):
    root = Path(directory)
    key = 'studio_v2_world_bridge'
    old = bpy.app.driver_namespace.get(key)
    if old and bpy.app.timers.is_registered(old):
        bpy.app.timers.unregister(old)
    seen = {request.parent.name: request.stat().st_mtime_ns for request in root.glob('*/request.json')}
    shown = {}
    heartbeat = root / 'heartbeat-v16'
    next_heartbeat = 0

    def tick():
        nonlocal next_heartbeat
        now = time.monotonic()
        if now >= next_heartbeat:
            heartbeat.touch()
            next_heartbeat = now + 1
        for request in root.glob('*/request.json'):
            folder = request.parent
            identifier = folder.name
            try:
                if str(UUID(identifier)) != identifier:
                    continue
                revision = request.stat().st_mtime_ns
            except (OSError, ValueError):
                continue
            if seen.get(identifier) == revision:
                continue
            seen[identifier] = revision
            destination = folder / 'world.blend'
            status = folder / 'status.json'
            response = {}
            try:
                payload = json.loads(request.read_text(encoding='utf-8'))
                response['id'] = payload.get('id')
                scene = standalone_scene(identifier, folder)
                created = scene is None
                if created:
                    scene = create_scene(identifier, payload['layout'])
                else:
                    prepare_scene(scene)
                response['zone_targets'] = json.loads(scene['studio_v2_zone_registry'])
                point_view = payload.get('point_view')
                if point_view == 'lights' or payload['lights'] or payload.get('parent'):
                    configure_light_focus(scene, payload['layout'])
                    if payload.get('parent') and not scene.get('studio_v2_guest_accent'):
                        accent = next(obj for obj in scene.objects if obj.get('studio_v2_light_point') == 'Accent')
                        accent.data.color = (.52, .59, 1)
                        scene['studio_v2_guest_accent'] = True
                apply_controls(scene, payload['zones'], payload['lights'])
                if not payload.get('show_guides', False):
                    point_view = None
                show_stage_points(scene, point_view, payload.get('selected_point') if point_view else None,
                                  payload['layout'])
                colour = payload.get('sound_colour')
                if colour is not None and scene.get('studio_v2_sound_colour') != colour:
                    apply_sound_colour(scene, colour)
                if payload.get('parent'):
                    apply_guest_palette(scene)
                if payload.get('hand_sculptures') or payload.get('sculpting_view'):
                    update_sculptures(scene, payload['hand_sculptures'], payload['layout'])
                preview = folder / ('completed.png' if payload.get('snapshot') else 'preview.png')
                if payload.get('preview'):
                    render_preview(scene, preview)
                if created or payload['save']:
                    save_scene(scene, destination)
                display = scene
                parent = payload.get('parent')
                if parent:
                    if str(UUID(parent)) != parent:
                        raise ValueError('Invalid Body A session.')
                    host = standalone_scene(parent, root / parent)
                    if host is None:
                        raise ValueError('Body A’s saved world could not be loaded.')
                    display = shared_scene(parent, host, scene)
                if payload.get('shared'):
                    if not parent:
                        raise ValueError('Body B is required to save a shared scene.')
                    destination = root / parent / 'shared' / 'world.blend'
                    expected = {key for source, slot in ((host, 'A'), (scene, 'B'))
                                for key in sculpture_objects(source) if key.startswith(f'HandSculpture_{slot}_')}
                    if not any(key.startswith('HandSculpture_B_') for key in expected) or not expected <= sculpture_objects(display).keys():
                        raise ValueError('The shared scene is missing saved sculptures.')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    save_scene(display, destination)
                show_token = payload['show']
                if show_token and shown.get(identifier) != show_token:
                    show_scene(display, lighting=payload.get('lighting_view', False))
                    shown[identifier] = show_token
                response.update(saved=destination.exists(), preview=preview.exists())
            except Exception as error:
                response['error'] = str(error) or type(error).__name__
            write_response(status, response)

        return .05

    bpy.app.driver_namespace[key] = tick
    bpy.app.timers.register(tick, first_interval=.1)
