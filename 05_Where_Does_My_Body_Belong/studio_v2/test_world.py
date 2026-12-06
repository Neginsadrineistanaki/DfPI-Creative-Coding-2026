import json
import math
import runpy
import tempfile
import unittest
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import numpy as np
from PIL import Image

from studio_v2.session import Stage
from studio_v2.world import BRIDGE_SCRIPT, WorldBridge, painting_layout


class Mesh(dict):
    type = 'MESH'

    def __init__(self, name, location):
        super().__init__()
        self.name = name
        self.location = location
        self.rotation_euler = (0, 0, 0)
        self.scale = (1, 1, 1)


class WorldTests(unittest.TestCase):
    def test_volumetric_mesh_grows_once_per_capture_and_completed_forms_are_fixed(self):
        bpy = Mock()
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        landmark = Mesh('Folded Crest', (0, 0, 0))
        landmark['studio_v2_role'] = 'landmark'
        shader = object()
        landmark.data = SimpleNamespace(materials=[shader])
        objects = [landmark]
        scene = SimpleNamespace(objects=objects, collection=SimpleNamespace(objects=SimpleNamespace(link=objects.append)))
        bpy.data.meshes.new.side_effect = lambda _: Mock(materials=[], polygons=[])
        def make_object(name, data):
            item = Mesh(name, (0, 0, 0))
            item.data = data
            return item
        bpy.data.objects.new.side_effect = make_object
        sample = {'position': [0, 0, 1.2], 'width': 1.5, 'height': .7,
                  'depth': .45, 'softness': .6, 'lean': .15, 'start': True}
        second = {**sample, 'position': [.5, .25, 1.7], 'start': False}
        third = {**second, 'position': [1, .45, 2.0]}
        sections = [sample, second]
        vertices, faces = blender['sculpture_geometry'](sections)
        self.assertEqual(len(vertices), 20)
        self.assertEqual(len(faces), 12)
        edges = {}
        for face in faces:
            for a, b in zip(face, (*face[1:], face[0])):
                edge = tuple(sorted((a, b)))
                edges[edge] = edges.get(edge, 0) + 1
        self.assertEqual(set(edges.values()), {2})
        update = blender['update_sculptures']
        layout = {'width': 8, 'depth': 6}
        first, second, guest = 'HandSculpture_A_01', 'HandSculpture_A_02', 'HandSculpture_B_01'
        build_a = {'sections': [], 'build_point': 'FRONT LEFT', 'complete': False}
        update(scene, {first: build_a}, layout)
        sculpture = objects[-1]
        start_transform = sculpture.location, sculpture.rotation_euler, sculpture.scale
        mesh = sculpture.data
        self.assertEqual(sculpture.name, first)
        self.assertEqual(mesh.materials, [shader])
        mesh.from_pydata.assert_not_called()
        for captured in (sections, [*sections, third]):
            build_a['sections'] = captured
            update(scene, {first: build_a}, layout)
            self.assertIs(objects[-1], sculpture)
        bpy.data.objects.new.assert_called_once()
        self.assertEqual(mesh.from_pydata.call_count, 2)
        self.assertEqual(len(mesh.from_pydata.call_args.args[0]), 30)
        build_a['complete'] = True
        update(scene, {first: build_a}, layout)
        update(scene, {first: {**build_a, 'build_point': 'CENTRE', 'sections': sections},
                       second: {'sections': sections, 'build_point': 'BACK RIGHT', 'complete': True},
                       guest: {'sections': sections, 'build_point': 'BACK LEFT', 'complete': True}}, layout)
        self.assertEqual([obj.name for obj in objects], ['Folded Crest', first, second, guest])
        self.assertEqual((sculpture.location, sculpture.rotation_euler, sculpture.scale), start_transform)
        self.assertEqual(sculpture.location, blender['build_position']('FRONT LEFT', layout))
        self.assertEqual(objects[-2].location, blender['build_position']('BACK RIGHT', layout))
        self.assertEqual(mesh.from_pydata.call_count, 2)

    def test_world_builds_painting_geometry_without_a_movement_curve(self):
        bpy = MagicMock()
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=MagicMock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        layout = {
            'width': 8, 'depth': 6, 'density': .75, 'palette': [[.6, .3, .2]] * 5,
            'figure_anchor': [.25, .75],
        }
        bpy.data.objects.new.side_effect = lambda name, data: MagicMock(name=name, data=data)
        identifier = str(uuid4())
        with patch.dict(blender['create_scene'].__globals__, {'prepare_scene': Mock()}):
            scene = blender['create_scene'](identifier, layout)
        scene.__setitem__.assert_any_call('studio_v2_session', identifier)
        scene.__setitem__.assert_any_call('studio_v2_spatial_field', True)
        names = [call.args[0] for call in bpy.data.meshes.new.call_args_list]
        self.assertEqual(sum(name.startswith('Painting Ground') for name in names), 1)
        self.assertEqual(sum(name.startswith('Pigment Fold') for name in names), 3)
        self.assertEqual(sum(name.startswith('Veil') for name in names), 3)
        self.assertEqual(names.count('Folded Crest'), 1)
        self.assertEqual(len(names), 8)
        self.assertEqual(bpy.data.meshes.new.return_value.from_pydata.call_count, 8)
        self.assertEqual(scene.render.engine, 'BLENDER_EEVEE')
        bpy.data.curves.new.assert_not_called()

    def test_three_light_markers_glow_and_each_lamp_updates_independently(self):
        class Scene(dict):
            pass

        class Lamp(dict):
            pass

        bpy = MagicMock()
        bpy.data.materials.new.side_effect = lambda _: MagicMock()
        bpy.data.meshes.new.side_effect = lambda _: Mock(materials=[], polygons=[])

        def make_marker(name, mesh):
            marker = Mesh(name, (0, 0, 0))
            marker.data = mesh
            return marker

        bpy.data.objects.new.side_effect = make_marker
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=MagicMock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        scene = Scene()
        layout = {'width': 8, 'depth': 6}
        targets = {}
        scene.objects = []
        for zone in blender['CONTROL_NAMES']:
            target = Mesh(zone, (0, 0, 0))
            target['studio_v2_zone'] = zone
            scene.objects.append(target)
            targets[zone] = [zone]
        scene['studio_v2_zone_registry'] = json.dumps(targets)
        class Collection(dict):
            pass

        class Objects(dict):
            def link(self, obj):
                self[obj.name] = obj
                scene.objects.append(obj)

        class Children(list):
            link = list.append

        collection = Collection()
        collection.objects = Objects()
        bpy.data.collections.new.return_value = collection
        scene.collection = SimpleNamespace(objects={}, children=Children())
        scene.view_layers = []
        for zone, name in blender['CONTROL_NAMES'].items():
            control = Mesh(name, (0, 0, 0))
            control.type = 'EMPTY'
            control['studio_v2_control_point'] = zone
            scene.objects.append(control)

        lamps = {}
        for point in ('Key', 'Fill', 'Accent'):
            lamp = Mesh(f'LightPoint_{point}', (0, 0, 0))
            lamp.type = 'LIGHT'
            lamp['studio_v2_light_point'] = point
            lamp.data = Lamp()
            lamps[point] = lamp
            scene.objects.append(lamp)
        blender['configure_light_focus'](scene, layout)
        self.assertEqual(len({tuple(lamp.location) for lamp in lamps.values()}), 3)
        self.assertEqual(len({blender['light_focus'](point, layout) for point in lamps}), 3)
        self.assertEqual(len({tuple(lamp.data.color) for lamp in lamps.values()}), 3)

        for selected in lamps:
            before = {point: lamp.data.energy for point, lamp in lamps.items()}
            blender['apply_controls'](scene, {}, {selected: 2.5})
            for point, lamp in lamps.items():
                expected = lamp.data['studio_v2_base_energy'] * 2.5 if point == selected else before[point]
                self.assertEqual(lamp.data.energy, expected)
            blender['show_stage_points'](scene, 'lights', selected, layout)
            markers = {obj.name: obj for obj in scene.objects if obj.get('studio_v2_stage_marker') == 'lights'}
            self.assertEqual(set(markers), {f'LightMarker_{point}' for point in lamps})
            for point in lamps:
                marker = markers[f'LightMarker_{point}']
                self.assertFalse(marker.hide_viewport)
                self.assertTrue(marker.hide_render and marker.hide_select)
                self.assertFalse(marker.show_name)
                self.assertEqual(marker.scale, (1.35 if point == selected else .7,) * 3)
        bpy.data.collections.new.assert_called_once_with('GuideMarkers')
        self.assertEqual(bpy.data.objects.new.call_count, 12)
        blender['show_stage_points'](scene, 'build', 'CENTRE', layout)
        build_markers = [obj for obj in scene.objects if obj.get('studio_v2_stage_marker') == 'build']
        self.assertEqual(len(build_markers), 5)
        self.assertEqual(len({tuple(obj.location) for obj in build_markers}), 5)
        self.assertTrue(all(obj.hide_viewport for obj in markers.values()))
        for selected in ('CENTRE', 'BACK LEFT', 'FRONT RIGHT'):
            blender['show_stage_points'](scene, 'build', selected, layout)
            self.assertEqual([obj['studio_v2_stage_point'] for obj in build_markers if obj.scale[0] > 1],
                             [selected])
            self.assertEqual([obj['studio_v2_stage_point'] for obj in build_markers
                              if obj.data.materials[0].node_tree.nodes.get(
                                  'Principled BSDF').inputs['Emission Strength'].default_value == 4],
                             [selected])

        blender['show_stage_points'](scene, 'zones', 'CREST', layout)
        self.assertEqual(len(collection.objects), 12)
        self.assertEqual(sum(not obj.hide_viewport for obj in collection.objects.values()), 4)
        self.assertTrue(all(obj.type == 'MESH' for obj in collection.objects.values()))
        blender['show_stage_points'](scene, None, None, layout)
        self.assertTrue(all(obj.hide_viewport for obj in collection.objects.values()))
        bpy.data.collections.new.assert_called_once_with('GuideMarkers')
        self.assertEqual(bpy.data.objects.new.call_count, 12)

    def test_viewport_hides_debug_overlays_without_disabling_cameras_or_lights(self):
        class Scene(dict):
            pass

        camera = Mesh('Painting Camera.002', (0, -9, 7))
        lamp = Mesh('LightPoint_Key.001', (1, 0, 7))
        debug = Mesh('Debug coordinates', (0, 0, 0))
        debug_point = Mesh('ControlPoint_FIELD', (0, 0, 0))
        camera.type, lamp.type, debug.type, debug_point.type = 'CAMERA', 'LIGHT', 'FONT', 'EMPTY'
        for obj in (camera, lamp, debug, debug_point):
            obj.show_name = obj.show_in_front = obj.show_wire = True
            obj.hide_render = obj.hide_viewport = False
            obj.hide_set = Mock()
        scene = Scene()
        scene.objects = [camera, lamp, debug, debug_point]
        layer = SimpleNamespace(objects=[obj.name for obj in scene.objects])
        scene.view_layers = [layer]
        view = SimpleNamespace(region_3d=SimpleNamespace(), shading=SimpleNamespace(), overlay=SimpleNamespace())
        window = SimpleNamespace(screen=SimpleNamespace(
            areas=[SimpleNamespace(type='VIEW_3D', spaces=SimpleNamespace(active=view))]))
        bpy = SimpleNamespace(context=SimpleNamespace(window=window))
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        blender['show_scene'](scene)
        self.assertIs(window.scene, scene)
        self.assertTrue(all(not value for value in vars(view.overlay).values()))
        self.assertFalse(view.show_gizmo)
        for obj in scene.objects:
            self.assertFalse(obj.show_name or obj.show_wire or obj.show_in_front)
        self.assertEqual(camera.name, 'Painting Camera.002')
        self.assertEqual(lamp.name, 'LightPoint_Key.001')
        for obj in (camera, lamp):
            self.assertFalse(obj.hide_render or obj.hide_viewport)
            obj.hide_set.assert_not_called()
        for obj in (debug, debug_point):
            obj.hide_set.assert_called_once_with(True, view_layer=layer)

    def test_veil_material_has_renderable_alpha(self):
        bpy = MagicMock()
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        shader = blender['material']('Veil', (.2, .4, .6), opacity=.52)
        inputs = shader.node_tree.nodes.get.return_value.inputs
        self.assertEqual(inputs['Alpha'].default_value, .52)
        self.assertEqual(shader.surface_render_method, 'DITHERED')

    def test_field_keeps_a_central_void_and_varies_curvature_height_and_thickness(self):
        with patch.dict('sys.modules', {'bpy': Mock(), 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        layout = {'width': 8, 'depth': 6, 'density': .6, 'negative_space': .7,
                  'direction': .3, 'direction_strength': .8, 'figure_anchor': [.25, .3]}
        ground, pieces, landmark = blender['field_geometry'](layout)
        vertices, faces = ground
        self.assertEqual(vertices[0], (0, 0, 0))
        self.assertEqual(sum(0 in face for face in faces), 64)
        self.assertEqual(len(pieces), 6)
        self.assertEqual(sum(.4 < piece['opacity'] < .8 for piece in pieces), 3)
        self.assertGreater(len({round(piece['thickness'], 2) for piece in pieces}), 1)
        self.assertGreater(len({round(max(v[2] for v in piece['vertices']), 2) for piece in pieces}), 4)
        for piece in [*pieces, landmark]:
            self.assertGreater(len(piece['vertices']), 100)
            self.assertTrue(piece['faces'])
            cosine, sine = math.cos(piece['yaw']), math.sin(piece['yaw'])
            x, y, _ = piece['position']
            for a, b, _ in piece['vertices']:
                px = x + a * cosine - b * sine
                py = y + a * sine + b * cosine
                self.assertGreater(math.hypot(px / 8, py / 6), .14)
        self.assertGreater(len(landmark['vertices']), len(pieces[0]['vertices']))
        moved_crest = blender['field_geometry']({**layout, 'figure_anchor': [.8, .3]})[2]
        self.assertNotEqual(landmark['position'], moved_crest['position'])
        narrower = blender['field_geometry']({**layout, 'negative_space': .2})[1]
        self.assertGreater(math.hypot(*pieces[0]['position'][:2]), math.hypot(*narrower[0]['position'][:2]))

    def test_palette_composition_and_density_follow_the_painting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'painting.png'
            rgb = np.zeros((60, 120, 3), dtype=np.uint8)
            rgb[:, :] = (180, 30, 20)
            Image.fromarray(rgb).save(path)
            flat = painting_layout(path)

            y, x = np.indices((20, 40))
            rgb[:20, :40] = ((x + y) % 2 * 255)[..., None]
            Image.fromarray(rgb).save(path)
            textured = painting_layout(path)

        self.assertEqual(flat['palette'][0], [180 / 255, 30 / 255, 20 / 255])
        self.assertGreater(flat['width'], flat['depth'])
        self.assertGreater(textured['density'], flat['density'])
        self.assertLess(textured['negative_space'], flat['negative_space'])
        self.assertLess(textured['contrast_anchor'][0], .4)
        self.assertLess(textured['contrast_anchor'][1], .4)

    def test_dominant_lines_follow_edge_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'lines.png'
            stripes = np.repeat(((np.arange(60) // 8) % 2 * 255).astype(np.uint8)[None, :], 60, axis=0)
            Image.fromarray(stripes).save(path)
            vertical = painting_layout(path)
            Image.fromarray(stripes.T).save(path)
            horizontal = painting_layout(path)
        self.assertGreater(vertical['direction_strength'], .9)
        self.assertAlmostEqual(abs(math.sin(vertical['direction'])), 1)
        self.assertAlmostEqual(abs(math.cos(horizontal['direction'])), 1)

    def test_shared_composition_keeps_both_sculptures_and_reuses_objects_on_updates(self):
        class Links(list):
            link = list.append

        class Collection(dict):
            def __init__(self, name):
                super().__init__()
                self.name, self.objects, self.children = name, Links(), Links()

            @property
            def all_objects(self):
                return [*self.objects, *(obj for child in self.children for obj in child.all_objects)]

        class Scene(dict):
            __hash__ = object.__hash__

            def __init__(self, name):
                super().__init__()
                self.collection = Collection(name)
                self.render = SimpleNamespace(resolution_x=640, resolution_y=480)

            @property
            def objects(self):
                return self.collection.all_objects

        class Object(Mesh):
            def __init__(self, name, position):
                super().__init__(name, np.array(position, dtype=float))
                self.matrix_basis = self.location
                self.hide_viewport = False
                self.data = SimpleNamespace()
                self.light_linking = SimpleNamespace(receiver_collection=None)
                self.modifiers = {}

            def copy(self):
                duplicate = Object(self.name + '.001', self.location)
                duplicate.update(self)
                duplicate.type = self.type
                duplicate.data = self.data
                duplicate.modifiers = {name: copy(item) for name, item in self.modifiers.items()}
                return duplicate

        class Vector(np.ndarray):
            def __new__(cls, values):
                return np.array(values, dtype=float).view(cls)

            @property
            def length(self):
                return np.linalg.norm(self)

        def serialize(path, scenes, *, fake_user):
            self.assertTrue(fake_user)
            scene, = scenes
            Path(path).write_text(json.dumps({
                world.name: sorted(obj.name for obj in world.all_objects)
                for world in scene.collection.children
            }))

        bpy = SimpleNamespace(data=SimpleNamespace(
            collections=SimpleNamespace(new=Collection),
            scenes=SimpleNamespace(new=Scene),
            objects={},
            libraries=SimpleNamespace(write=serialize),
        ))
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Vector)}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))

        def participant(slot, colour):
            scene = Scene(slot)
            scene.world = object()
            camera = Object('Camera', (6, -9, 7))
            camera.type = 'CAMERA'
            camera.data = SimpleNamespace(ortho_scale=12, shift_x=0)
            camera.data.copy = lambda: copy(camera.data)
            camera.rotation_euler = SimpleNamespace(to_matrix=lambda: np.eye(3))
            scene.camera = camera
            crest = Object('Crest', (1, 0, 0))
            crest.data.palette = colour
            crest['studio_v2_zone'] = 'CREST'
            crest.matrix_basis = np.eye(3)
            width = 3 if slot == 'A' else 2
            crest.bound_box = [(-width, -1, 0), (width, 1, 1)]
            crest.modifiers['Surface thickness'] = SimpleNamespace(thickness=.1)
            sculptures = []
            for index in range(1, 3):
                name = f'HandSculpture_{slot}_{index:02d}'
                sculpture = Object(name, (index, 1, 0))
                sculpture.update(studio_v2_role='sculpture', studio_v2_sculpture_slot=slot,
                                 studio_v2_sculpture_id=name, studio_v2_section_count=3,
                                 studio_v2_sculpture_complete=True)
                sculptures.append(sculpture)
            guide = Object('Build guide', (0, 0, 0))
            guide['studio_v2_stage_marker'] = 'build'
            light = Object('Accent', (0, 0, 3))
            light.type = 'LIGHT'
            light.data.energy = 10
            for obj in (camera, crest, *sculptures, guide, light):
                scene.collection.objects.link(obj)
            return scene, crest, light

        host, host_crest, host_light = participant('A', 'amber')
        guest, guest_crest, guest_light = participant('B', 'violet')
        scene = blender['create_shared_scene']('session', host, guest)
        blender['sync_shared_scene'](scene, host, guest)
        world_a, world_b = scene.collection.children
        crest_a = next(obj for obj in world_a.all_objects if obj.name.startswith('Crest'))
        crest_b = next(obj for obj in world_b.all_objects if obj.name.startswith('Crest'))
        self.assertIs(crest_a.data, host_crest.data)
        self.assertIs(crest_b.data, guest_crest.data)
        self.assertNotEqual(crest_a.data.palette, crest_b.data.palette)
        self.assertIsNot(world_a.objects[0].light_linking.receiver_collection,
                         world_b.objects[0].light_linking.receiver_collection)
        self.assertIs(world_a.objects[0].data, host_light.data)
        self.assertIs(world_b.objects[0].data, guest_light.data)
        np.testing.assert_array_equal(scene.camera.location, host.camera.location)
        self.assertEqual(host.camera.data.ortho_scale, 12)

        gap = scene['studio_v2_guest_offset'][0] - 2 - 3
        self.assertAlmostEqual(gap, .27)
        self.assertEqual(scene['studio_v2_guest_offset'][1:], (0, 0))
        camera_shift = scene.camera.location[0] + scene.camera.data.shift_x * scene.camera.data.ortho_scale
        half_frame = scene.camera.data.ortho_scale / 2
        self.assertLessEqual(camera_shift - half_frame, -3)
        self.assertGreaterEqual(camera_shift + half_frame, 2 + scene['studio_v2_guest_offset'][0])

        fixed_objects = tuple(map(id, scene.objects))
        frozen_a_matrix = crest_a.matrix_basis.copy()
        guest_crest.matrix_basis = np.array((2, 0, 1))
        guest_crest.modifiers['Surface thickness'].thickness = .4
        guest_light.data.energy = 28
        blender['sync_shared_scene'](scene, host, guest)
        np.testing.assert_array_equal(crest_a.matrix_basis, frozen_a_matrix)
        self.assertEqual(crest_a.modifiers['Surface thickness'].thickness, .1)
        self.assertEqual(crest_b.modifiers['Surface thickness'].thickness, .4)
        self.assertEqual(world_a.objects[0].data.energy, 10)
        self.assertEqual(world_b.objects[0].data.energy, 28)
        host_crest.modifiers['Surface thickness'].thickness = .8
        blender['sync_shared_scene'](scene, host, guest)
        self.assertEqual(crest_b.modifiers['Surface thickness'].thickness, .4)
        self.assertEqual(tuple(map(id, scene.objects)), fixed_objects)

        with tempfile.TemporaryDirectory() as directory:
            world = Path(directory) / 'world.blend'
            blender['save_scene'](scene, world)
            saved = json.loads(world.read_text())
        self.assertEqual(set(saved), {'World_A', 'World_B'})
        for slot in ('A', 'B'):
            names = set(saved[f'World_{slot}'])
            self.assertTrue({f'HandSculpture_{slot}_01', f'HandSculpture_{slot}_02'} <= names)

    def test_mailbox_creates_separate_worlds_and_coalesces_control_updates(self):
        timer = Mock()
        bpy = SimpleNamespace(app=SimpleNamespace(timers=timer, driver_namespace={}),
                              data=SimpleNamespace(scenes=[]))
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        namespace = blender['install'].__globals__

        class Scene(dict):
            pass

        def create(identifier, layout):
            scene = Scene(studio_v2_session=identifier, layout=layout,
                          studio_v2_zone_registry=json.dumps({'CREST': ['Folded Crest']}))
            bpy.data.scenes.append(scene)
            return scene

        def save(scene, path):
            path.write_text(scene['studio_v2_session'], encoding='utf-8')

        def render(scene, path):
            Image.new('RGB', (4, 3), 'red').save(path)

        with tempfile.TemporaryDirectory() as directory, patch.dict(namespace, {
            'create_scene': Mock(side_effect=create), 'save_scene': Mock(side_effect=save),
            'render_preview': Mock(side_effect=render), 'prepare_scene': Mock(),
            'apply_controls': Mock(), 'show_scene': Mock(),
            'configure_light_focus': Mock(), 'show_stage_points': Mock(),
            'update_sculptures': Mock(side_effect=lambda scene, sculptures, layout: scene.update(sculptures=sculptures)),
        }):
            bridge = WorldBridge(directory)
            blender['install'](directory)
            tick = timer.register.call_args.args[0]
            first = SimpleNamespace(session_id=str(uuid4()), world_layout={'palette': ['red'], 'width': 8},
                                    zone_deformations={}, light_openness={}, sound_colour_intensity=None, hand_sculptures={}, active_zone='CREST', current_stage=Stage.WALK, parent_session_id=None)
            second = SimpleNamespace(session_id=str(uuid4()), world_layout={'palette': ['blue'], 'width': 8},
                                     zone_deformations={}, light_openness={}, sound_colour_intensity=None, hand_sculptures={}, active_zone='CREST', current_stage=Stage.WALK, parent_session_id=None)
            request = bridge.publish(first, show=True, save=True, preview=True)
            bridge.publish(second, show=True, save=True, preview=True)
            tick()
            self.assertTrue(bridge.connected())
            world, image = bridge.wait_for_save(first, request, preview=True, timeout=1)
            self.assertEqual(Path(world).name, 'world.blend')
            self.assertEqual(Path(image).name, 'preview.png')
            self.assertEqual(bridge.region_targets(first)['CREST'], ['Folded Crest'])
            for session in (first, second):
                self.assertEqual((Path(directory) / session.session_id / 'world.blend').read_text(),
                                 session.session_id)
            self.assertEqual(namespace['create_scene'].call_count, 2)
            self.assertEqual(namespace['save_scene'].call_count, 2)
            self.assertEqual(namespace['render_preview'].call_count, 2)
            first.zone_deformations = {'CREST': {**namespace['NEUTRAL'], 'scale': 1.15}}
            bridge.publish(first)
            first.zone_deformations['CREST']['scale'] = 1.3
            bridge.publish(first)
            namespace['apply_controls'].reset_mock()
            tick()
            first_scene = next(scene for scene in bpy.data.scenes if scene['studio_v2_session'] == first.session_id)
            namespace['apply_controls'].assert_called_once_with(first_scene, first.zone_deformations, {})
            tick()
            self.assertEqual(namespace['apply_controls'].call_count, 1)
            self.assertEqual(namespace['create_scene'].call_count, 2)
            self.assertEqual(namespace['save_scene'].call_count, 2)
            self.assertEqual(namespace['render_preview'].call_count, 2)
            self.assertEqual(namespace['show_scene'].call_count, 2)
            request = bridge.publish(first, save=True)
            tick()
            self.assertEqual(namespace['save_scene'].call_count, 3)
            self.assertEqual(namespace['apply_controls'].call_args.args[1], first.zone_deformations)
            status = Path(directory) / first.session_id / 'status.json'
            self.assertTrue(json.loads(status.read_text())['saved'])
            self.assertEqual(bridge.wait_for_save(first, request, timeout=1), (world, None))
            first.current_stage = Stage.LIGHT
            first.selected_light = 'Fill'
            first.light_openness = {'Fill': .5}
            bridge.publish(first, show=True)
            tick()
            self.assertAlmostEqual(namespace['apply_controls'].call_args.args[2]['Fill'], 1.375)
            self.assertEqual(namespace['apply_controls'].call_args.args[1], first.zone_deformations)
            self.assertEqual(namespace['show_scene'].call_args.kwargs, {'lighting': True})
            self.assertEqual(namespace['save_scene'].call_count, 3)
            first.current_stage = Stage.SHARED_SPACE
            first.hand_sculptures = {'A': {'centre': [.2, .5]}, 'B': {'centre': [.7, .5]}}
            request = bridge.publish(first, save=True)
            tick()
            saved_scene = namespace['save_scene'].call_args.args[0]
            self.assertEqual(saved_scene['sculptures'], first.hand_sculptures)
            self.assertEqual(bridge.wait_for_save(first, request, timeout=1), (world, None))
            with patch.dict(namespace, {'render_preview': Mock(side_effect=RuntimeError('Render device unavailable'))}):
                request = bridge.publish(first, save=True, preview=True)
                tick()
            with self.assertRaisesRegex(RuntimeError, 'Render device unavailable'):
                bridge.wait_for_save(first, request, preview=True, timeout=1)


            second.parent_session_id = first.session_id
            second.current_stage = Stage.INVITE
            second.hand_sculptures = {'B': {'centre': [.7, .5]}}
            first.hand_sculptures.pop('B')
            first_scene['sculptures'] = first.hand_sculptures
            second_scene = next(scene for scene in bpy.data.scenes if scene['studio_v2_session'] == second.session_id)
            display = Scene(studio_v2_session='shared', sculptures={**first.hand_sculptures, **second.hand_sculptures})
            second_scene['studio_v2_guest_accent'] = True
            second_scene['studio_v2_cool_palette'] = True
            with patch.dict(namespace, {'shared_scene': Mock(return_value=display),
                                        'sculpture_objects': lambda value: {
                                            f'HandSculpture_{slot}_01': form
                                            for slot, form in value['sculptures'].items()}}):
                request = bridge.publish(second, shared=True, show=True)
                tick()
                combined = Path(bridge.wait_for_save(second, request, shared=True, timeout=1)[0])
                namespace['shared_scene'].assert_called_once_with(first.session_id, first_scene, second_scene)
            self.assertEqual(combined, bridge.directory / first.session_id / 'shared' / 'world.blend')
            self.assertEqual(combined.read_text(), 'shared')
            self.assertEqual(Path(world).read_text(), first.session_id)

    def test_guest_palette_recolours_only_guest_materials_and_sculptures_inherit_it(self):
        bpy = Mock()
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))

        class Pigment(dict):
            __hash__ = object.__hash__

            def __init__(self, rgb):
                super().__init__()
                self['test_material'] = True
                self.use_nodes = True
                self.diffuse_color = (*rgb, 1)
                self.node = SimpleNamespace(inputs={'Base Color': SimpleNamespace(default_value=(*rgb, 1))})
                self.node_tree = SimpleNamespace(nodes={'Principled BSDF': self.node})

        class Scene(dict):
            def __init__(self, rgb):
                super().__init__()
                self.crest = Mesh('Crest', (0, 0, 0))
                self.crest.update(studio_v2_role='landmark', studio_v2_base_location=(0, 0, 0))
                self.pigment = Pigment(rgb)
                self.crest.data = SimpleNamespace(materials=[self.pigment])
                self.objects = [self.crest]
                self.collection = SimpleNamespace(objects=SimpleNamespace(link=self.objects.append))

        rgb = (.74, .37, .19)
        host, guest = Scene(rgb), Scene(rgb)
        blender['apply_guest_palette'](guest)
        cool = guest.pigment.node.inputs['Base Color'].default_value
        self.assertGreater(cool[2], cool[0] + .18)
        self.assertEqual(host.pigment.node.inputs['Base Color'].default_value, (*rgb, 1))
        self.assertEqual(guest.pigment.diffuse_color, cool)
        blender['apply_guest_palette'](guest)
        self.assertEqual(guest.pigment.diffuse_color, cool)
        bpy.data.meshes.new.side_effect = lambda _: Mock(materials=[])
        def make_object(name, mesh):
            obj = Mesh(name, (0, 0, 0))
            obj.data = mesh
            return obj
        bpy.data.objects.new.side_effect = make_object
        blender['update_sculptures'](guest, {'HandSculpture_B_01': {'sections': [], 'complete': False}})
        self.assertEqual(guest.objects[-1].data.materials, [guest.pigment])
        self.assertIsNot(guest.objects[-1].data.materials[0], host.pigment)

    def test_mcp_connection_failure_surfaces_the_actual_error(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch('studio_v2.world.send_mcp', side_effect=ConnectionRefusedError('Port refused')):
            with self.assertRaisesRegex(ConnectionError, 'Port refused'):
                WorldBridge(directory).connect()

    def test_sound_interpolates_original_colours_and_preserves_hand_light_and_veil_alpha(self):
        bpy = Mock()
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=Mock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))

        class Properties(dict):
            __hash__ = object.__hash__

        rgb = (.24, .42, .64)
        shader = SimpleNamespace(inputs={
            'Base Color': SimpleNamespace(default_value=(*rgb, 1)),
            'Emission Color': SimpleNamespace(default_value=(*rgb, 1)),
            'Emission Strength': SimpleNamespace(default_value=.12),
        })
        material = Properties(name='Veil')
        material.use_nodes = True
        material.diffuse_color = (*rgb, .52)
        material.node_tree = SimpleNamespace(nodes={'Principled BSDF': shader})
        mesh = Mesh('Veil', (0, 0, 0))
        mesh['studio_v2_base_location'] = (0, 0, 0)
        mesh.data = SimpleNamespace(materials=[material])
        scene = Properties(studio_v2_light_intensity=1.375)
        lamp = SimpleNamespace(type='LIGHT', data=SimpleNamespace(energy=100))
        scene.objects = [mesh, lamp]
        apply = blender['apply_sound_colour']
        apply(scene, 0)
        quiet = shader.inputs['Base Color'].default_value[:3]
        self.assertLess(max(quiet) - min(quiet), max(rgb) - min(rgb))
        self.assertAlmostEqual(shader.inputs['Emission Strength'].default_value, .12)
        apply(scene, 1)
        loud = shader.inputs['Base Color'].default_value[:3]
        self.assertGreater(max(loud) - min(loud), max(rgb) - min(rgb))
        self.assertAlmostEqual(shader.inputs['Emission Strength'].default_value, .28)
        apply(scene, .34)
        np.testing.assert_allclose(shader.inputs['Base Color'].default_value[:3], rgb)
        self.assertEqual(material.diffuse_color[3], .52)
        self.assertEqual(lamp.data.energy, 100)
        self.assertEqual(mesh.location, (0, 0, 0))

    def test_persistent_scene_points_apply_only_changed_controls_and_remove_old_path(self):
        class Scene(dict):
            pass

        class Lamp(dict):
            pass

        def make_object(name, data):
            obj = Mesh(name, (0, 0, 0))
            obj.type = 'EMPTY' if data is None else 'LIGHT'
            obj.data = data
            return obj

        class Modifiers(dict):
            def new(self, name, kind):
                self[name] = SimpleNamespace(type=kind)
                return self[name]

        def surface(name, role, location):
            obj = Mesh(name, location)
            obj['studio_v2_role'] = role
            obj.modifiers = Modifiers({'Surface thickness': SimpleNamespace(thickness=.1)})
            return obj

        bpy = Mock()
        bpy.data.objects.new.side_effect = make_object
        bpy.data.lights.new.side_effect = lambda *_: Lamp()
        with patch.dict('sys.modules', {'bpy': bpy, 'mathutils': SimpleNamespace(Vector=MagicMock())}):
            blender = runpy.run_path(str(BRIDGE_SCRIPT))
        left = surface('Pigment Fold 5', 'ribbon', (-2, 0, .5))
        right = surface('Veil 2', 'membrane', (2, 0, .5))
        crest = surface('Folded Crest', 'landmark', (1, 2, .5))
        opening = surface('Pigment Fold 1', 'ribbon', (2, -1, .5))
        ground = surface('Painting Ground', 'ground', (0, 0, -.09))
        camera = Mesh('Painting Camera', (0, -9, 7))
        camera.type = 'CAMERA'
        curve = Mesh('BodyPath', (0, 0, 0))
        curve['studio_v2_role'] = 'body_path'
        scene = Scene()
        scene.objects = [left, right, ground, crest, opening, camera, curve]
        scene.collection = SimpleNamespace(objects=SimpleNamespace(
            link=scene.objects.append, unlink=lambda obj: scene.objects.pop(
                next(i for i, item in enumerate(scene.objects) if item is obj))))
        scene.view_layers = []
        blender['prepare_scene'](scene)
        zones_by_name, objects_by_name = blender['zone_registry'](scene)
        self.assertEqual(zones_by_name, {'FIELD': [ground.name], 'RIBBONS': [left.name, right.name],
                                         'CREST': [crest.name], 'OPENING': [opening.name]})
        self.assertTrue(all(objects_by_name[name].type == 'MESH'
                            for names in zones_by_name.values() for name in names))
        markers = [obj for obj in scene.objects if obj.type == 'EMPTY']
        self.assertEqual([obj.name for obj in markers], [
            'ControlPoint_FIELD', 'ControlPoint_RIBBONS', 'ControlPoint_CREST', 'ControlPoint_OPENING',
        ])
        self.assertTrue(all(obj.hide_render and not obj.show_name and obj.empty_display_size >= .38
                            for obj in markers))
        lights = [obj for obj in scene.objects if obj.type == 'LIGHT']
        self.assertEqual([obj.name for obj in lights], ['LightPoint_Key', 'LightPoint_Fill', 'LightPoint_Accent'])
        original_energies = [obj.data.energy for obj in lights]

        def state(obj):
            return (tuple(obj.location), tuple(obj.rotation_euler), tuple(obj.scale),
                    obj.modifiers['Surface thickness'].thickness)

        stationary = [ground, crest, opening]
        before = [state(obj) for obj in stationary]
        right_before = state(right)
        left_before = state(left)
        controls = {'scale': 1.3, 'opening': 1.28, 'height': 1.35, 'rotation': 18, 'tilt': 1, 'energy': 1}
        apply = blender['apply_controls']
        zones = {'RIBBONS': controls}
        apply(scene, zones, {'Fill': 2.5})
        self.assertNotEqual(state(right), right_before)
        self.assertNotEqual(state(left), left_before)
        self.assertAlmostEqual(state(right)[-1], .20)
        self.assertEqual([state(obj) for obj in stationary], before)
        self.assertEqual(camera.location, (0, -9, 7))
        self.assertEqual([obj.data.energy for obj in lights],
                         [original_energies[0], original_energies[1] * 2.5, original_energies[2]])
        after = state(right)
        blender['prepare_scene'](scene)
        apply(scene, zones, {'Fill': 2.5})
        self.assertEqual(state(right), after)
        self.assertEqual(bpy.data.objects.new.call_count, 7)
        self.assertTrue(curve.hide_viewport and curve.hide_render)
        bpy.data.curves.new.assert_not_called()
        apply(scene, {}, {'Fill': .15})
        self.assertEqual(state(right), right_before)
        self.assertEqual(state(left), left_before)
        self.assertEqual([state(obj) for obj in stationary], before)


        # Use the same input for all zones to prove their transforms are distinct.
        geometry = [ground, left, right, crest, opening]
        baseline = {obj.name: state(obj) for obj in geometry}
        transforms = []
        for zone, names in zones_by_name.items():
            apply(scene, {zone: controls}, {})
            changed = {obj.name for obj in geometry if state(obj) != baseline[obj.name]}
            self.assertEqual(changed, set(names))
            active = objects_by_name[names[0]]
            transforms.append(tuple(a - b for pair in zip(state(active)[:3], baseline[active.name][:3])
                                    for a, b in zip(*pair)))
            if zone == 'FIELD':
                self.assertNotEqual(ground.rotation_euler[0], 0)
            elif zone == 'RIBBONS':
                self.assertNotEqual(left.modifiers['Studio ribbon bend'].angle, 0)
            elif zone == 'CREST':
                self.assertGreater(crest.scale[2], 1)
                self.assertGreater(crest.modifiers['Surface thickness'].thickness, .4)
            else:
                self.assertGreater(math.hypot(*opening.location[:2]), math.hypot(*baseline[opening.name][0][:2]))
            apply(scene, {}, {})
        self.assertEqual(len(set(transforms)), 4)
        scene.collection.objects.unlink(crest)
        with self.assertRaisesRegex(ValueError, 'CREST has missing Blender targets'):
            apply(scene, {'CREST': controls}, {})
        scene['studio_v2_control_map'] = 2
        with self.assertRaisesRegex(ValueError, 'no Blender targets for CREST'):
            blender['prepare_scene'](scene)
