"""Startup ownership and import side-effect checks; no network listener required."""
import contextlib
import errno
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch,Mock
import start

class StartupChecks(unittest.TestCase):
    def test_starts_exactly_one_studio_on_7861(self):
        interface=types.ModuleType('interface');interface.launch=Mock()
        with patch.object(start,'is_studio',return_value=False),patch.object(start,'check_port') as port,patch.dict(sys.modules,{'interface':interface}),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(start.main([]),0)
        port.assert_called_once_with(7861)
        interface.launch.assert_called_once_with(port=7861)
    def test_existing_studio_is_reopened_without_launch(self):
        interface=types.ModuleType('interface');interface.launch=Mock()
        with patch.object(start,'is_studio',return_value=True),patch.object(start,'check_port') as port,patch.object(start.webbrowser,'open') as browser,patch.dict(sys.modules,{'interface':interface}),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(start.main([]),0)
        browser.assert_called_once_with('http://127.0.0.1:7861')
        port.assert_not_called();interface.launch.assert_not_called()
    def test_occupied_port_does_not_start_another_ui(self):
        interface=types.ModuleType('interface');interface.launch=Mock()
        with patch.object(start,'is_studio',return_value=False),patch.object(start,'check_port',side_effect=OSError(errno.EADDRINUSE,'Address already in use')),patch.dict(sys.modules,{'interface':interface}),contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertEqual(start.main([]),1)
        self.assertIn('occupied by another application',output.getvalue());interface.launch.assert_not_called()
    def test_bind_denial_is_not_reported_as_port_collision(self):
        with patch.object(start,'is_studio',return_value=False),patch.object(start,'check_port',side_effect=PermissionError(errno.EPERM,'Operation not permitted')),contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertEqual(start.main([]),1)
        self.assertIn('denies local network listening',output.getvalue())
        self.assertNotIn('occupied',output.getvalue())
    def test_pipeline_import_does_not_construct_legacy_ui(self):
        import gradio as gr
        spec=importlib.util.spec_from_file_location('legacy_import_test',start.ROOT/'scripts/05_build_interface.py')
        module=importlib.util.module_from_spec(spec)
        with patch.object(gr,'Blocks',side_effect=AssertionError('UI constructed during import')):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.build_legacy_app))
        self.assertFalse(hasattr(module,'app'))

if __name__=='__main__':unittest.main()
