"""Exercise the actual installed Gradio theme preparation, without a socket."""
import unittest
from unittest.mock import patch
import gradio as gr
from gradio.themes.utils import colors,sizes
import interface

class ThemeChecks(unittest.TestCase):
    def test_real_theme_survives_gradio_preparation(self):
        theme=interface.build_theme()
        self.assertIsInstance(theme,gr.themes.Soft)
        self.assertEqual(theme.name,'soft')
        app=interface.make_app()
        app.theme=theme;app.css=interface.CSS;app.css_paths=[];app.head_paths=[]
        app._set_html_css_theme_variables()
        config=app.get_config_file()
        self.assertEqual(config['theme'],'soft')
        self.assertIn('Helvetica',config['css'])
        self.assertEqual(theme._get_computed_value('body_background_fill'),'#000')
        self.assertEqual(theme._get_computed_value('body_text_color'),'#fff')
    def test_color_and_size_shortcut_registry_is_not_used(self):
        with patch.object(colors.Color,'all',['unusable shortcut']),patch.object(sizes.Size,'all',['unusable shortcut']):
            self.assertIsInstance(interface.build_theme(),gr.themes.Soft)
    def test_launch_passes_real_theme_and_css_once_on_7861(self):
        with patch.object(gr.Blocks,'launch') as launch:
            interface.launch()
        launch.assert_called_once()
        options=launch.call_args.kwargs
        self.assertIsInstance(options['theme'],gr.themes.Soft)
        self.assertEqual(options['css'],interface.CSS)
        self.assertEqual(options['server_port'],7861)
        self.assertEqual(options['server_name'],'127.0.0.1')

if __name__=='__main__':unittest.main()
