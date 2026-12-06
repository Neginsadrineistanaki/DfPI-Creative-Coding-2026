"""In-process route and data checks; no listening port required."""
import json,time,unittest
from unittest.mock import patch
from pathlib import Path
import gradio as gr
from fastapi.testclient import TestClient
import interface as ui

class StudioChecks(unittest.TestCase):
    def test_whole_catalogue_can_be_reached(self):
        for dataset in ['All datasets','Figure paintings','Human-absent paintings','Pose previews']:
            first=ui.browse('',dataset,0)
            expected=int(first[3].split()[0]);seen=[];page=0
            while True:
                _,records,actual,_=ui.browse('',dataset,page)
                if actual!=page:break
                seen.extend(r['path'] for r in records);page+=1
            self.assertEqual(len(set(seen)),expected)
        self.assertFalse(ui.browse('no_matching_title_17359','All datasets')[1])
    def test_disconnected_feed_is_not_labelled_live(self):
        self.assertTrue(ui.live_view()[1].startswith('Live'))
        with patch.object(ui.time,'time',return_value=time.time()+100):
            self.assertIn('stopped',ui.live_view()[1])
    def test_http_and_controls(self):
        app=ui.make_app();app.theme=gr.themes.Base(font=['Helvetica','Arial','sans-serif'])
        app.css=ui.CSS;app.css_paths=[];app.head_paths=[]
        app._set_html_css_theme_variables();app.config=app.get_config_file()
        with TestClient(gr.routes.App.create_app(app)) as client:
            self.assertEqual(client.get('/').status_code,200)
            config=client.get('/config').json()
            self.assertIn('Helvetica',config['css'])
            self.assertTrue(any(c.get('props',{}).get('value')=='Complete space with my movement' for c in config['components']))

if __name__=='__main__':unittest.main()
