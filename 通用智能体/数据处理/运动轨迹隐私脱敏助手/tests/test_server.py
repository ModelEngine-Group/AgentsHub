import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mcps'))
spec=importlib.util.spec_from_file_location('tested_fitness_server',ROOT/'mcps/server.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
EXAMPLE=json.loads((ROOT/'examples/request.json').read_text(encoding='utf-8'))

class FunctionalTests(unittest.TestCase):
    def call(self,data):
        output=json.loads(module.run(json.dumps(dict(data,save_artifacts=False))))
        self.assertEqual(output['status'],'ok',output)
        return output
    def assertError(self,data):
        output=json.loads(module.run(json.dumps(dict(data,save_artifacts=False))))
        self.assertEqual(output['status'],'error',output)
    def test_payload_limits_and_nonfinite(self):
        self.assertEqual(json.loads(module.run('[]'))['status'],'error')
        self.assertEqual(json.loads(module.run('{"value":NaN}'))['status'],'error')
    def test_bundled_example_has_explicit_provenance(self):
        output=json.loads(module.run('{"use_example":true,"save_artifacts":false}'))
        self.assertEqual(output['status'],'ok',output)
        self.assertEqual(output['input_scope'],'bundled_example')
        self.assertEqual(json.loads(module.run('{"use_example":true,"records":[]}'))['status'],'error')
    def test_json_file_cannot_escape_inputs_directory(self):
        self.assertEqual(json.loads(module.run('{"input_json_filename":"../../outside.json"}'))['status'],'error')

    def test_remove_point_and_metadata(self):
        out=self.call(EXAMPLE); self.assertEqual(out['removed_points'],1); self.assertEqual(out['retained_points'],2)
        for secret in ['home','private-device','<time','metadata']: self.assertNotIn(secret,out['sanitized_gpx'])
    def test_crossing_outside_endpoints_split(self):
        data=copy.deepcopy(EXAMPLE); data['gpx']='<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1"><trk><trkseg><trkpt lat="31" lon="120.99"/><trkpt lat="31" lon="121.01"/></trkseg></trk></gpx>'
        out=self.call(data); self.assertEqual(out['crossing_edges_split'],1); self.assertEqual(out['retained_segments'],2)
    def test_hidden_gap_not_reconnected(self):
        data=copy.deepcopy(EXAMPLE); data['gpx']=data['gpx'].replace('<trkseg>','<trkseg><trkpt lat="31" lon="120.99"/>')
        self.assertEqual(self.call(data)['retained_segments'],2)
    def test_all_hidden_and_no_track(self):
        data=copy.deepcopy(EXAMPLE); data['zones'][0]['radius_m']=5000; self.assertEqual(self.call(data)['retained_points'],0)
        data['gpx']='<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1"/>'; self.assertError(data)
    def test_xml_and_invalid_coordinates(self):
        data=copy.deepcopy(EXAMPLE); data['gpx']='<!DOCTYPE a [<!ENTITY x "leak">]>'+data['gpx']; self.assertError(data)
        data=copy.deepcopy(EXAMPLE); data['zones'][0]['lat']=90; self.assertError(data)
    def test_zone_entries_must_be_objects(self):
        for value in (None,True,3,'zone',[]):
            data=copy.deepcopy(EXAMPLE); data['zones']=[value]; self.assertError(data)

if __name__ == "__main__": unittest.main()
