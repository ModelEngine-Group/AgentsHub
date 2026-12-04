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

    def test_weighted_score_and_demo(self):
        out=self.call(EXAMPLE); self.assertEqual(out['total_score'],88); self.assertEqual(out['grade'],'良好'); self.assertEqual(out['source']['status'],'demo')
    def test_missing_not_zero_filled(self):
        data=copy.deepcopy(EXAMPLE); del data['measurements']['jump']; out=self.call(data)
        self.assertIsNone(out['total_score']); self.assertEqual(out['missing_events'],['jump'])
    def test_boundary_and_overlap(self):
        data=copy.deepcopy(EXAMPLE); data['measurements']['run']['value']=8; self.assertEqual(self.call(data)['events'][0]['score'],80)
        data['rubric']['events'][0]['bands'][0]['max_inclusive']=True; self.assertError(data)
    def test_population_validity_units_weights(self):
        for change in ('population','unit','weight','expired'):
            data=copy.deepcopy(EXAMPLE)
            if change=='population': data['population']='OTHER'
            if change=='unit': data['measurements']['run']['unit']='min'
            if change=='weight': data['rubric']['events'][0]['weight']=50
            if change=='expired': data['rubric']['valid_until']='2026-10-01'
            self.assertError(data)
    def test_bonus_and_negative_value(self):
        data=copy.deepcopy(EXAMPLE); data['rubric']['bonuses']=[{'event_id':'jump','bands':[{'min':0,'score':5}]}]
        self.assertEqual(self.call(data)['total_score'],93)
        data['measurements']['run']['value']=-1; self.assertError(data)
    def test_duplicate_bonus_event_rejected(self):
        data=copy.deepcopy(EXAMPLE); bonus={'event_id':'jump','bands':[{'min':0,'score':5}]}
        data['rubric']['bonuses']=[bonus,copy.deepcopy(bonus)]; self.assertError(data)

if __name__ == "__main__": unittest.main()
