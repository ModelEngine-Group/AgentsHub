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

    def test_best_and_change(self):
        group=self.call(EXAMPLE)['groups'][0]; self.assertEqual(group['best_weight_kg'],22); self.assertEqual(group['change_percent'],10); self.assertEqual(group['best_record_ids'],['b'])
    def test_conditions_and_reps_separate(self):
        data=copy.deepcopy(EXAMPLE); data['records'][1]['reps']=8; self.assertEqual(self.call(data)['group_count'],2)
        data=copy.deepcopy(EXAMPLE); data['records'][1]['conditions']='different range'; self.assertEqual(self.call(data)['group_count'],2)
    def test_pounds_conversion_and_zero_baseline(self):
        data=copy.deepcopy(EXAMPLE); data['records'][0].update(weight=0); self.assertIsNone(self.call(data)['groups'][0]['change_percent'])
        data['records'][0].update(weight=44.0924524369755,unit='lb'); self.assertAlmostEqual(self.call(data)['groups'][0]['history'][0]['weight_kg'],20)
    def test_unfinished_and_duplicate_ids(self):
        data=copy.deepcopy(EXAMPLE); data['records'][1]['status']='planned'; self.assertEqual(self.call(data)['groups'][0]['best_weight_kg'],20)
        data['records'][1]['id']='a'; self.assertError(data)
    def test_chart_escapes_user_text(self):
        data=copy.deepcopy(EXAMPLE)
        for row in data['records']: row['exercise']='<script>alert(1)</script>'
        svg=module.analyze(data)['_artifacts'][0][1]; self.assertNotIn('<script>',svg); self.assertIn('&lt;script&gt;',svg)

if __name__ == "__main__": unittest.main()
