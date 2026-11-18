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

    def test_package_rounding_and_nutrients(self):
        out=self.call(EXAMPLE); self.assertTrue(out['feasible']); self.assertEqual(out['total_cost_cents'],1200)
        self.assertEqual(out['shopping'][0]['packages_to_buy'],2); self.assertEqual(out['shopping'][0]['remaining_g'],0)
    def test_inventory_reduces_purchase(self):
        data=copy.deepcopy(EXAMPLE); data['foods'][0]['inventory_g']=600
        out=self.call(data); self.assertEqual(out['total_cost_cents'],0); self.assertEqual(out['shopping'][0]['packages_to_buy'],0)
    def test_allergen_and_unknown_label(self):
        data=copy.deepcopy(EXAMPLE); data['exclude_allergens']=['soy']; self.assertFalse(self.call(data)['feasible'])
        del data['foods'][0]['allergens']; self.assertEqual(self.call(data)['excluded_foods'][0]['reason'],'allergen label unknown')
    def test_infeasible_budget_and_target(self):
        data=copy.deepcopy(EXAMPLE); data['budget_cents']=1; self.assertFalse(self.call(data)['feasible'])
        data=copy.deepcopy(EXAMPLE); data['targets_per_serving']['protein_g']['min']=100; self.assertError(data)
    def test_no_negative_and_missing_nutrition(self):
        data=copy.deepcopy(EXAMPLE); data['foods'][0]['package_g']=0; self.assertError(data)
        data=copy.deepcopy(EXAMPLE); del data['foods'][0]['per_100g']['protein_g']; self.assertError(data)
    def test_allergen_case_whitespace_and_width(self):
        for tag in (' SOY ','ＳＯＹ','Soy'):
            data=copy.deepcopy(EXAMPLE); data['exclude_allergens']=['soy']; data['foods'][0]['allergens']=[tag]
            out=self.call(data); self.assertFalse(out['feasible']); self.assertEqual(out['excluded_foods'][0]['matched_allergens'],['soy'])
    def test_allergen_tags_require_text(self):
        data=copy.deepcopy(EXAMPLE); data['exclude_allergens']=[None]; self.assertError(data)
        data=copy.deepcopy(EXAMPLE); data['foods'][0]['allergens']=[{'name':'soy'}]; self.assertError(data)

if __name__ == "__main__": unittest.main()
