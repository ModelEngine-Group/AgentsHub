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

    def test_fixture_window_and_attribution(self):
        out=self.call(EXAMPLE); self.assertEqual(out['window_count'],1); self.assertEqual(out['windows'][0]['minutes'],120); self.assertEqual(out['source']['mode'],'fixture')
    def test_missing_metric_excluded(self):
        data=copy.deepcopy(EXAMPLE); data['forecast'][0]['us_aqi']=None
        self.assertEqual(self.call(data)['windows'][0]['minutes'],60)
    def test_partial_hour_and_minimum(self):
        data=copy.deepcopy(EXAMPLE); data['window']['start']='2026-11-20T09:30:00+08:00'; self.assertEqual(self.call(data)['window_count'],0)
        data['minimum_minutes']=30; self.assertEqual(self.call(data)['windows'][0]['minutes'],30)
    def test_duplicate_and_invalid_threshold(self):
        data=copy.deepcopy(EXAMPLE); data['forecast'].append(data['forecast'][0]); self.assertError(data)
        data=copy.deepcopy(EXAMPLE); data['thresholds']['rain_probability_max_percent']=101; self.assertError(data)
    def test_live_failure_does_not_use_fixture(self):
        from unittest.mock import patch
        data=copy.deepcopy(EXAMPLE); data.update(mode='live',latitude=31,longitude=121)
        with patch.object(module,'fetch_forecast',side_effect=ValueError('provider offline')):
            self.assertError(data)
    def test_live_precipitation_uses_interval_end(self):
        from unittest.mock import Mock,patch
        weather=Mock(); weather.json.return_value={'hourly':{'time':['2026-11-20T00:00','2026-11-20T01:00'],'temperature_2m':[18,19],'precipitation_probability':[10,90],'wind_speed_10m':[8,8]}}
        air=Mock(); air.json.return_value={'hourly':{'time':['2026-11-20T00:00','2026-11-20T01:00'],'us_aqi':[50,50]}}
        with patch('requests.get',side_effect=[weather,air]):
            values,source=module.fetch_forecast({'latitude':31,'longitude':121})
        self.assertEqual(values[0]['rain_probability_percent'],90); self.assertIsNone(values[1]['rain_probability_percent'])

if __name__ == "__main__": unittest.main()
