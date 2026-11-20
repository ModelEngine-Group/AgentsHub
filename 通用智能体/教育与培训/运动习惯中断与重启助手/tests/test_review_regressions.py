import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('legacy_review',ROOT/'mcps/server.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class HabitReviewTests(unittest.TestCase):
    def test_missing_wrong_type_and_invalid_dates_have_entry_context(self):
        for row,field in [({'id':'x','status':'completed'},'date'),({'id':'x','date':'2026-11-18'},'status'),({'id':'x','date':20261118,'status':'completed'},'date'),({'id':'x','date':'2026/11/18','status':'completed'},'date')]:
            with self.assertRaisesRegex(ValueError,'x.*'+field):module.review_fitness_habit(json.dumps([row]),'2026-11-18')

    def test_outside_entries_are_excluded_before_status_validation(self):
        result=module.review_fitness_habit(json.dumps([{'id':'old','date':'2020-01-01'}]),'2026-11-18')
        self.assertEqual(result['excluded_ids'],['old'])

    def test_malformed_json_and_nontext_arguments_are_helpful_errors(self):
        for text in ('[{','[None]',"[{'id':'x'}]",None):
            with self.assertRaises(ValueError):module.review_fitness_habit(text,'2026-11-18')

    def test_unhashable_status_and_reason_are_value_errors(self):
        for status,reason in (([],None),('missed',[])):
            with self.assertRaises(ValueError):module.review_fitness_habit(json.dumps([{'id':'x','date':'2026-11-18','status':status,'reason':reason}]),'2026-11-18')

