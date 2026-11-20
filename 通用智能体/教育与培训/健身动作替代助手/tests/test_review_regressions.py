import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('legacy_review',ROOT/'mcps/server.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class AlternativesReviewTests(unittest.TestCase):
    def test_each_constraint_excludes_its_own_explicit_tag(self):
        for constraint,tag in {'no_floor':'floor','no_overhead':'overhead','no_hand_support':'hand_support'}.items():
            result=module.find_fitness_alternatives('push','wall,dumbbell,band',constraint)
            expected={row['id'] for row in module.EXERCISES if row['pattern']=='push' and tag in row['tags']}
            actual={row['id'] for row in result['rejected'] if tag in row['excluded_tags']}
            self.assertEqual(actual,expected)
            self.assertTrue(all('name' in row for row in result['rejected']))

    def test_returned_mutable_data_cannot_change_the_catalogue(self):
        result=module.find_fitness_alternatives('push','wall,dumbbell')
        result['alternatives'][0]['equipment'].append('sentinel')
        result['alternatives'][0]['tags'].append('sentinel')
        again=module.find_fitness_alternatives('push','wall,dumbbell')
        self.assertTrue(all('sentinel' not in row['equipment']+row['tags'] for row in again['alternatives']))

    def test_unhashable_pattern_has_a_helpful_value_error(self):
        with self.assertRaises(ValueError):module.find_fitness_alternatives([])

