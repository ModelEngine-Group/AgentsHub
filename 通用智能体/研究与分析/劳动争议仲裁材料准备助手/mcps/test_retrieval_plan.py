import unittest

from retrieval_plan import plan_query


class BareStatuteCitationTests(unittest.TestCase):
    def test_genju_labor_contract(self):
        direct, _ = plan_query("根据劳动合同法第三十八条")
        self.assertEqual(direct, ("劳动合同法", 38))

    def test_yiju_labor_arbitration(self):
        direct, _ = plan_query("依据劳动争议调解仲裁法第二十七条")
        self.assertEqual(direct, ("劳动争议调解仲裁法", 27))

    def test_shiyong_civil_code(self):
        direct, _ = plan_query("适用民法典第五百七十七条")
        self.assertEqual(direct, ("民法典", 577))
