import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import DMatrix


APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from prediction import explain_student, load_artifacts, predict_students, prepare_input


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.metadata, cls.examples = load_artifacts()
        cls.frame = pd.DataFrame([example["values"] for example in cls.examples])

    def test_exported_example_probabilities_and_reload_match(self):
        result = predict_students(self.frame, self.pipeline, self.metadata)
        expected = np.asarray([
            [example["probabilities"][name] for name in self.metadata["classes"]]
            for example in self.examples
        ])
        np.testing.assert_allclose(result.iloc[:, 1:].to_numpy(), expected, atol=1e-7)
        reloaded = joblib.load(APP / "artifacts" / "pipeline.joblib")
        fresh = predict_students(self.frame, reloaded, self.metadata)
        pd.testing.assert_frame_equal(result, fresh)
        np.testing.assert_allclose(result.iloc[:, 1:].sum(axis=1), 1, atol=1e-6)

    def test_normalized_columns_and_unused_fields_do_not_change_prediction(self):
        minimal = self.frame[self.metadata["form_columns"]].copy()
        changed = minimal.rename(columns=lambda name: "\ufeff " + name + "\t ")
        changed["Target"] = "Graduate"
        changed["Debtor"] = 999
        expected = predict_students(minimal, self.pipeline, self.metadata)
        actual = predict_students(changed, self.pipeline, self.metadata)
        pd.testing.assert_frame_equal(expected, actual)
        prepared = prepare_input(changed, self.metadata)
        self.assertEqual(list(prepared.columns), self.metadata["input_columns"])

    def test_blank_values_are_imputed(self):
        frame = self.frame.iloc[[0]].copy()
        frame["Admission grade"] = np.nan
        frame["Marital status"] = ""
        frame["Curricular units 1st sem (grade)"] = np.nan
        result = predict_students(frame, self.pipeline, self.metadata)
        self.assertTrue(np.isfinite(result.iloc[:, 1:].to_numpy()).all())

    def test_missing_columns_and_duplicate_columns_are_rejected(self):
        column = self.metadata["form_columns"][0]
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            prepare_input(self.frame.drop(columns=column), self.metadata)
        duplicate = pd.concat([self.frame, self.frame[[column]]], axis=1)
        with self.assertRaisesRegex(ValueError, "unique"):
            prepare_input(duplicate, self.metadata)

    def test_bad_numeric_values_and_nonfinite_values_are_rejected(self):
        for value in ["not a number", np.inf, -np.inf]:
            with self.subTest(value=value):
                frame = self.frame.iloc[[0]].copy()
                frame["Admission grade"] = value
                with self.assertRaises(ValueError):
                    prepare_input(frame, self.metadata)

    def test_invalid_counts_and_inconsistent_unit_counts_are_rejected(self):
        for value in [-1, 1.5]:
            with self.subTest(value=value):
                frame = self.frame.iloc[[0]].copy()
                frame["Curricular units 1st sem (enrolled)"] = value
                with self.assertRaisesRegex(ValueError, "whole numbers"):
                    prepare_input(frame, self.metadata)
        frame = self.frame.iloc[[0]].copy()
        frame["Curricular units 1st sem (enrolled)"] = 3
        frame["Curricular units 1st sem (approved)"] = 4
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            prepare_input(frame, self.metadata)

    def test_unknown_nominal_categories_remain_supported(self):
        frame = self.frame.iloc[[0]].copy()
        frame["Course"] = 99999
        result = predict_students(frame, self.pipeline, self.metadata)
        self.assertTrue(np.isfinite(result.iloc[:, 1:].to_numpy()).all())

    def test_age_and_application_order_require_bounded_whole_numbers(self):
        for column, maximum in [("Age at enrollment", 120), ("Application order", 9)]:
            for value in [-1, maximum + 1, 1.5]:
                with self.subTest(column=column, invalid=value):
                    frame = self.frame.iloc[[0]].copy()
                    frame[column] = value
                    with self.assertRaisesRegex(ValueError, "whole numbers between"):
                        prepare_input(frame, self.metadata)
            for value in [0, maximum, np.nan]:
                with self.subTest(column=column, valid=value):
                    frame = self.frame.iloc[[0]].copy()
                    frame[column] = value
                    prepared = prepare_input(frame, self.metadata)
                    if pd.isna(value):
                        self.assertTrue(prepared[column].isna().all())
                    else:
                        self.assertEqual(prepared.iloc[0][column], value)

    def test_shap_sum_matches_dropout_margin_and_values_use_raw_units(self):
        frame = self.frame.iloc[[0]].copy()
        explanation = explain_student(frame, self.pipeline, self.metadata)
        prepared = prepare_input(frame, self.metadata)
        transformed = self.pipeline[:-1].transform(prepared)
        margin = self.pipeline.named_steps["model"].get_booster().predict(DMatrix(transformed), output_margin=True)
        self.assertAlmostEqual(float(explanation.base_values + explanation.values.sum()), float(margin[0, 0]), places=5)
        self.assertEqual(len(explanation.values), len(self.metadata["feature_names"]))
        if "Age at enrolment" in explanation.feature_names:
            index = explanation.feature_names.index("Age at enrolment")
            self.assertEqual(float(explanation.data[index]), float(frame.iloc[0]["Age at enrollment"]))
        if "Passed / enrolled units" in explanation.feature_names:
            index = explanation.feature_names.index("Passed / enrolled units")
            expected = frame.iloc[0]["Curricular units 1st sem (approved)"] / max(frame.iloc[0]["Curricular units 1st sem (enrolled)"], 1)
            self.assertEqual(float(explanation.data[index]), float(expected))


if __name__ == "__main__":
    unittest.main()
