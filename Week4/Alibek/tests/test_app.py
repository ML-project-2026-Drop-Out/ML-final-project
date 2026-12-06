import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


class StudentAppTests(unittest.TestCase):
    def app(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        return app

    def predict(self, app):
        next(button for button in app.button if button.label == "Predict outcome").click().run()
        self.assertFalse(app.exception)
        return app

    def test_manual_prediction_and_explanation(self):
        app = self.predict(self.app())
        stored = app.session_state["single_result"]
        self.assertEqual(stored["result"]["Prediction"], "Dropout")
        self.assertGreater(stored["result"]["P(Dropout)"], 0.99)
        self.assertEqual(len(stored["explanation"].values), 43)

    def test_profile_change_updates_form(self):
        app = self.app()
        app.selectbox(key="profile_choice").set_value("2117").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.number_input(key="field_Curricular units 1st sem (approved)").value, 8)
        self.predict(app)
        self.assertEqual(app.session_state["single_result"]["result"]["Prediction"], "Graduate")
        self.assertEqual(app.session_state["single_result"]["reference"]["true_class"], "Dropout")

    def test_invalid_counts_show_error(self):
        app = self.app()
        app.number_input(key="field_Curricular units 1st sem (approved)").set_value(6)
        self.predict(app)
        self.assertTrue(app.error)
        self.assertIn("cannot exceed", app.error[0].value)
        self.assertNotIn("single_result", app.session_state)

    def test_prediction_survives_view_switch(self):
        app = self.predict(self.app())
        app.radio(key="view").set_value("About the model").run()
        self.assertFalse(app.exception)
        app.radio(key="view").set_value("Single student").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.number_input(key="field_Curricular units 1st sem (enrolled)").value, 5)
        self.assertEqual(app.session_state["single_result"]["result"]["Prediction"], "Dropout")


if __name__ == "__main__":
    unittest.main()
