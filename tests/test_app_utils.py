import json
import unittest

import numpy as np
import pandas as pd

from app_utils import export_json, profiles_for_state
from comparison_engine import apply_transformation_to_state, initialize_dataset_state


class AppUtilsTests(unittest.TestCase):
    def test_profiles_refresh_after_transformation_without_reprofiling_original(self):
        state = {}
        initialize_dataset_state(state, pd.DataFrame({"amount": [1.0, np.nan]}))
        before_profile, initial_after = profiles_for_state(state, show_spinner=False)
        apply_transformation_to_state(state, "fill_mean", ["amount"], {})
        original_profile, working_profile = profiles_for_state(state, show_spinner=False)

        self.assertIs(before_profile, original_profile)
        self.assertEqual(original_profile["overview"]["missing_values"], 1)
        self.assertEqual(initial_after["overview"]["missing_values"], 1)
        self.assertEqual(working_profile["overview"]["missing_values"], 0)

    def test_json_export_handles_numpy_and_nonfinite_values_as_valid_json(self):
        payload = export_json({"value": np.float64(np.inf), "missing": pd.NA, "count": np.int64(3)})
        decoded = json.loads(payload)
        self.assertEqual(decoded, {"value": "Infinity", "missing": None, "count": 3})


if __name__ == "__main__":
    unittest.main()
