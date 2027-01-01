import unittest
import warnings

import numpy as np
import pandas as pd

from ml_model_training import SUPPORTED_MODELS, make_preprocessing_pipeline


class SupportedAlgorithmFitTests(unittest.TestCase):
    def test_each_registered_classifier_fits_mixed_numeric_and_categorical_data(self):
        rows = 48
        frame = pd.DataFrame({
            "number": np.linspace(-2.0, 2.0, rows),
            "category": ["left", "right", "middle"] * (rows // 3),
        })
        frame.loc[3, "number"] = np.nan
        target = pd.Series(["positive" if value > 0 else "negative" for value in frame["number"].fillna(0)])
        for model_key in SUPPORTED_MODELS["classification"]:
            with self.subTest(model=model_key):
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always", FutureWarning)
                    model = make_preprocessing_pipeline(frame, "classification", model_key, random_state=7)
                    model.fit(frame, target)
                self.assertFalse([warning for warning in captured if issubclass(warning.category, FutureWarning)])
                self.assertEqual(len(model.predict(frame)), rows)

    def test_each_registered_regressor_fits_mixed_numeric_and_categorical_data(self):
        rows = 48
        frame = pd.DataFrame({
            "number": np.linspace(-2.0, 2.0, rows),
            "category": ["left", "right", "middle"] * (rows // 3),
        })
        frame.loc[3, "number"] = np.nan
        target = pd.Series(np.linspace(20.0, 50.0, rows))
        for model_key in SUPPORTED_MODELS["regression"]:
            with self.subTest(model=model_key):
                model = make_preprocessing_pipeline(frame, "regression", model_key, random_state=7)
                model.fit(frame, target)
                self.assertEqual(len(model.predict(frame)), rows)


if __name__ == "__main__":
    unittest.main()
