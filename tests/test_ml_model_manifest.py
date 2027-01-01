import json
import unittest

import numpy as np
import pandas as pd

from ml_model_training import build_experiment_manifest, train_candidates


class MLModelManifestTests(unittest.TestCase):
    def test_manifest_reproduces_settings_without_exporting_rows_or_estimators(self):
        frame = pd.DataFrame({"feature": np.arange(40), "target": [0, 1] * 20})
        experiment = train_candidates(
            frame,
            target="target",
            feature_columns=["feature"],
            task="classification",
            model_keys=["logistic_regression"],
            strategy="stratified",
            cv_folds=2,
            random_state=17,
        )
        manifest = build_experiment_manifest(experiment, dataset_fingerprint="hash-value")
        serialized = json.dumps(manifest, sort_keys=True)

        self.assertEqual(manifest["random_state"], 17)
        self.assertEqual(manifest["target"], "target")
        self.assertEqual(manifest["models"][0]["model_key"], "logistic_regression")
        self.assertIn("train_positions", manifest["split"])
        self.assertIn("hash-value", serialized)
        self.assertNotIn('"feature": [', serialized)
        self.assertNotIn("pipeline", serialized)


if __name__ == "__main__":
    unittest.main()
