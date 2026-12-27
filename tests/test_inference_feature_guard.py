from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.heading_classifier import (
    TransformerHeadingClassifier, check_inference_features,
)


class InferenceFeatureGuardTests(unittest.TestCase):
    def test_text_features_and_baseline_summary_are_accepted(self):
        check_inference_features({"features": "text"}, Path("model"))
        check_inference_features({}, Path("model"))
        check_inference_features(
            {"schema_version": "heading-classifier-training.v1"}, Path("model"),
        )

    def test_non_text_features_fail_closed(self):
        for features in ("text+raw_label", "text+raw_label+geometry"):
            with self.assertRaisesRegex(ValueError, "build_input_text"):
                check_inference_features({"features": features}, Path("model"))

    def test_classifier_rejects_non_text_summary_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "training_summary.json").write_text(
                json.dumps({"features": "text+raw_label"}, ensure_ascii=False),
                encoding="utf-8",
            )
            # 目录里没有权重：若护栏生效，报的必须是特征不一致，而不是 HF 的加载错误。
            with self.assertRaisesRegex(ValueError, "build_input_text"):
                TransformerHeadingClassifier(model_dir)


if __name__ == "__main__":
    unittest.main()
