import json
import tempfile
import unittest
from pathlib import Path

from generate_ground_plan import (
    PlanValidationError,
    extract_json_object,
    read_json,
    validate_ground_plan,
)


HERE = Path(__file__).resolve().parent


class GroundPlanGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.dem = read_json(HERE / "examples" / "dem_example.json")
        self.plan = read_json(HERE / "examples" / "ground_plan_example.json")
        self.ids = [frame["id"] for frame in self.dem["keyframes"]]

    def test_example_plan_is_valid(self):
        validate_ground_plan(self.plan, self.ids)

    def test_extract_json_from_code_fence(self):
        parsed = extract_json_object("result:\n```json\n{\"ok\": true}\n```")
        self.assertEqual(parsed, {"ok": True})

    def test_unknown_keyframe_is_rejected(self):
        plan = json.loads(json.dumps(self.plan))
        plan["ground_plan"][0]["visual_anchor"]["source_keyframe_ids"] = ["kf_missing"]
        with self.assertRaises(PlanValidationError):
            validate_ground_plan(plan, self.ids)

    def test_invalid_json_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_json(path)


if __name__ == "__main__":
    unittest.main()
