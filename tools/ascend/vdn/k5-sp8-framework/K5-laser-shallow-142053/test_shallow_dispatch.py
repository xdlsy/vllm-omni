import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "vllm_omni/diffusion/models/minimax_h3"))
from vdn_shallow_dispatch import try_shallow


class ShallowDispatchTest(unittest.TestCase):
    def setUp(self):
        self.q = SimpleNamespace(device=SimpleNamespace(type="npu"))
        self.text = SimpleNamespace(shape=(17, 7, 128))
        self.options = dict(text_k=self.text, text_v=self.text, text_beta=self.text, short_conv={"k": 1, "v": 1})

    def test_strict_stock_dispatch(self):
        def frontend(q, *, require_native, frame_tile, **kwargs):
            self.assertTrue(require_native)
            self.assertEqual(frame_tile, 64)
            return q

        self.assertIs(try_shallow(frontend, (self.q,), self.options, allow_temp=False), self.q)

    def test_stock_shape_miss_falls_back_and_launch_errors_propagate(self):
        def unsupported(*args, require_native=None, **kwargs):
            raise RuntimeError("Full VDN dispatch rejected: shape=(70, 7, 1008, 128)")

        def launch_failed(*args, require_native=None, **kwargs):
            raise RuntimeError("VDN device launch failed")

        self.assertIsNone(try_shallow(unsupported, (self.q,), self.options, allow_temp=True))
        with self.assertRaisesRegex(RuntimeError, "device launch failed"):
            try_shallow(launch_failed, (self.q,), self.options, allow_temp=False)

    def test_routes_temp_only_to_compatible_provider(self):
        def frontend(q, *, shallow_only=False, shallow_temp=False, **kwargs):
            self.assertTrue(shallow_only)
            return q if shallow_temp else None

        self.assertIsNone(try_shallow(frontend, (self.q,), self.options, allow_temp=False))
        self.assertIs(try_shallow(frontend, (self.q,), self.options, allow_temp=True), self.q)

    def test_skips_missing_text_and_avoids_v11(self):
        def frontend(*args, require_native=None, **kwargs):
            self.fail("Shallow v9 requires a text seed in this provider")

        options = dict(self.options, text_k=None, text_v=None, text_beta=None)
        self.assertIsNone(try_shallow(frontend, (self.q,), options, allow_temp=True))

    def test_compiled_and_incompatible_callers_are_skipped(self):
        def incompatible(*args, **kwargs):
            self.fail("provider did not advertise strict native dispatch")

        self.assertIsNone(try_shallow(incompatible, (self.q,), self.options, allow_temp=True))
        with patch("vdn_shallow_dispatch.torch.compiler.is_compiling", return_value=True):
            self.assertIsNone(try_shallow(incompatible, (self.q,), self.options, allow_temp=True))


if __name__ == "__main__":
    unittest.main()
