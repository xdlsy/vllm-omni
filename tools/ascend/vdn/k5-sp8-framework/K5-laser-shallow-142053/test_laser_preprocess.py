import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(next((Path(__file__).parent / "source").rglob("vdnh3_npu_rsi_tileq.py")).parent))
from vdnh3_laser_mindiesd_preprocess import _copy_fp16, _probe_payload, dense_seed


def copy_op(q, k, v, alignment):
    return tuple(
        F.pad(x.transpose(1, 2), (0, 0, 0, -x.size(1) % alignment)).contiguous()
        for x in (q, k, v)
    )


class LaserPreprocessTest(unittest.TestCase):
    def test_selects_dense_window_and_checks_for_sentinel(self):
        indexed = (0, 16, object(), 15)
        dense = (16, 21, None, 3)
        self.assertEqual(dense_seed((indexed, dense), 261, 256), (16, 21))
        self.assertIsNone(dense_seed((indexed, dense), 256, 256))
        self.assertIsNone(dense_seed((indexed,), 261, 256))
        self.assertEqual(dense_seed(((0, 9, None, 0),), 256, 256), (0, 9))

    def test_qk_reinterpretation_and_shared_kv_padding(self):
        q = torch.randn(2, 19, 3, 128, dtype=torch.bfloat16)
        k = torch.randn(2, 263, 3, 128, dtype=torch.bfloat16)
        v = (torch.randn_like(k) / 8).to(torch.float16)
        actual = _copy_fp16(copy_op, q / 4, k / 4, v, 256)
        expected = copy_op((q / 4).view(torch.float16), (k / 4).view(torch.float16), v, 256)
        for got, wanted in zip(actual, expected, strict=True):
            torch.testing.assert_close(got.view(torch.int16), wanted.view(torch.int16), rtol=0, atol=0)
        self.assertEqual([x.dtype for x in actual], [torch.bfloat16, torch.bfloat16, torch.float16])
        indices = torch.tensor([260, 3, 260, 263])
        torch.testing.assert_close(actual[1].index_select(2, indices)[:, :, -1], torch.zeros_like(k[:, 0]))

    def test_payload_probe_rejects_nan_canonicalization(self):
        def canonicalize(q, k, v, alignment):
            return copy_op(q.nan_to_num(), k, v, alignment)

        self.assertTrue(_probe_payload(copy_op, torch.device("cpu"), 256))
        self.assertFalse(_probe_payload(canonicalize, torch.device("cpu"), 256))

    def test_rejects_incompatible_result_metadata(self):
        def wrong_layout(q, k, v, alignment):
            return q, k, v

        args = torch.ones(1, 13, 2, 128, dtype=torch.bfloat16)
        self.assertIsNone(_copy_fp16(wrong_layout, args, args, args.to(torch.float16), 256))


if __name__ == "__main__":
    unittest.main()
