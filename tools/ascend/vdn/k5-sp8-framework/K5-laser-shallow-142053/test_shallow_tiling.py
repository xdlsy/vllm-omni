import struct
import unittest
from collections import Counter

from native.make_shallow_f70_tiling import gram_table


class ShallowTilingTest(unittest.TestCase):
    def record(self, *, per_core=25, blocks=20, batch=490, key=66257):
        fields = [0] * 51
        fields[:3] = 1008, 128, 128
        for index in (6, 10, 14, 18):
            fields[index] = batch
        fields[19] = per_core
        fields[22] = blocks
        return {"key": key, "blocks": blocks, "workspaces": [], "raw": struct.pack("<51i", *fields).hex()}

    def test_tiles_cover_full_batch_and_keep_abi(self):
        for per_core, blocks in ((25, 20), (26, 19)):
            data = gram_table(self.record(per_core=per_core, blocks=blocks), "a")
            self.assertEqual(len(data), 256)
            self.assertEqual(struct.unpack_from("<2i", data, 248), (blocks, 66257))
            covered = Counter(i for b in range(blocks) for i in range(b * per_core, min((b + 1) * per_core, 490)))
            self.assertEqual(covered, Counter(range(490)))

    def test_rejects_stock_wrong_batch_and_unknown_kernel(self):
        for bad in (self.record(batch=245), self.record(per_core=24), self.record(key=123)):
            with self.assertRaises(ValueError):
                gram_table(bad, "a")
        with self.assertRaises(ValueError):
            gram_table(dict(self.record(), workspaces=[16]), "a")


if __name__ == "__main__":
    unittest.main()
