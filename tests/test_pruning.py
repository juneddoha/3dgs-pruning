import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inspect_ply import read_header
from pruning import METHODS, REQUIRED_PROPERTIES, SCALES, open_model, rank_vertices, write_pruned


class PruningTest(unittest.TestCase):
    def test_rankings_and_round_trip(self):
        names = sorted(REQUIRED_PROPERTIES | {"f_rest_0"})
        rows = np.arange(7 * len(names), dtype="<f4").reshape(7, len(names))
        rows[:, names.index("opacity")] = [-3, 4, 4, 0, 1, -1, 1]
        for name in SCALES:
            rows[:, names.index(name)] = [2, -2, -2, 0, 1, 0, -2]
        header_bytes = (
            "ply\r\nformat binary_little_endian 1.0\r\ncomment synthetic\r\n"
            "element vertex 7\r\n"
            + "".join(f"property float {name}\r\n" for name in names)
            + "end_header\r\n"
        ).encode("ascii")

        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.ply"
            source.write_bytes(header_bytes + rows.tobytes())
            header, vertices = open_model(source)
            try:
                ranks = {method: rank_vertices(header, vertices, method) for method in METHODS}
                np.testing.assert_array_equal(ranks["opacity"], [1, 2, 4, 6, 3, 5, 0])
                np.testing.assert_array_equal(ranks["importance"], [4, 0, 3, 5, 1, 2, 6])
                np.testing.assert_array_equal(ranks["random"], rank_vertices(header, vertices, "random"))
                np.testing.assert_array_equal(np.sort(ranks["random"]), np.arange(7))

                for method, ranking in ranks.items():
                    smaller = set()
                    for percent, count in ((25, 1), (50, 3), (75, 5)):
                        output = Path(directory) / f"{method}_{percent}.ply"
                        write_pruned(header, vertices, ranking, percent, output)
                        written = read_header(output)
                        original = header.elements["vertex"]
                        self.assertEqual(written.elements["vertex"].count, count)
                        self.assertEqual(written.elements["vertex"].properties, original.properties)
                        self.assertEqual(written.lines[2], b"comment synthetic\r\n")
                        indices = np.sort(ranking[:count])
                        self.assertLess(smaller, set(indices))
                        smaller = set(indices)
                        self.assertEqual(output.read_bytes()[written.data_offset:], rows[indices].tobytes())
                with self.assertRaises(FileExistsError):
                    write_pruned(header, vertices, ranks["random"], 50, source)
                self.assertEqual(source.read_bytes(), header_bytes + rows.tobytes())

                invalid = rows.copy()
                invalid[0, names.index("opacity")] = np.nan
                with self.assertRaisesRegex(ValueError, "opacity contains"):
                    rank_vertices(header, invalid, "opacity")
                invalid[0, names.index("opacity")] = 0
                invalid[0, names.index("scale_2")] = np.inf
                with self.assertRaisesRegex(ValueError, "scale_2 contains"):
                    rank_vertices(header, invalid, "importance")
            finally:
                del vertices


if __name__ == "__main__":
    unittest.main()
