"""The `--seed` launch value is an integer: through float() a 64-bit seed loses its low bits."""
import argparse
import unittest

from serve.config import build_parser, sampling_option


class SeedPrecision(unittest.TestCase):
    def test_the_endpoints_of_the_seed_range_survive_the_parse(self):
        for text in ("0", "7", "9223372036854775807", "-9223372036854775808", "18446744073709551615"):
            with self.subTest(text=text):
                self.assertEqual(build_parser().parse_args(["--seed", text]).seed, int(text))

    def test_seeds_outside_the_range_are_rejected(self):
        for text in ("18446744073709551616", "-9223372036854775809", "9" * 400):
            with self.subTest(text=text):
                with self.assertRaises(argparse.ArgumentTypeError):
                    sampling_option("seed")(text)

    def test_a_fractional_seed_is_rejected(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            sampling_option("seed")("1.5")

    def test_the_other_launch_values_keep_their_types(self):
        self.assertEqual(sampling_option("top_k")("5"), 5)
        self.assertEqual(sampling_option("temperature")("0.7"), 0.7)
        self.assertEqual(sampling_option("seed")("7"), 7)


if __name__ == "__main__":
    unittest.main()
