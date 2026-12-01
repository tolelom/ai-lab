import unittest

from attention.bpe import BpeCodec

CODE = "def run(self):\n    return self.value\n" * 50


class BpeCodecTest(unittest.TestCase):
    def test_round_trip_keeps_text(self) -> None:
        codec = BpeCodec(CODE, merges=20)
        for text in (CODE, "return run(self.value)\n", "f"):
            with self.subTest(text=text[:20]):
                self.assertEqual(codec.decode(codec.encode(text)), text)

    def test_each_merge_adds_one_token(self) -> None:
        codec = BpeCodec(CODE, merges=20)
        self.assertEqual(codec.vocab_size, len(set(CODE)) + 20)

    def test_stops_when_no_pair_repeats(self) -> None:
        codec = BpeCodec(CODE, merges=500)
        self.assertLess(len(codec.merges), 500)
        self.assertEqual(codec.decode(codec.encode(CODE)), CODE)

    def test_frequent_words_become_few_tokens(self) -> None:
        codec = BpeCodec(CODE, merges=20)
        self.assertLessEqual(len(codec.encode("    return self")), 5)
        self.assertLess(len(codec.encode(CODE)), len(CODE) / 2)

    def test_runs_of_the_same_pair_do_not_overlap(self) -> None:
        codec = BpeCodec("aaaa " * 30, merges=1)
        self.assertEqual(codec.pieces[-1], "aa")
        self.assertEqual(len(codec.encode("aaaaa")), 3)
        self.assertEqual(codec.decode(codec.encode("aaaaa")), "aaaaa")

    def test_unknown_character_is_rejected(self) -> None:
        codec = BpeCodec(CODE, merges=5)
        with self.assertRaises(KeyError):
            codec.encode("z")


if __name__ == "__main__":
    unittest.main()
