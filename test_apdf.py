import unittest
from apdf import apdf, wb_mentions


class FusionTests(unittest.TestCase):
    def test_figure_2(self):
        lists = dict(passage="AFBEH", window="ACBDE", sentence="ACGBD")
        docs = {p: dict(title=p, text="") for p in "ABCDEFGH"}
        docs["A"]["text"] = "The minister was John Gummer."
        docs["F"]["title"] = "John Gummer"
        self.assertEqual(apdf(lists, docs, N=10)[:5], list("ABFCD"))
        self.assertEqual(apdf(lists, {}, N=10, K=8)[5], "F")

    def test_literal(self):
        self.assertTrue(wb_mentions("Use C++.", "c++ (language)"))
        self.assertFalse(wb_mentions("Yorkshire", "York"))
        self.assertFalse(wb_mentions("UK", "UK"))

    def test_dedup_and_ties(self):
        lists = dict(a="BBA", b="ABC")
        self.assertEqual(apdf(lists, {}, N=3, depth=2), ["A", "B"])

    def test_no_consensus(self):
        self.assertEqual(apdf(dict(a="B", b="A"), {}, N=2, K=1), ["A", "B"])
