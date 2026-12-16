"""Unit tests for the retrieval core (no network, no models). Run: python -m unittest discover tests"""
import unittest

from copilot.retrieval import BM25, Doc, Retriever, passes, rrf, tokenize


def doc(i, domain, text, years=(2022,), vehicles=("FORD F-150",)):
    return Doc(id=i, domain=domain, title=i, text=text, source_url="u",
               metadata={"years": list(years), "vehicles": list(vehicles)})


DOCS = [
    doc("A", "automotive", "electronic brake control module software fails to show low brake fluid warning"),
    doc("B", "automotive", "rearview camera image may not display when reversing", years=(2021,), vehicles=("RAM 1500",)),
    doc("C", "medical_device", "ventilator software may stop ventilation under specific conditions", vehicles=()),
]


class RetrievalTests(unittest.TestCase):
    def test_tokenize_drops_stopwords_and_folds_plurals(self):
        self.assertEqual(tokenize("The brakes may FAIL"), ["brake", "fail"])
        self.assertIn("f-150", tokenize("Ford F-150 recall"))

    def test_bm25_ranks_matching_doc_first(self):
        s = BM25(DOCS).scores("brake fluid warning")
        self.assertEqual(max(range(3), key=lambda i: s[i]), 0)
        self.assertEqual(s[2], 0.0)

    def test_filters(self):
        self.assertTrue(passes(DOCS[0], {"domain": "automotive", "year": 2022}))
        self.assertFalse(passes(DOCS[0], {"domain": "medical_device"}))
        self.assertFalse(passes(DOCS[1], {"year": 2022}))
        self.assertTrue(passes(DOCS[1], {"vehicle": "ram"}))

    def test_rrf_rewards_agreement(self):
        fused = rrf([[1, 2, 3], [2, 1, 3]])
        self.assertAlmostEqual(fused[1], fused[2])
        self.assertGreater(fused[1], fused[3])

    def test_search_respects_domain_filter(self):
        r = Retriever(DOCS)
        self.assertEqual(r.mode, "bm25")
        hits = r.search("software", {"domain": "medical_device"}, k=5)
        self.assertEqual([h["id"] for h in hits], ["C"])

    def test_rerank_mode_uses_reranker_order(self):
        import numpy as np
        emb = np.eye(3, dtype="float32")
        r = Retriever(DOCS, emb, lambda q: np.array([0, 0, 1], dtype="float32"),
                      rerank=lambda q, texts: [1.0 if "ventilat" in t else 0.0 for t in texts])
        self.assertEqual(r.mode, "hybrid_rerank")
        self.assertEqual(r.search("brake software", k=1)[0]["id"], "C")


if __name__ == "__main__":
    unittest.main()
