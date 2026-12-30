"""MinHash near-duplicate detection, extending the Phase 1 filter (LID + S_lexicon)
with dedup for Phase 2's larger-scale generation (E6/E9)."""
from datasketch import MinHash, MinHashLSH

NUM_PERM = 64
SHINGLE_K = 5


def _shingles(text: str, k: int = SHINGLE_K):
    toks = text.lower().split()
    if len(toks) < k:
        return [" ".join(toks)] if toks else []
    return [" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)]


def make_minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    for sh in _shingles(text):
        m.update(sh.encode("utf-8"))
    return m


class DedupIndex:
    """Incremental near-duplicate filter: call is_duplicate(text) in generation order;
    non-duplicates are inserted into the LSH index for future comparisons."""

    def __init__(self, threshold: float = 0.8):
        self.lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        self.n = 0

    def is_duplicate(self, text: str) -> bool:
        mh = make_minhash(text)
        hits = self.lsh.query(mh)
        if hits:
            return True
        key = f"doc{self.n}"
        self.lsh.insert(key, mh)
        self.n += 1
        return False
