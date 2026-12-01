import numpy as np


def merge_pair(ids: np.ndarray, pair: tuple[int, int], token: int
               ) -> np.ndarray:
    left, right = pair
    hits = np.flatnonzero((ids[:-1] == left) & (ids[1:] == right))
    accepted = []
    last = -2
    for hit in hits.tolist():
        if hit > last + 1:
            accepted.append(hit)
            last = hit
    starts = np.array(accepted, dtype=np.int64)
    merged = ids.copy()
    merged[starts] = token
    return np.delete(merged, starts + 1)


class BpeCodec:
    def __init__(self, text: str, merges: int) -> None:
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}
        self.pieces = list(self.chars)
        self.merges: list[tuple[int, int]] = []
        ids = self.base_ids(text)
        for _ in range(merges):
            size = len(self.pieces)
            counts = np.bincount(ids[:-1] * size + ids[1:])
            best = int(counts.argmax())
            if counts[best] < 2:
                break
            pair = (best // size, best % size)
            ids = merge_pair(ids, pair, size)
            self.merges.append(pair)
            self.pieces.append(self.pieces[pair[0]] + self.pieces[pair[1]])

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    def base_ids(self, text: str) -> np.ndarray:
        return np.array([self.index[c] for c in text], dtype=np.int64)

    def encode(self, text: str) -> list[int]:
        ids = self.base_ids(text)
        for offset, pair in enumerate(self.merges):
            ids = merge_pair(ids, pair, len(self.chars) + offset)
        return ids.tolist()

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces[i] for i in ids)
