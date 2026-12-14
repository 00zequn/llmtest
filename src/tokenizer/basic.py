from .base import Tokenizer, get_stats, merge


class BasicTokenizer(Tokenizer):
    def __init__(self):
        super().__init__()

    def train(self, text, max_vocab_size: int | None = None, min_frequency: int | None = 2, verbose=False):
        assert  max_vocab_size is None or max_vocab_size >= 256
        assert min_frequency is None or  min_frequency >= 1
        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)
        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        while max_vocab_size is None or len(vocab) < max_vocab_size:
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=lambda p: stats[p])
            frequency = stats[pair]

            if min_frequency is not None and frequency < min_frequency:
                break

            idx = len(vocab)
            ids = merge(ids, pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

            if verbose:
                print(f"new_id={idx} | pair={pair} | frequency={frequency}")

        self.merges = merges
        self.vocab = vocab

    def decode(self, ids):
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        text = text_bytes.decode("utf-8", errors="replace")
        return text

    def encode(self, text):
        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)

        return ids