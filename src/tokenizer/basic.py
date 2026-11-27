from curses import pair_content
from sre_parse import State

from base import Tokenizer, get_stats, merge

class BasicTokenizer(Tokenizer):
    def __init__(self):
        super().__init__()

    def train(self, text, max_vocab_size = None, min_frequency = None, verbose=False):
        assert max_vocab_size >= 256 or max_vocab_size is None 
        num_merges = max_vocab_size - 256 if max_vocab_size is not None else None
        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)
        merges = {}
        new_idx = 256
        vocab = {idx: bytes(idx) for idx in range(256)}
        while True:
            stats = get_stats(text_bytes)
            if not stats:
                print("[WARNING] vocab size too large")
                break
            pair = max(stats, key=stats.get)
            frequency = stats[pair]
            if max_vocab_size is not None and new_idx <= max_vocab_size and min_frequency is not None and frequency >= min_frequency:
                ids = merge(ids, pair, new_idx)
                merges[pair] = new_idx
                vocab[new_idx] = vocab[pair[0]] + vocab[pair[1]]
                new_idx += 1
            elif max_vocab_size is None and min_frequency is not None 