import unicodedata
from abc import ABC, abstractmethod
from itertools import pairwise
from pathlib import Path


def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for pair in pairwise(ids):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i < len(ids) - 1 and ids[i+1] == pair[1]:
            newids.append(idx)
            i+=2
        else:
            newids.append(ids[i])
            i+=1
    return newids

def replace_control_characters(s: str):
    chars = []
    for ch in s:
        if unicodedata.category(ch)[0] != "C":
            chars.append(ch)
        else:
            chars.append(f"\\u{ord(ch):04x}")
    return "".join(chars)

def render_token(t: bytes):
    s = t.decode("utf-8", errors="replace")
    s = replace_control_characters(s)
    return s



class Tokenizer(ABC):
    def __init__(self):
        self.merges = {}
        self.pattern = ""
        self.special_tokens = {}
        self.vocab = self._build_vocab()
    
    @abstractmethod
    def encode(self, text):
        """文本转为ID"""
        
    @abstractmethod
    def train(self, text, max_vocab_size: int | None=None, min_frequency: int | None = None, verbose=False):
        """训练获取词表, max_vocab_size是最大词表个数，min_frequency是最小频率树"""

    @abstractmethod
    def decode(self, ids):
        """解码ID，获取字符串"""

    def _build_vocab(self):
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0]+vocab[p1]  #bytes的操作形式类似str，可以用+做拼接
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

    def save(self, file_prefix: str | Path):
        """按路径前缀保存 .model 和 .vocab，自动创建父目录。"""
        prefix = Path(file_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        model_file = Path(f"{prefix}.model")
        vocab_file = Path(f"{prefix}.vocab")
        with model_file.open("w", encoding="utf-8") as f:
            f.write("mybpe v1\n")
            f.write(f"{self.pattern}\n")
            f.write(f"{len(self.special_tokens)}\n")
            f.writelines(f"{special} {idx}\n" for special, idx in self.special_tokens.items())
            f.writelines(f"{idx1} {idx2}\n" for idx1, idx2 in self.merges)
        invert_merges = {idx: pair for pair, idx in self.merges.items()}
        with vocab_file.open("w", encoding="utf-8") as f:
            for idx, token in self.vocab.items():
                s = render_token(token)
                if idx in invert_merges:
                    idx0, idx1 = invert_merges[idx]
                    s0 = render_token(self.vocab[idx0])
                    s1 = render_token(self.vocab[idx1])
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
                else:
                    f.write(f"[{s}] {idx}\n")

    def load(self, model_file: str | Path):
        """从 .model 文件恢复分词器，无需读取 .vocab。"""
        model_file = Path(model_file)
        if model_file.suffix != ".model":
            raise ValueError(f"模型文件必须以 .model 结尾，收到 {model_file}")
        merges = {}
        special_tokens = {}
        idx = 256
        with model_file.open("r", encoding="utf-8") as f:
            version = f.readline().strip()
            if version != "mybpe v1":
                raise ValueError(f"不支持的模型版本 {version!r}")
            self.pattern = f.readline().rstrip("\n")
            num_special = int(f.readline().strip())
            for _ in range(num_special):
                special, special_idx = f.readline().rstrip("\n").rsplit(" ", 1)
                special_tokens[special] = int(special_idx)

            for line in f:
                idx1, idx2 = map(int, line.split())
                merges[(idx1, idx2)] = idx
                idx += 1
        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = self._build_vocab()
