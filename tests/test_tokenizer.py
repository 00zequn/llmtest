import pytest

from tokenizer import BasicTokenizer, RegexTokenizer


@pytest.fixture(params=[BasicTokenizer, RegexTokenizer])
def tokenizer(request):
    return request.param()


@pytest.mark.parametrize(
    "text", ["", "a", "中文🙂", "can't\t停  1234!\r\n\0", "é e\u0301"]
)
def test_round_trip(tokenizer, text):
    assert tokenizer.encode(text) == list(text.encode("utf-8"))
    tokenizer.train("中文中文 can't can't 123 123")
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_merge_order_and_vocab_limit(tokenizer):
    # ab 出现三次，合并后 (ab, c) 出现两次。
    tokenizer.train("abcabcab", max_vocab_size=258, min_frequency=1)
    assert tokenizer.merges == {(97, 98): 256, (256, 99): 257}
    assert tokenizer.encode("abcabx") == [257, 256, ord("x")]
    assert tokenizer.decode([257, 256]) == "abcab"


def test_overlapping_pairs(tokenizer):
    tokenizer.train("aaaaa", min_frequency=4)
    assert tokenizer.encode("aaaaa") == [256, 256, ord("a")]


@pytest.mark.parametrize("text", ["", "x", "abc"])
def test_no_frequent_pairs(tokenizer, text):
    tokenizer.train(text)
    assert len(tokenizer.vocab) == 256
    assert tokenizer.encode(text) == list(text.encode())


def test_compression_on_unseen_sentence(tokenizer):
    tokenizer.train("今天学习分词，明天学习分词。hello world! hello world!")
    text = "hello 今天学习分词🙂"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8"))


def test_regex_chunk_boundaries():
    tokenizer = RegexTokenizer()
    tokenizer.train("abc1234!abc1234!")
    ids = tokenizer.encode("abc1234!")
    assert [tokenizer.vocab[i] for i in ids] == [b"abc", b"123", b"4", b"!"]


def test_special_tokens():
    tokenizer = RegexTokenizer()
    tokenizer.register_special_tokens({"<|a|>": 500, "<|b|>": 501})
    text = "x<|a|><|b|>"
    with pytest.raises(AssertionError):
        tokenizer.encode(text)
    assert tokenizer.encode(text, allowed_special="none") == list(text.encode())
    assert tokenizer.encode(text, allowed_special={"<|a|>"}) == [
        ord("x"),
        500,
        *b"<|b|>",
    ]
    ids = tokenizer.encode(text, allowed_special="all")
    assert ids == [ord("x"), 500, 501]
    assert tokenizer.decode(ids) == text


def test_save_load(tokenizer, tmp_path):
    tokenizer.train("abcabc")
    tokenizer.save(str(tmp_path / "bpe"))
    restored = type(tokenizer)()
    restored.load(str(tmp_path / "bpe.model"))
    ids = tokenizer.encode("abc🙂")
    assert restored.encode("abc🙂") == ids
    assert restored.decode(ids) == "abc🙂"


def test_saved_vocab_displays_whole_token(tokenizer, tmp_path):
    tokenizer.train("abab")
    tokenizer.save(str(tmp_path / "bpe"))
    lines = (tmp_path / "bpe.vocab").read_text(encoding="utf-8").splitlines()
    assert "[a][b] -> [ab] 256" in lines


def test_restore_regex_settings(tmp_path):
    tokenizer = RegexTokenizer(pattern=r"\w+|\W+")
    tokenizer.train("abc123!abc123!")
    tokenizer.register_special_tokens({"<|end|>": 500})
    tokenizer.save(str(tmp_path / "custom"))
    restored = RegexTokenizer()
    restored.load(str(tmp_path / "custom.model"))
    text = "abc123<|end|>"
    ids = tokenizer.encode(text, allowed_special="all")
    assert restored.encode(text, allowed_special="all") == ids
    assert restored.decode(ids) == text


def test_nested_model_path(tokenizer, tmp_path):
    folder = tmp_path / "分词器" / "实验 1"
    tokenizer.train("你好你好")
    tokenizer.save(folder / "bpe.v1")
    assert (folder / "bpe.v1.vocab").read_text(encoding="utf-8")
    restored = type(tokenizer)()
    restored.load(folder / "bpe.v1.model")
    assert restored.vocab == tokenizer.vocab
    assert restored.merges == tokenizer.merges


def test_model_file_errors(tmp_path):
    tokenizer = RegexTokenizer()
    with pytest.raises(ValueError, match=r"\.model"):
        tokenizer.load(tmp_path / "bpe.vocab")
    model = tmp_path / "bpe.model"
    with pytest.raises(FileNotFoundError):
        tokenizer.load(model)
    model.write_text("mybpe v2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mybpe v2"):
        tokenizer.load(model)
