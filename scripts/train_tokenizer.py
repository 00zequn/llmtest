"""在项目根目录运行 PYTHONPATH=src uv run python scripts/train_tokenizer.py。"""

import argparse
from pathlib import Path

from tokenizer import RegexTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="从 UTF-8 文本训练并保存 BPE 分词器")
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/train.txt")
    parser.add_argument("--vocab-size", type=int, default=4096, help="词表大小上限")
    parser.add_argument(
        "--output-dir", type=Path, help="保存 tokenizer.model 和 tokenizer.vocab 的目录"
    )
    args = parser.parse_args()
    if args.vocab_size < 256:
        parser.error("--vocab-size 不能小于 256")
    if not args.input.is_file():
        parser.error(f"找不到训练文件 {args.input}，请使用 --input 指定语料")

    output_dir = (
        args.output_dir or ROOT / "artifacts/tokenizers" / f"bpe_{args.vocab_size}"
    )
    text = args.input.read_text(encoding="utf-8")
    tokenizer = RegexTokenizer()
    tokenizer.train(text, max_vocab_size=args.vocab_size)
    tokenizer.save(output_dir / "tokenizer")
    print(
        f"实际词表大小为 {len(tokenizer.vocab)}，模型已保存至 {output_dir / 'tokenizer.model'}"
    )


if __name__ == "__main__":
    main()
