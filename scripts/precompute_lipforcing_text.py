"""单独生成 LipForcing 文本条件，避免推理时 UMT5 与 14B 模型同时占显存。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        default=os.environ.get("LIPFORCING_DIR", "/opt/LipForcing"),
    )
    parser.add_argument(
        "--text-encoder",
        default=os.environ.get("LIPFORCING_TEXT_ENCODER"),
        required=os.environ.get("LIPFORCING_TEXT_ENCODER") is None,
    )
    parser.add_argument(
        "--output",
        default=os.environ.get(
            "LIPFORCING_TEXT_EMBEDS",
            "/opt/LipForcing/weights/text_emb.pt",
        ),
    )
    parser.add_argument("--prompt", default="a person talking")
    args = parser.parse_args()

    repo = Path(args.repo).absolute()
    inference_dir = repo / "scripts" / "inference"
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(inference_dir))

    import torch
    from _common import load_or_encode_text

    if not torch.cuda.is_available():
        raise RuntimeError("预计算 UMT5 文本条件需要 CUDA GPU。")
    namespace = SimpleNamespace(
        text_embeds_path=None,
        text_encoder_path=args.text_encoder,
        prompt=args.prompt,
    )
    embedding = load_or_encode_text(
        namespace,
        torch.device("cuda"),
        torch.bfloat16,
    )
    output = Path(args.output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embedding.detach().float().cpu(), output)
    print(f"saved {tuple(embedding.shape)} -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
