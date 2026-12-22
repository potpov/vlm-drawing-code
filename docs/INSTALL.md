# Install

Everything here was read off the environments the paper's runs actually used, not inferred from
the requirements files. Where the two disagreed, the environment won and the file was corrected.

## The short version

| you want to | environment | command |
|---|---|---|
| generate or inspect data | `whiteboardai` | `conda env create -f environment.yml` |
| run SFT | `whiteboardai` | same, plus a GPU |
| run the benchmark | `whiteboardai-eval` | `conda env create -f environment-eval.yml` |
| run on-policy distillation | container | `docker build -f containers/Dockerfile.train .` |

Then, in each one: `pip install -e .`

## Why there is more than one

The three stages of the project ran on three different stacks. This is not tidiness after the
fact — it is what the machines had:

| stage | where it ran | python | torch | key pins |
|---|---|---|---|---|
| data generation, SFT | host conda env | 3.10 | 2.8.0+cu128 | trl 0.24.0, peft 0.15.2, no vLLM |
| on-policy distillation | container | 3.12 | 2.11.0+cu130 | vLLM 0.20.1, trl from main, peft 0.19.1 |
| benchmark | container | 3.12 | 2.11.0+cu130 | vLLM 0.20.1 |

The split between the first row and the other two is forced, not chosen: **vLLM 0.20.1 hard-pins
`torch==2.11.0`** (and `torchvision==0.26.0`, `torchaudio==2.11.0`), while the SFT stack sits on
torch 2.8.0. Put them in one environment and pip reports `ResolutionImpossible`.

The split between rows two and three is *not* forced. The distillation image carries vLLM, trl,
peft, bitsandbytes and deepspeed together on torch 2.11, so one environment can run both
distillation and the benchmark. `requirements/distill.txt` is exactly `requirements/eval.txt`
plus the four training packages, which is why it can extend it directly.

## The files

```
environment.yml            conda: python 3.10 + libcairo + torch 2.8 + requirements/train.txt
environment-eval.yml       conda: python 3.12 + libcairo + requirements/eval.txt
requirements/datagen.txt   CPU-only: the dataset factory and the scorers
requirements/train.txt     + SFT      (extends datagen.txt)
requirements/eval.txt      the benchmark — STANDALONE, pulls its own torch through vLLM
requirements/distill.txt   + distillation  (extends eval.txt)
containers/Dockerfile.eval      the benchmark image
containers/Dockerfile.train     the distillation image
```

`requirements/eval.txt` deliberately does **not** include `datagen.txt`: that file pins torch
2.8.0, which vLLM would immediately contradict. The shared packages are therefore listed twice,
at the versions each environment really had — they differ (numpy 1.26 vs 2.2, datasets 3.6 vs
4.8, pillow 11 vs 12, and so on), so a single shared list would have to be wrong somewhere.

## System packages

Scoring rasterizes every prediction through cairo, so the native libraries are not optional, and
**a font must be installed**: without one, any task that renders SVG `<text>` draws nothing and
scores zero for a reason that looks exactly like a model failure.

```bash
sudo apt-get install libcairo2 libpango-1.0-0 libpangocairo-1.0-0 \
                     libgdk-pixbuf-2.0-0 fonts-dejavu-core
```

Both conda environments pull these from conda-forge instead (`cairo`, `pixman`, `freetype`,
`fontconfig`, `font-ttf-dejavu-sans-mono`), so on conda you do not need the apt line.

## Two things pip will not install for you

**flash-attn** compiles against the torch already present and imports it at build time, so it
cannot go in a `pip install -r` pass:

```bash
pip install flash-attn==2.8.3 --no-build-isolation
```

It is optional. Without it the code falls back to sdpa on its own and prints that it did.
Gemma 4 uses sdpa in any case — its head_dim of 512 is past what FlashAttention 2 supports.

**The pinned trl for distillation** is installed last and with `--no-deps`, because pip's
resolver would otherwise put a released trl back in its place. `containers/Dockerfile.train`
does this; see its header for how the commit was recovered.

## Checking the install

```bash
python -c "import whiteboard; print(whiteboard.__file__)"
whiteboard-generate --help
```

In the eval environment, additionally:

```bash
python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"
# expect 2.11.0+cu130 (or another cu13 build) and 0.20.1
```

If torch prints 2.8.0 there, something installed `requirements/datagen.txt` into the eval
environment; rebuild it from `environment-eval.yml` alone.

## Known rough edges

- The conda path for the eval environment resolves, but the paper's benchmark numbers came from
  `containers/Dockerfile.eval`. If a resolve fights your CUDA, use the image.
- `deepspeed` is deliberately absent from `requirements/train.txt`. accelerate's
  `is_deepspeed_available()` is only a package check, so merely having it installed makes every
  Trainer init import it, which fails without a CUDA toolkit. QLoRA needs no parameter sharding.
  Install it yourself only for ZeRO-3, and see `configs/accelerate/accelerate_zero3.yaml`.
