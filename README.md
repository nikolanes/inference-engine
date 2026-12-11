# Qwen2.5 Inference Engine

A simple inference engine for the [Qwen2.5-0.5B base model](https://huggingface.co/Qwen/Qwen2.5-0.5B). It loads pretrained weights from a Safetensors file and implements the decoder, tokenizer and generation loop. A benchmark comparing naive greedy decoding with decoding that uses KV caching is presented.

## Quick start

Use Python 3.11 or newer.

```sh
git clone https://github.com/nikolanes/inference-engine.git
cd inference-engine
python -m pip install -e .
python scripts/download\\\_model.py
```

The script saves the model weights and other configuration to `models/Qwen2.5-0.5B/`.

## A simple script to test generation

Run this Python example from the repo root. It uses greedy decoding with KV caching enabled.

```python
from pathlib import Path

import torch
from transformers import AutoTokenizer

from qwen\\\_engine.config import ModelConfig
from qwen\\\_engine.generation import generate\\\_greedy\\\_cached
from qwen\\\_engine.model import QwenModel
from qwen\\\_engine.weights import load\\\_model\\\_weights

model\\\_dir = Path("models/Qwen2.5-0.5B")
tokenizer = AutoTokenizer.from\\\_pretrained(model\\\_dir)
model = QwenModel(ModelConfig.load(model\\\_dir / "config.json"))
load\\\_model\\\_weights(model, str(model\\\_dir / "model.safetensors"))

prompt = "The capital of France is"
input\\\_ids = tokenizer(prompt, return\\\_tensors="pt").input\\\_ids
with torch.inference\\\_mode():
    result\\\_ids = generate\\\_greedy\\\_cached(model, input\\\_ids, max\\\_new\\\_tokens=2)

output\\\_ids = result\\\_ids\\\[0, input\\\_ids.shape\\\[1]:]
print(tokenizer.decode(output\\\_ids, skip\\\_special\\\_tokens=True).strip())
```

The script prints `Paris.` Increase the field `max\\\_new\\\_tokens` for a longer output. For a single prompt, `generate\\\_sampled\\\_cached` also supports temperature, top-k and top-p sampling. Pass `eos\\\_token\\\_id=tokenizer.eos\\\_token\\\_id` to stop sampling when the model emits its end-of-sequence token.

## Compare cached and uncached decoding

```sh
python scripts/benchmark\\\_kv\\\_cache.py
```

The benchmark generates 100 tokens from the same prompt in each mode, running on 8 CPU threads. It reports whether the two outputs match, and the elapsed time and toks/s. For an AMD Ryzen 9 7900X running PyTorch 2.14.0, the result is presented below. The increase in throughput is **2.04×**.

|Decoding mode|Elapsed time|Generated tokens/s|
|-|-:|-:|
|Greedy, full sequence each step|16.032 s|6.24|
|Greedy, KV cache enabled|7.858 s|12.73|

## Implementation

|Component|Files|
|-|-|
|Transformer block, full decoder|[model.py](src/qwen_engine/model.py)|
|Causal attention (GQA) with the option to enable KV caching|[attention.py](src/qwen_engine/attention.py)|
|RoPE with simple caching, RMSNorm and SwiGLU FFN|[rope.py](src/qwen_engine/rope.py) and [layers.py](src/qwen_engine/layers.py)|
|Greedy decoding and decoding with sampling (temperature, top\_k, top\_p)|[generation.py](src/qwen_engine/generation.py)|
|A copy of the original Qwen2.5 tokenizer, with only basic functionalities|[tokenizer.py](src/tokenizer/tokenizer.py)|

## Tests

Install pytest and run the attention and normalization tests, WITHOUT downloading model weights.

```sh
python -m pip install pytest
python -m pytest -q tests/test\\\_attn.py tests/test\\\_layers.py
```

After downloading the checkpoint, all of the tests can be run with the following command. The model and generation comparisons print the maximum logit difference and exact token matches against the (original) HuggingFace implementation.

```sh
python -m pytest -s
```

