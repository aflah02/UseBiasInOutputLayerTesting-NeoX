# Output layer bias PR review

Reviewed `aflah02:use_bias_in_output_layer` at `fea577b` against `upstream/main` at `1a84247`. Commit [`27f096b`](https://github.com/aflah02/gpt-neox/commit/27f096b61602f37e1d3a504d9f291c9f969238be) fixes findings 1–4. The follow-up `4823bf9` inlines the HF loader check at the CLI call site. The two-rank training and checkpoint results below were recorded on the rebased commit before the converter fixes.

## Converter fixes

| Finding | Original failure | Behavior after the fix |
| --- | --- | --- |
| 1. HF to sequential | Loading a saved custom `embed_out.bias` through `GPTNeoXForCausalLM` discarded it. The largest logit error in the fixture was 2.0. | The loader inspects `unexpected_keys` and rejects the checkpoint when it finds `embed_out.bias`. The CLI tests verify the saved output weight for a single-file biasless checkpoint with an unrelated unused tensor, and reject a sharded checkpoint containing `embed_out.bias`. [Inline loader change and CLI tests](runs/cpu-20261205T115516Z-WGM81w/converter-changes.patch) |
| 2. Mamba export | The exporter silently omitted the bias. All 512 logits for zero hidden states differed from the source. | The exporter rejects `use_bias_in_output_layer=True` before building the target model. It also checks the actual head tensors, which catches biased sequential and pipeline checkpoints when the supplied YAML omits the flag. [Config check](https://github.com/aflah02/gpt-neox/blob/27f096b61602f37e1d3a504d9f291c9f969238be/tools/ckpts/convert_neox_to_mamba_ssm.py#L57) · [Checkpoint check](https://github.com/aflah02/gpt-neox/blob/27f096b61602f37e1d3a504d9f291c9f969238be/tools/ckpts/convert_neox_to_mamba_ssm.py#L261) |
| 3. Llama import | The tied-embedding path returned before checking for `lm_head.bias`. | A tied source with a bias raises the same untied-weights requirement as NeoX validation. The CLI also inspects the HF loader's unused keys and rejects lost biases before writing output. An untied model whose loader preserves its bias can export it to NeoX. [Importer](https://github.com/aflah02/gpt-neox/blob/27f096b61602f37e1d3a504d9f291c9f969238be/tools/ckpts/convert_hf_llama_to_neox.py#L8) |
| 4. Llama unit test | The fixture lacked `tie_word_embeddings`, raising `AttributeError` before the sharding assertions ran. | The fixture explicitly sets `tie_word_embeddings=False`. A separate test checks tied embeddings with and without the bias. [Unit tests](https://github.com/aflah02/gpt-neox/blob/27f096b61602f37e1d3a504d9f291c9f969238be/tests/unit/test_output_layer_bias.py#L270) |

The final CPU suite ran **25 cases, with 24 passes and 1 failure**. Two HF CLI cases exercise real checkpoint reads and conversion, using a temporary single-rank template in place of DeepSpeed setup. The additional Llama CLI and Mamba checks cover the on-disk paths, including both Mamba checkpoint layouts. The single failure is the inherited odd-vocabulary padding issue described below. [Final CPU log](runs/cpu-20261205T115516Z-WGM81w/console.log) · [Final JUnit report](runs/cpu-20261205T115516Z-WGM81w/tests.xml)

The earlier post-fix CPU run had **32 passes and 1 failure**. All 18 repository tests in the run passed. The CLI controls verified both saved shards from tied and untied biasless Llama checkpoints, and the rejection cases verified that neither wrote an output directory. The sole failure reproduced the inherited padding limitation described below. [Post-fix CPU log](runs/cpu-20261205T114405Z-9uCYEe/console.log) · [JUnit report](runs/cpu-20261205T114405Z-9uCYEe/tests.xml) · [Tested changes](runs/cpu-20261205T114405Z-9uCYEe/converter-changes.patch)

The original CPU review suite recorded **14 passes and 5 failures**. Its fixtures used custom biased HF heads and a one-layer Mamba checkpoint. [Original CPU log](runs/cpu-20261205T110118Z-BXGnEP/console.log) · [Original JUnit report](runs/cpu-20261205T110118Z-BXGnEP/tests.xml)

**Inherited padding limitation.** A length-50 bias splits correctly into two 128-element shards. A length-51 bias raises `AssertionError` because the sharder checks divisibility using the original length after padding. The weight path on `upstream/main` has the same restriction. [Bias sharding](https://github.com/aflah02/gpt-neox/blob/27f096b61602f37e1d3a504d9f291c9f969238be/tools/ckpts/convert_hf_to_sequential.py#L180) · [Weight sharding](https://github.com/aflah02/gpt-neox/blob/27f096b61602f37e1d3a504d9f291c9f969238be/tools/ckpts/convert_hf_to_sequential.py#L225)

## Training and checkpoint results

Two H100 PCIe GPUs trained a two-layer FP32 NeoX model with a 512-token vocabulary and 256 bias values per rank. Both shards started at zero and changed after an Adam step. A fresh engine restored the exact bias values and evaluation logits from the step-one checkpoint. Replaying step two reproduced both the loss (`6.447544574737549`) and the bias tensor on each rank. [Rank 0](runs/gpu-20261205T105833Z-YIUyi3/training-rank0.json) · [Rank 1](runs/gpu-20261205T105833Z-YIUyi3/training-rank1.json)

The Transformer Engine output head also matched an unsharded PyTorch linear projection exactly for local logits, local bias gradients, and the all-reduced input gradient. The comparison uses binary fractions so different GEMM rounding rules cannot mask a sharding error. The GPU runner uses generated tokens and exercises the NeoX training and checkpoint APIs. [GPU test](train_resume.py) · [GPU log](runs/gpu-20261205T105833Z-YIUyi3/console.log)

## Reproduce

Run the harness from the GPT-NeoX checkout with this repository cloned under `logs/use_bias_in_output_layer_testing`. To reproduce the final suite from a fresh checkout, apply its recorded patch to the published NeoX revision.

```bash
git clone --origin upstream https://github.com/EleutherAI/gpt-neox.git
cd gpt-neox
git fetch https://github.com/aflah02/gpt-neox.git use_bias_in_output_layer
git switch --detach 27f096b61602f37e1d3a504d9f291c9f969238be
git clone https://github.com/aflah02/UseBiasInOutputLayerTesting-NeoX.git logs/use_bias_in_output_layer_testing
git apply logs/use_bias_in_output_layer_testing/runs/cpu-20261205T115516Z-WGM81w/converter-changes.patch
```

The recorded environment used the local `gpt-neox:te` image, PyTorch `2.3.0a0+ebedce2`, DeepSpeed `0.16.5+91d1c55b`, Transformer Engine `1.12.0`, and the repository-pinned Transformers `4.51.3`. Each invocation creates a fresh directory under `runs/` with its Git revisions, image ID, log and exit code. Pytest also writes JUnit XML. The CPU profile returns a nonzero status when it reproduces a review finding. [Runner](run.sh) · [Converter tests](test_conversion.py)

The following prepares the Transformers overlay for the recorded Python 3.10 image. An image which already contains the pinned packages can run without this overlay.

```bash
deps_dir=$(mktemp -d)
uv pip install --no-deps --python-version 3.10 --target "$deps_dir/hf" \
  transformers==4.51.3 tokenizers==0.21.1 huggingface-hub==0.30.2
export OUTPUT_BIAS_HF_DEPS="$deps_dir/hf"
```

For the Mamba checkpoint checks, the runner can also mount an unpacked wheel. The following wheel matches the recorded image's Python version and C++ ABI. The test loads optional CUDA symbols lazily and performs checkpoint conversion and head evaluation on CPU.

```bash
wheel=mamba_ssm-1.2.2+cu122torch2.3cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
curl -fL "https://github.com/state-spaces/mamba/releases/download/v1.2.2/$wheel" -o "$deps_dir/$wheel"
python -m zipfile -e "$deps_dir/$wheel" "$deps_dir/mamba"
export OUTPUT_BIAS_MAMBA_DEPS="$deps_dir/mamba"
```

```bash
bash logs/use_bias_in_output_layer_testing/run.sh cpu
GPU_DEVICES=0,1 bash logs/use_bias_in_output_layer_testing/run.sh gpu
```
