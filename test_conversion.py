"""Exercise the public checkpoint loaders and the converter's output tensors."""

import os
import runpy
import sys
from pathlib import Path

import pytest
import torch
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

from tools.ckpts.convert_hf_to_sequential import (
    convert_hf_to_sequential,
    shard_sequential_mp,
)


def add_output_bias(model):
    old_head = model.get_output_embeddings()
    head = torch.nn.Linear(old_head.in_features, old_head.out_features, bias=True)
    head.weight = old_head.weight
    with torch.no_grad():
        head.bias.copy_(torch.linspace(-2, 2, head.out_features))
    model.set_output_embeddings(head)
    return head.bias.detach().clone()


@pytest.mark.parametrize(
    "tied,biased",
    [(False, False), (False, True), (True, True)],
    ids=["untied-bias-off", "unused-bias", "tied-with-bias"],
)
def test_llama_cli_head_bias(tmp_path, monkeypatch, tied, biased):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    config = LlamaConfig(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_hidden_layers=1,
        tie_word_embeddings=tied,
    )
    model = LlamaForCausalLM(config)
    if biased:
        add_output_bias(model)
    model.save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(tmp_path)
    output = tmp_path / "output"
    script = (
        Path(__file__).resolve().parents[2] / "tools/ckpts/convert_hf_llama_to_neox.py"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--model",
            str(tmp_path),
            "--model_path",
            str(output),
            "--tp",
            "2",
        ],
    )
    if biased:
        message = (
            "requires no_weight_tying=True" if tied else r"did not load lm_head\.bias"
        )
        with pytest.raises(ValueError, match=message):
            runpy.run_path(str(script), run_name="__main__")
        assert not output.exists()
        return

    runpy.run_path(str(script), run_name="__main__")
    tag = (output / "latest").read_text()
    assert tag == "0" and (output / "tokenizer/tokenizer.json").is_file()
    for rank in range(2):
        shard = torch.load(output / tag / f"mp_rank_{rank:02}_model_states.pt")[
            "module"
        ]
        torch.testing.assert_close(
            shard["sequential.5.final_linear.weight"],
            model.lm_head.weight.chunk(2)[rank],
        )
        torch.testing.assert_close(
            shard["sequential.0.word_embeddings.weight"],
            model.model.embed_tokens.weight.chunk(2)[rank],
        )


def test_sequential_import_preserves_in_memory_bias():
    config = GPTNeoXConfig(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    source = GPTNeoXForCausalLM(config).eval()
    bias = add_output_bias(source)
    direct = {}
    convert_hf_to_sequential(source, direct)
    key = "sequential.5.final_linear.bias"
    torch.testing.assert_close(direct[key], bias)


def test_odd_vocab_padding_before_tensor_parallel_split():
    # Isolate the new bias from the pre-existing divisibility check in the weight path.
    key = "sequential.5.final_linear.bias"
    vocab = 51
    bias = torch.arange(vocab, dtype=torch.float16)
    shards = shard_sequential_mp(2, {key: bias})
    assert all(shard[key].shape == (128,) for shard in shards.values())
    joined = torch.cat([shards[rank][key] for rank in range(2)])
    torch.testing.assert_close(joined[:vocab], bias)
    assert torch.count_nonzero(joined[vocab:]) == 0


@pytest.mark.parametrize("sequential", [True, False], ids=["sequential", "pipeline"])
@pytest.mark.parametrize("biased", [False, True], ids=["bias-off", "bias-in-weights"])
def test_mamba_export_rejects_biased_head(tmp_path, monkeypatch, biased, sequential):
    from tools.ckpts import convert_neox_to_mamba_ssm as mamba

    if Path("/mamba").is_dir():
        # This CPU checkpoint conversion calls no selective scan kernels. Load the
        # wheel's optional CUDA functions lazily on the NVIDIA PyTorch nightly.
        monkeypatch.syspath_prepend("/mamba")
        previous_flags = sys.getdlopenflags()
        try:
            sys.setdlopenflags(os.RTLD_LAZY | os.RTLD_LOCAL)
            import mamba_ssm
        finally:
            sys.setdlopenflags(previous_flags)
    else:
        pytest.importorskip("mamba_ssm")
    from mamba_ssm.models.config_mamba import MambaConfig
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

    config = {
        "hidden_size": 16,
        "num_layers": 1,
        "model_parallel_size": 1,
        "tokenizer_type": "CharLevelTokenizer",
        "no_weight_tying": True,
        "norm": "rmsnorm",
    }
    block = MambaLMHeadModel(MambaConfig(d_model=16, n_layer=1, vocab_size=512))
    reference = block.backbone.layers[0].state_dict()
    weight = torch.arange(512 * 16, dtype=torch.float32).reshape(512, 16)
    bias = torch.linspace(-2, 2, 512)
    state = {
        "sequential.0.word_embeddings.weight": weight,
        "sequential.4.norm.scale": torch.ones(16),
        "sequential.5.final_linear.weight": weight,
    }
    if biased:
        state["sequential.5.final_linear.bias"] = bias
    for group in (
        "COLUMN_PARALLEL_LINEAR_KEYS",
        "ROW_PARALLEL_LINEAR_KEYS",
        "NORM_KEYS",
    ):
        for neox_key, target_key in mamba.ARCH[group].items():
            state[f"sequential.2.{neox_key}"] = reference[target_key]
    if sequential:
        torch.save({"module": state}, tmp_path / "mp_rank_00_model_states.pt")
    else:
        layers = {}
        for name, tensor in state.items():
            _, index, key = name.split(".", 2)
            layers.setdefault(int(index), {})[key] = tensor
        for index, layer in layers.items():
            torch.save(layer, tmp_path / f"layer_{index:02}-model_00-model_states.pt")

    if biased:
        with pytest.raises(NotImplementedError, match=r"final_linear\.bias"):
            mamba.convert(
                str(tmp_path),
                config,
                str(tmp_path),
                sequential=sequential,
                precision="fp32",
            )
        return
    model = mamba.convert(
        str(tmp_path), config, str(tmp_path), sequential=sequential, precision="fp32"
    )
    torch.testing.assert_close(model.lm_head.weight.detach().cpu(), weight)
    expected = torch.zeros_like(bias)
    actual = model.lm_head(torch.zeros(1, 16)).detach().flatten()
    torch.testing.assert_close(actual, expected)
