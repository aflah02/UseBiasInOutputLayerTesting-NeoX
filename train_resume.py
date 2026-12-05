"""Train and resume a small NeoX LM at TP=2, then check the Transformer Engine head."""

import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from megatron import training
from megatron.checkpointing import do_forward_pass, save_checkpoint
from megatron.initialize import initialize_megatron
from megatron.model.transformer import ParallelLinear, ParallelLinearPipe
from megatron.neox_arguments import NeoXArgs
from megatron.utils import Timers


def make_args(resume=False):
    config = dict(
        global_num_gpus=2, model_parallel_size=2, pipe_parallel_size=0,
        num_layers=2, hidden_size=64, num_attention_heads=4,
        seq_length=16, max_position_embeddings=16, pos_emb="rotary",
        attention_config=[[["global"], "all"]], no_weight_tying=True,
        use_bias_in_output_layer=True, tokenizer_type="CharLevelTokenizer",
        attention_dropout=0., hidden_dropout=0., precision="fp32",
        checkpoint_activations=False, partition_activations=False,
        scaled_upper_triang_masked_softmax_fusion=False, scaled_masked_softmax_fusion=False,
        bias_gelu_fusion=False, bias_dropout_fusion=False, layernorm_fusion=False,
        rope_fusion=False, train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=1,
        optimizer={"type": "Adam", "params": {"lr": 0.002}},
        zero_optimization={"stage": 0}, weight_decay=0., lr_decay_style="constant",
        seed=1234, train_iters=2, use_wandb=False, user_script="train.py",
        data_path="synthetic", save="/tmp/output-bias-ckpt", checkpoint_factor=1,
    )
    if resume:
        config["load"] = config["save"]
    args = NeoXArgs.from_dict(config)
    args.configure_distributed_args()
    args.build_tokenizer()
    return args


def head(engine):
    return next(layer.final_linear for layer in engine.module.modules()
                if isinstance(layer, ParallelLinearPipe))


def train_step(args, components, step):
    engine, optimizer, scheduler = components
    args.iteration = step - 1
    generator = torch.Generator().manual_seed(1000 + step)
    tokens = torch.randint(0, 512, (2, args.seq_length + 1), generator=generator)
    metrics, skipped = training.train_step(
        args, Timers(False, None, None), iter([{"text": tokens}]),
        engine, optimizer, scheduler,
    )
    loss = metrics["lm_loss"].item()
    assert math.isfinite(loss) and not skipped and engine.global_steps == step
    return loss


def check_te_head(args):
    args.te_columnparallel = True
    layer = ParallelLinear(args, parallel_output=True)
    rank = dist.get_rank()
    linear = layer.final_linear
    local_vocab = args.padded_vocab_size // dist.get_world_size()
    assert linear.bias.shape == (local_vocab,) and torch.count_nonzero(linear.bias) == 0
    device = linear.weight.device
    generator = torch.Generator().manual_seed(53)
    # Exact binary fractions isolate sharding and bias addition across GEMM math modes.
    def samples(*shape):
        return torch.randint(-8, 9, shape, generator=generator).to(device=device, dtype=torch.float32) / 8

    x = samples(2, 16, args.hidden_size)
    weight = samples(args.padded_vocab_size, args.hidden_size)
    bias = samples(args.padded_vocab_size)
    grad = samples(2, 16, args.padded_vocab_size)
    with torch.no_grad():
        linear.weight.copy_(weight.chunk(2)[rank])
        linear.bias.copy_(bias.chunk(2)[rank])
    x.requires_grad_(True)
    out, extra = layer(x)
    assert extra is None
    expected = torch.nn.functional.linear(x.detach(), weight, bias).chunk(2, dim=-1)[rank]
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    out.backward(grad.chunk(2, dim=-1)[rank].contiguous())
    torch.testing.assert_close(linear.bias.grad, grad.sum((0, 1)).chunk(2)[rank], rtol=0, atol=0)
    torch.testing.assert_close(x.grad, grad @ weight, rtol=0, atol=0)
    return (out - expected).abs().max().item()


def main():
    args = make_args()
    initialize_megatron(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = dist.get_rank()
    original = training.setup_model_and_optimizer(args)[:3]
    engine = original[0]
    engine.train()
    bias = head(engine).bias
    assert bias.shape == (args.padded_vocab_size // 2,) and torch.count_nonzero(bias) == 0
    first_loss = train_step(args, original, step=1)
    after_first = bias.detach().clone()
    assert after_first.abs().max().item() > 0
    logits = do_forward_pass(args, engine)
    save_checkpoint(args, 1, *original)
    next_loss = train_step(args, original, step=2)
    after_second = bias.detach().clone()
    assert not torch.equal(after_first, after_second)

    loaded_args = make_args(resume=True)
    resumed = training.setup_model_and_optimizer(loaded_args, iteration=1)[:3]
    assert loaded_args.iteration == 1
    restored = head(resumed[0]).bias.detach()
    torch.testing.assert_close(restored, after_first, rtol=0, atol=0)
    torch.testing.assert_close(do_forward_pass(loaded_args, resumed[0]), logits, rtol=0, atol=0)
    replay_loss = train_step(loaded_args, resumed, step=2)
    torch.testing.assert_close(restored, after_second, rtol=0, atol=0)
    assert math.isclose(replay_loss, next_loss, rel_tol=0, abs_tol=1e-7)
    report = dict(rank=rank, shard_size=bias.numel(), first_bias_update=after_first.abs().max().item(),
                  first_loss=first_loss, second_loss=next_loss, resumed_loss=replay_loss,
                  checkpoint_bias_exact=True, checkpoint_logits_exact=True, replay_bias_exact=True)
    result = Path(f"/results/training-rank{rank}.json")
    result.write_text(json.dumps(report, indent=2) + "\n")
    report["te_head_max_logit_error"] = check_te_head(args)
    result.write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
