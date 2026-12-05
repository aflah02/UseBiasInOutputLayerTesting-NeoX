#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/use_bias_in_output_layer_testing
python -c 'from importlib.metadata import version; print({p: version(p) for p in ("torch", "deepspeed", "transformers", "transformer-engine")})'
if [[ $1 == cpu ]]; then
    python -m pytest -c tests/pytest.ini --rootdir=/checkout -p no:cacheprovider \
        --basetemp=/tmp/bias-tests --tb=short --junitxml=/results/tests.xml -q -ra \
        tests/unit/test_output_layer_bias.py tests/unit/test_convert_neox_to_hf_pipeline.py \
        "$suite/test_conversion.py"
else
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    # The trainer builds its dataset helper beside the source at startup.
    cd "$(mktemp -d)"
    cp -a /checkout/megatron .
    export PYTHONPATH="$PWD:$PYTHONPATH" GIT_DIR=/checkout/.git GIT_WORK_TREE=/checkout
    python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29500 \
        --nproc-per-node=2 "$suite/train_resume.py"
fi
