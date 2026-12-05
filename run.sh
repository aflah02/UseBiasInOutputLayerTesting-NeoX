#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
profile=${1:?supply cpu or gpu}
image=${GPT_NEOX_IMAGE:-gpt-neox:te}
case "$profile" in
    cpu) devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=) ;;
    gpu) devices=(--gpus "\"device=${GPU_DEVICES:-0,1}\"") ;;
    *) echo "usage: bash $0 cpu|gpu" >&2; exit 2 ;;
esac
mkdir -p "$suite/runs"
run_dir=$(mktemp -d "$suite/runs/$profile-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "$run_dir"
git -C "$repo" rev-parse HEAD upstream/main > "$run_dir/commits.txt"
git -C "$repo" diff HEAD -- tools/ckpts tests/unit/test_output_layer_bias.py > "$run_dir/converter-changes.patch"
docker image inspect --format '{{.Id}}' "$image" > "$run_dir/image.txt"
mounts=()
if [[ -n ${OUTPUT_BIAS_HF_DEPS:-} ]]; then
    mounts+=(--volume "$OUTPUT_BIAS_HF_DEPS:/deps:ro")
fi
if [[ -n ${OUTPUT_BIAS_MAMBA_DEPS:-} ]]; then
    mounts+=(--volume "$OUTPUT_BIAS_MAMBA_DEPS:/mamba:ro")
fi
runtime_user="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *rootless* ]]; then
    runtime_user=0:0
fi
status=0
docker run --rm --network none --shm-size=512m --user "$runtime_user" "${devices[@]}" \
    "${mounts[@]}" --volume "$repo:/checkout:ro" --volume "$run_dir:/results" \
    --workdir /checkout --entrypoint bash --env HOME=/tmp --env PYTHONPATH=/checkout:/deps \
    --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 --env TOKENIZERS_PARALLELISM=false \
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env GIT_CONFIG_VALUE_0=/checkout \
    --env NCCL_SOCKET_IFNAME=lo --env GLOO_SOCKET_IFNAME=lo --env NCCL_IB_DISABLE=1 \
    --env NCCL_P2P_DISABLE=1 --env NCCL_SHM_DISABLE=1 --env NCCL_CUMEM_ENABLE=0 \
    "$image" logs/use_bias_in_output_layer_testing/inside.sh "$profile" \
    > "$run_dir/console.log" 2>&1 || status=$?
echo "$status" > "$run_dir/exit-code.txt"
tail -20 "$run_dir/console.log"
exit "$status"
