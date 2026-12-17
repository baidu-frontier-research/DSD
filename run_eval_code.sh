#!/bin/bash
# Generate, grade, and summarize responses on HumanEval(+), MBPP(+), and LiveCodeBench
# for checkpoint steps and an optional baseline. The avg@n metric estimates pass@1 from n samples.
#
# Usage
#   ./run_eval_code.sh --ckpt-dir <experiment_dir> [--steps 25,50,75|all] \
#                      [--benchmarks humaneval,mbpp,lcb] \
#                      [--base-model <path>|auto] [--base-only] \
#                      [--n 4] [--tp 1] [--shards <k>] [--max-tokens 4096] \
#                      [--repetition-penalty 1.0] [--gpus 0] [--lcb-release v6] \
#                      [--grade-jobs 4] [--grade-workers-cap 16] [--lcb-memory-gb 16] \
#                      [--thinking] [--force]
#
# Evaluate an existing model
#   ./run_eval_code.sh --base-only --base-model /path/to/model
#
# Each group of --tp GPUs runs one vLLM instance at a time. Work is assigned to GPU groups
# in round-robin order by model and shard. With eight GPUs and --tp 1, each group handles
# one eighth of a baseline's problems by default. Each job loads the model once and generates
# all samples for its benchmark prompts in one vLLM call using SamplingParams(n=...).
#
# Options
#   --steps        Comma- or space-separated checkpoint steps. Defaults to all global_step_* directories.
#   --benchmarks   Choose from humaneval, mbpp, and lcb.
#   --n            Samples per problem. Defaults to 4 (avg@4).
#   --repetition-penalty  Sampling penalty for repeated tokens. Defaults to 1.0.
#   --tp           Tensor parallel size, in GPUs per vLLM instance. Defaults to 1.
#   --shards       Shards per model. Defaults to the GPU group count. Use --force when changing this value.
#   --base-model   Baseline path or model name under MODEL_LINK_TARGET, or auto to infer it
#                  from the checkpoint directory name. The baseline appears as base in the summary.
#   --base-only    Evaluate only the baseline. You can omit --steps and, with an explicit model, --ckpt-dir.
#   --grade-jobs   Maximum number of models graded in parallel. Defaults to 4. Jobs share the CPU cores.
#   --grade-workers-cap  Maximum grading workers per model. Defaults to 16.
#   --lcb-memory-gb      Address space limit per LiveCodeBench test process. Defaults to 16 GiB.
#   --thinking     Enable thinking in the chat template. Disabled by default.
#   --force        Regenerate responses and rerun grading. By default, existing results are reused.
#
# code_eval/scripts/eval_code.py sets temperature=0.7 and top_p=0.95.
# Results go to code_eval/eval_results/<checkpoint_or_baseline_name>/<base|global_step_N>/.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_EVAL_DIR="${REPO_ROOT}/code_eval"
DRIVER="${CODE_EVAL_DIR}/scripts/eval_code.py"
LCB_DATA_DIR="${CODE_EVAL_DIR}/coding/LiveCodeBench/code_generation_lite"
PYTHON="${PYTHON:-python3}"
MODEL_LINK_TARGET="${MODEL_LINK_TARGET:-$REPO_ROOT/models}"

CKPT_DIR=""
STEPS="all"
BENCHMARKS="humaneval,mbpp,lcb"
BASE_MODEL=""
BASE_ONLY=0
N_SAMPLES=4
TP=1
SHARDS=""
MAX_TOKENS=4096
REPETITION_PENALTY=1.0
GPUS="${CUDA_VISIBLE_DEVICES:-0}"
LCB_RELEASE="v6"
GRADE_JOBS=4
GRADE_WORKERS_CAP=16
LCB_MEMORY_GB=16
ENABLE_THINKING=0
FORCE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --ckpt-dir)     CKPT_DIR="$2"; shift 2 ;;
        --steps)        STEPS="$2"; shift 2 ;;
        --benchmarks)   BENCHMARKS="$2"; shift 2 ;;
        --base-model)   BASE_MODEL="$2"; shift 2 ;;
        --base-only)    BASE_ONLY=1; shift ;;
        --n)            N_SAMPLES="$2"; shift 2 ;;
        --tp)           TP="$2"; shift 2 ;;
        --shards)       SHARDS="$2"; shift 2 ;;
        --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
        --repetition-penalty) REPETITION_PENALTY="$2"; shift 2 ;;
        --gpus)         GPUS="$2"; shift 2 ;;
        --lcb-release)  LCB_RELEASE="$2"; shift 2 ;;
        --grade-jobs)   GRADE_JOBS="$2"; shift 2 ;;
        --grade-workers-cap) GRADE_WORKERS_CAP="$2"; shift 2 ;;
        --lcb-memory-gb) LCB_MEMORY_GB="$2"; shift 2 ;;
        --thinking)     ENABLE_THINKING=1; shift ;;
        --force)        FORCE=1; shift ;;
        -h|--help)      sed -n '2,/^set -euo pipefail/{ /^#/p; }' "$0"; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

normalize_list() {
    echo "$1" | tr ' ' ',' | tr -s ',' | sed 's/^,//; s/,$//'
}
STEPS="$(normalize_list "$STEPS")"
BENCHMARKS="$(normalize_list "$BENCHMARKS" | tr 'A-Z' 'a-z')"

if [ $BASE_ONLY -eq 1 ] && [ -z "$BASE_MODEL" ]; then
    BASE_MODEL="auto"
fi
[ $BASE_ONLY -eq 1 ] && STEPS="none"

[ -n "$BENCHMARKS" ] || { echo "--benchmarks 不能为空" >&2; exit 2; }
[[ "$GRADE_JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "--grade-jobs 必须是正整数" >&2; exit 2; }
[[ "$GRADE_WORKERS_CAP" =~ ^[1-9][0-9]*$ ]] || { echo "--grade-workers-cap 必须是正整数" >&2; exit 2; }
if ! [[ "$LCB_MEMORY_GB" =~ ^[1-9][0-9]*(\.[0-9]+)?$ ]]; then
    echo "--lcb-memory-gb 必须是至少 1 GiB 的有限数值" >&2
    exit 2
fi
if [ -z "$STEPS" ]; then
    echo "缺少 --steps（只评基线请加 --base-only）。用 --help 查看用法。" >&2
    exit 2
fi
if [ -z "$CKPT_DIR" ] && { [ "$STEPS" != "none" ] || [ "$BASE_MODEL" = "auto" ]; }; then
    echo "缺少 --ckpt-dir（评测 step 或 --base-model auto 时必需）" >&2
    exit 2
fi
if [ -n "$CKPT_DIR" ]; then
    [ -d "$CKPT_DIR" ] || { echo "checkpoint 目录不存在: $CKPT_DIR" >&2; exit 1; }
    CKPT_DIR="$(cd "$CKPT_DIR" && pwd)"
fi

if [ "$STEPS" = "all" ]; then
    STEPS=$(find "$CKPT_DIR" -maxdepth 1 -type d -name 'global_step_*' \
            | sed 's/.*global_step_//' | sort -n | paste -sd,)
    [ -n "$STEPS" ] || { echo "在 $CKPT_DIR 下没找到 global_step_*" >&2; exit 1; }
    echo "自动发现 step: $STEPS"
fi

IFS=',' read -ra BENCH_ARR <<< "$BENCHMARKS"
for b in "${BENCH_ARR[@]}"; do
    case "$b" in
        humaneval|mbpp) ;;
        lcb)
            [ -d "$LCB_DATA_DIR" ] || {
                echo "找不到 LiveCodeBench 数据目录: $LCB_DATA_DIR" >&2
                echo "需要 livecodebench/code_generation_lite 的 test*.jsonl" >&2
                exit 1
            } ;;
        *) echo "未知 benchmark: $b（可选 humaneval mbpp lcb）" >&2; exit 2 ;;
    esac
done

STEP_ARR=()
if [ "$STEPS" != "none" ]; then
    IFS=',' read -ra STEP_ARR <<< "$STEPS"
    for s in "${STEP_ARR[@]}"; do
        [ -f "$CKPT_DIR/global_step_$s/actor/merged/config.json" ] || {
            echo "缺少已合并模型: $CKPT_DIR/global_step_$s/actor/merged/" >&2
            echo "See Evaluation in README.md for the verl.model_merger command." >&2
            exit 1
        }
    done
fi

# Resolve the baseline model path.
if [ -n "$BASE_MODEL" ] && [ -d "$BASE_MODEL" ]; then
    BASE_MODEL="$(cd "$BASE_MODEL" && pwd)"
fi
if [ -n "$BASE_MODEL" ] && [ "$BASE_MODEL" != "auto" ] && [ "${BASE_MODEL#*/}" = "$BASE_MODEL" ]; then
    BASE_MODEL="$MODEL_LINK_TARGET/$BASE_MODEL"
fi
if [ "$BASE_MODEL" = "auto" ]; then
    guess=$(basename "$CKPT_DIR" | sed 's/-T_.*//' | awk -F_ '{print $(NF-4)}')
    if [ -n "$guess" ] && [ -d "$MODEL_LINK_TARGET/$guess" ]; then
        BASE_MODEL="$MODEL_LINK_TARGET/$guess"
        echo "自动推断基线模型: $BASE_MODEL"
    else
        echo "无法从目录名推断基线模型（猜测为 '$guess'，在 $MODEL_LINK_TARGET 下未找到）" >&2
        echo "请用 --base-model <path> 显式指定" >&2
        exit 1
    fi
fi
if [ -n "$BASE_MODEL" ]; then
    [ -f "$BASE_MODEL/config.json" ] || { echo "基线模型无效（缺 config.json）: $BASE_MODEL" >&2; exit 1; }
    BASE_MODEL="$(cd "$BASE_MODEL" && pwd)"
fi
if [ ${#STEP_ARR[@]} -eq 0 ] && [ -z "$BASE_MODEL" ]; then
    echo "没有任何待评测对象" >&2
    exit 2
fi

# Warn if EvalPlus grading dependencies are missing and let generation proceed.
if [[ ",$BENCHMARKS," =~ ,(humaneval|mbpp), ]] && \
   ! (cd "$CODE_EVAL_DIR/coding/evalplus" && "$PYTHON" -c "import evalplus.evaluate" >/dev/null 2>&1); then
    echo "警告: 当前 Python 无法 import evalplus.evaluate（缺依赖），HumanEval/MBPP 评分会失败。" >&2
    echo "      生成照常进行；补齐依赖后重跑本脚本即可只做评分（已有生成结果会跳过）。" >&2
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

IFS=',' read -ra GPU_ARR <<< "$GPUS"
if ! [[ "$TP" =~ ^[1-9][0-9]*$ ]] || [ ${#GPU_ARR[@]} -eq 0 ] || [ $(( ${#GPU_ARR[@]} % TP )) -ne 0 ]; then
    echo "GPU 数量 ${#GPU_ARR[@]} 不能被 --tp $TP 整除" >&2
    exit 2
fi
NUM_GROUPS=$(( ${#GPU_ARR[@]} / TP ))
GPU_GROUPS=()
for ((g = 0; g < NUM_GROUPS; g++)); do
    slice=("${GPU_ARR[@]:$((g * TP)):$TP}")
    GPU_GROUPS+=("$(IFS=,; echo "${slice[*]}")")
done
SHARDS="${SHARDS:-$NUM_GROUPS}"
[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || { echo "--shards 必须是正整数" >&2; exit 2; }

# Give each GPU group a separate port range outside the kernel's ephemeral port pool.
# This reduces the chance that an outbound connection takes a port before vLLM binds it.
read -ra PORT_GROUPS <<< "$("$PYTHON" - "$NUM_GROUPS" <<'PY'
import socket, sys
n = int(sys.argv[1]); stride = 256
hi = int(open("/proc/sys/net/ipv4/ip_local_port_range").read().split()[1])
chosen, socks = [], []
for p in range(hi + 1, 65536 - stride, stride):
    if len(chosen) == n:
        break
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("", p))
    except OSError:
        s.close()
        continue
    chosen.append(p); socks.append(s)
if len(chosen) < n:
    sys.exit(f"临时端口范围之外（>{hi}）没有足够的空闲端口")
print(" ".join(map(str, chosen)))
for s in socks:
    s.close()
PY
)"
if [ "${#PORT_GROUPS[@]}" -ne "$NUM_GROUPS" ]; then
    echo "空闲端口分配失败（需要 $NUM_GROUPS 个，实得 ${#PORT_GROUPS[@]}）" >&2
    exit 1
fi

if [ -n "$CKPT_DIR" ]; then
    RESULT_ROOT="${CODE_EVAL_DIR}/eval_results/$(basename "$CKPT_DIR")"
else
    RESULT_ROOT="${CODE_EVAL_DIR}/eval_results/$(basename "$BASE_MODEL")"
fi
mkdir -p "$RESULT_ROOT"

ROW_DIRS=()
ROW_MODELS=()
if [ -n "$BASE_MODEL" ]; then
    ROW_DIRS+=("base"); ROW_MODELS+=("$BASE_MODEL")
fi
for s in "${STEP_ARR[@]}"; do
    ROW_DIRS+=("global_step_$s"); ROW_MODELS+=("$CKPT_DIR/global_step_$s/actor/merged")
done
ROW_DIRS_CSV=$(IFS=,; echo "${ROW_DIRS[*]}")

COMMON_ARGS=(--benchmarks "$BENCHMARKS" --n "$N_SAMPLES" --max-tokens "$MAX_TOKENS"
             --repetition-penalty "$REPETITION_PENALTY"
             --num-shards "$SHARDS" --lcb-release "$LCB_RELEASE")
[ $FORCE -eq 1 ] && COMMON_ARGS+=(--force)
GEN_ARGS=(--tp "$TP")
[ $ENABLE_THINKING -eq 1 ] && GEN_ARGS+=(--thinking)

echo "=========================================="
echo "checkpoint : ${CKPT_DIR:-（无）}"
echo "steps      : ${STEPS}"
echo "base model : ${BASE_MODEL:-（不评测）}"
echo "benchmarks : $BENCHMARKS  (n=$N_SAMPLES, max_tokens=$MAX_TOKENS, rp=$REPETITION_PENALTY, lcb=$LCB_RELEASE)"
echo "GPU 分组   : ${#GPU_GROUPS[@]} 组 x tp=$TP  ->  ${GPU_GROUPS[*]}"
echo "端口分组   : ${PORT_GROUPS[*]}"
echo "待评测对象 : ${#ROW_DIRS[@]} 个 x $SHARDS shard  ->  ${ROW_DIRS[*]}"
echo "thinking   : $ENABLE_THINKING"
echo "结果目录   : $RESULT_ROOT"
echo "=========================================="

# Stage 1. Assign model and shard pairs to GPU groups in round-robin order.
echo
echo "### 阶段 1/3: 生成（${#GPU_GROUPS[@]} 组并行）"
UNIT_ROWS=()
UNIT_SHARDS=()
for i in "${!ROW_DIRS[@]}"; do
    for ((k = 0; k < SHARDS; k++)); do
        UNIT_ROWS+=("$i"); UNIT_SHARDS+=("$k")
    done
done
total=${#UNIT_ROWS[@]}

# vLLM's EngineCore can exit on SIGINT while its frontend waits for the 600-second handshake timeout.
# On interrupt, stop the background shells from starting new jobs and send SIGTERM to their descendants.
BG_PIDS=()
descendants() {
    local c
    for c in $(pgrep -P "$1"); do echo "$c"; descendants "$c"; done
}
on_interrupt() {
    trap - INT TERM
    echo "收到中断，终止所有后台进程..." >&2
    [ ${#BG_PIDS[@]} -gt 0 ] || exit 130
    kill -TERM "${BG_PIDS[@]}" 2>/dev/null || true
    local pids=() p
    for p in "${BG_PIDS[@]}"; do pids+=($(descendants "$p")); done
    [ ${#pids[@]} -gt 0 ] && kill -TERM "${pids[@]}" 2>/dev/null || true
    wait || true
    exit 130
}
trap on_interrupt INT TERM

for ((g = 0; g < NUM_GROUPS; g++)); do
    (
        trap 'exit 130' TERM  # Stop this GPU group from starting another job after an interrupt.
        for ((u = g; u < total; u += NUM_GROUPS)); do
            i="${UNIT_ROWS[$u]}"; k="${UNIT_SHARDS[$u]}"
            name="${ROW_DIRS[$i]}"
            mkdir -p "$RESULT_ROOT/$name"
            log="$RESULT_ROOT/$name/gen.shard${k}of${SHARDS}.log"
            echo "  [组$g 卡${GPU_GROUPS[$g]}] 开始 $name shard $k/$SHARDS"
            if CUDA_VISIBLE_DEVICES="${GPU_GROUPS[$g]}" VLLM_PORT="${PORT_GROUPS[$g]}" \
                "$PYTHON" "$DRIVER" gen "${COMMON_ARGS[@]}" "${GEN_ARGS[@]}" \
                --model "${ROW_MODELS[$i]}" --out-dir "$RESULT_ROOT/$name" --shard "$k" \
                > "$log" 2>&1; then
                echo "  [组$g] 完成 $name shard $k"
            else
                echo "  [组$g] 失败 $name shard $k（日志: $log）"
                echo "$name" >> "$WORK_DIR/failed_gen"
            fi
        done
    ) &
    BG_PIDS+=($!)
done
wait
BG_PIDS=()

# Stage 2. Run test cases on CPU. Share available cores across up to GRADE_JOBS models.
# Limit worker counts to avoid test timeouts caused by CPU contention.
echo
GRADE_ROWS=()
for name in "${ROW_DIRS[@]}"; do
    if [ -f "$WORK_DIR/failed_gen" ] && grep -qxF "$name" "$WORK_DIR/failed_gen"; then
        echo "  跳过 $name（生成阶段失败）"
    else
        GRADE_ROWS+=("$name")
    fi
done
if [ ${#GRADE_ROWS[@]} -gt 0 ]; then
    # Use the lower of nproc and the cgroup CPU quota when a quota is set.
    ncpu=$(nproc)
    quota=""
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max
    elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
        quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
        period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    fi
    if [[ "$quota" =~ ^[0-9]+$ ]] && [ $(( quota / period )) -lt "$ncpu" ]; then
        ncpu=$(( quota / period ))
    fi
    ncpu=$(( ncpu > 0 ? ncpu : 1 ))
    n_jobs=$(( GRADE_JOBS < ncpu ? GRADE_JOBS : ncpu ))
    n_jobs=$(( n_jobs < ${#GRADE_ROWS[@]} ? n_jobs : ${#GRADE_ROWS[@]} ))
    # Grading workers load PyTorch and can use about 1.5 GB each. Cap the worker count per
    # model to limit memory use when grading concurrently on machines with many cores.
    workers=$(( ncpu / n_jobs > 0 ? ncpu / n_jobs : 1 ))
    [ $workers -gt "$GRADE_WORKERS_CAP" ] && workers=$GRADE_WORKERS_CAP
    echo "### 阶段 2/3: 评分（$n_jobs 个并行 x 每个 $workers 进程，LCB ${LCB_MEMORY_GB} GiB/测试进程）"
    running=0
    for name in "${GRADE_ROWS[@]}"; do
        if [ $running -ge $n_jobs ]; then
            wait -n || true
            running=$((running - 1))
        fi
        (
            log="$RESULT_ROOT/$name/grade.log"
            echo "  开始 $name"
            if "$PYTHON" "$DRIVER" grade "${COMMON_ARGS[@]}" --workers "$workers" \
                --lcb-memory-gb "$LCB_MEMORY_GB" --out-dir "$RESULT_ROOT/$name" >> "$log" 2>&1; then
                echo "  完成 $name"
            else
                echo "  失败 $name（日志: $log）"
                echo "$name" >> "$WORK_DIR/failed_grade"
            fi
        ) &
        BG_PIDS+=($!)
        running=$((running + 1))
    done
    wait
    BG_PIDS=()
else
    echo "### 阶段 2/3: 评分（无可评分对象）"
fi

# Stage 3. Summarize results.
echo
echo "### 阶段 3/3: 汇总"
"$PYTHON" "$DRIVER" report "${COMMON_ARGS[@]}" --result-root "$RESULT_ROOT" --rows "$ROW_DIRS_CSV"

if [ -f "$WORK_DIR/failed_gen" ] || [ -f "$WORK_DIR/failed_grade" ]; then
    echo
    [ -f "$WORK_DIR/failed_gen" ] && echo "生成失败: $(sort -u "$WORK_DIR/failed_gen" | paste -sd' ')"
    [ -f "$WORK_DIR/failed_grade" ] && echo "评分失败: $(paste -sd' ' "$WORK_DIR/failed_grade")"
    exit 1
fi
