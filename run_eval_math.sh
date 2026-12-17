#!/bin/bash
# Generate, grade, and summarize math benchmark responses for multiple checkpoint steps.
#
# Usage
#   ./run_eval_math.sh --ckpt-dir <experiment_dir> \
#                      [--steps 25,50,75|all] \
#                      --benchmarks AIME24,AIME25,AMC23 \
#                      [--base-model <path>|auto] [--base-only] \
#                      [--n 8] [--tp 1] [--max-tokens 31744] \
#                      [--gpus 0,1,2,3,4,5,6,7] \
#                      [--thinking] [--model-verifier] [--force]
#
# Evaluate an existing model
#   ./run_eval_math.sh --base-only --base-model /path/to/model
#
# Each group of --tp GPUs runs one vLLM instance at a time. Available groups claim
# the next baseline or checkpoint step, with baselines first and steps in order.
# With eight GPUs and --tp 4, one group can run step 25 while the other runs step 50.
# Whichever group finishes first takes step 75. Each benchmark generates all samples
# in a single vLLM call using SamplingParams(n=...).
#
# Options
#   --steps        Comma- or space-separated checkpoint steps. Defaults to all global_step_* directories.
#   --benchmarks   Comma- or space-separated benchmark names. Available benchmarks include AIME24,
#                  AIME25, AIME26, AMC23, BRUMO25, CMIMC25, HMMT25, MATH-500, Minerva, and Olympiad-Bench.
#   --n            Samples per problem for avg@n and pass@n. An explicit value applies to every benchmark
#                  and writes to eval_results_<n>/. By default, AIME24, AIME25, AIME26, and HMMT25 use 8
#                  samples and all other benchmarks use 4. Those results go to eval_results_8-4/.
#   --tp           Tensor parallel size, in GPUs per vLLM instance. Defaults to 1.
#   --base-model   Comma-separated baseline paths or model names under MODEL_LINK_TARGET.
#                  Use auto to infer the actor model from the checkpoint directory name.
#                  Baseline directories and summary rows use names such as base_Qwen3-8B.
#   --base-only    Evaluate baseline models only. You can omit --steps.
#   --thinking     Enable thinking in the chat template. Disabled by default.
#   --force        Regenerate existing results. By default, existing responses are reused.
#   --model-verifier  Enable CompassVerifier. Set its path with MODEL_VERIFIER_PATH.
#
# Each step requires a merged Hugging Face model in global_step_N/actor/merged/.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="${REPO_ROOT}/scripts/val/eval"
DATA_ROOT="${REPO_ROOT}/scripts/val/data"
PYTHON="${PYTHON:-python3}"
MODEL_LINK_TARGET="${MODEL_LINK_TARGET:-$REPO_ROOT/models}"
export MODEL_VERIFIER_PATH="${MODEL_VERIFIER_PATH:-$MODEL_LINK_TARGET/CompassVerifier-3B}"

CKPT_DIR=""
STEPS="all"
BENCHMARKS="AIME24,AIME25,AIME26,HMMT25,Olympiad-Bench,Minerva"
BASE_MODEL=""
BASE_ONLY=0
N_SAMPLES=""
TP=1
MAX_TOKENS=31744
GPUS="${CUDA_VISIBLE_DEVICES:-0}"
ENABLE_THINKING="false"
MODEL_VERIFIER=0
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
        --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
        --gpus)         GPUS="$2"; shift 2 ;;
        --thinking)     ENABLE_THINKING="true"; shift ;;
        --model-verifier) MODEL_VERIFIER=1; shift ;;
        --force)        FORCE=1; shift ;;
        -h|--help)      sed -n '2,/^set -euo pipefail/{ /^#/p; }' "$0"; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

# Normalize step and benchmark lists to comma-separated values.
normalize_list() {
    echo "$1" | tr ' ' ',' | tr -s ',' | sed 's/^,//; s/,$//'
}
STEPS="$(normalize_list "$STEPS")"
BENCHMARKS="$(normalize_list "$BENCHMARKS")"

# With --base-only and no explicit model, infer the baseline from the checkpoint name.
if [ $BASE_ONLY -eq 1 ] && [ -z "$BASE_MODEL" ]; then
    BASE_MODEL="auto"
fi
[ $BASE_ONLY -eq 1 ] && STEPS="none"

if [ -z "$BENCHMARKS" ]; then
    echo "--benchmarks 不能为空。用 --help 查看用法。" >&2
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

# Discover checkpoint steps when --steps is all.
if [ "$STEPS" = "all" ]; then
    STEPS=$(find "$CKPT_DIR" -maxdepth 1 -type d -name 'global_step_*' \
            | sed 's/.*global_step_//' | sort -n | paste -sd,)
    [ -n "$STEPS" ] || { echo "在 $CKPT_DIR 下没找到 global_step_*" >&2; exit 1; }
    echo "自动发现 step: $STEPS"
fi

# Check that each requested benchmark dataset exists.
IFS=',' read -ra BENCH_ARR <<< "$BENCHMARKS"
for b in "${BENCH_ARR[@]}"; do
    [ -f "$DATA_ROOT/$b/test.parquet" ] || {
        echo "找不到 benchmark 数据: $DATA_ROOT/$b/test.parquet" >&2
        echo "可选: $(cd "$DATA_ROOT" && ls -d */ | tr -d / | paste -sd' ')" >&2
        exit 1
    }
done

# Check for merged models at the requested steps. STEPS=none selects baselines only.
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

# Resolve baseline paths and require unique base_<model_name> result directories.
# Look up bare model names under MODEL_LINK_TARGET when they are not local directories.
BASE_MODELS=()
BASE_DIRS=()
IFS=',' read -ra BASE_ARGS <<< "$BASE_MODEL"
for m in "${BASE_ARGS[@]}"; do
    if [ "$m" = "auto" ]; then
        # Checkpoint names follow {adv}_{dataset}_{ACTOR}_{REWARD}_{resp_len}_{loss}-mode_...
        # The teacher, response length, and loss fields follow the actor field before -mode_.
        guess=$(basename "$CKPT_DIR" | sed 's/-T_.*//' | awk -F_ '{print $(NF-4)}')
        if [ -n "$guess" ] && [ -d "$MODEL_LINK_TARGET/$guess" ]; then
            m="$MODEL_LINK_TARGET/$guess"
            echo "自动推断基线模型: $m"
        else
            echo "无法从目录名推断基线模型（猜测为 '$guess'，在 $MODEL_LINK_TARGET 下未找到）" >&2
            echo "请用 --base-model <path> 显式指定" >&2
            exit 1
        fi
    elif [ "${m#*/}" = "$m" ] && [ ! -d "$m" ]; then
        m="$MODEL_LINK_TARGET/$m"
    fi
    [ -f "$m/config.json" ] || {
        echo "基线模型无效（缺 config.json）: $m" >&2
        exit 1
    }
    m="$(cd "$m" && pwd)"
    d="base_$(basename "$m")"
    for prev in "${BASE_DIRS[@]}"; do
        [ "$prev" = "$d" ] && { echo "基线模型目录名重复: $d（$m）" >&2; exit 1; }
    done
    BASE_MODELS+=("$m"); BASE_DIRS+=("$d")
done

if [ ${#STEP_ARR[@]} -eq 0 ] && [ ${#BASE_MODELS[@]} -eq 0 ]; then
    echo "没有任何待评测对象" >&2
    exit 2
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# Split GPUs into groups of --tp for parallel checkpoint evaluation.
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

# Use the start of a separate port range as each group's VLLM_PORT. vLLM tries higher
# ports if its starting port is busy. Models evaluated in the same group reuse that range.
# Choose ranges outside the kernel's ephemeral port pool to avoid EADDRINUSE from
# other connections and NCCL or Gloo initialization. Each group overrides any inherited VLLM_PORT.
read -ra PORT_GROUPS <<< "$("$PYTHON" - "$NUM_GROUPS" <<'PY'
import random, socket, sys
n, stride = int(sys.argv[1]), 64
with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
    lo, hi = map(int, f.read().split())
above = list(range(hi + 1, 65536 - stride + 1, stride))
below = list(range(1024, lo - stride + 1, stride))
random.shuffle(above)  # Reduce the chance that concurrent runs choose the same range.
random.shuffle(below)
chosen = []
for base in above + below:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("", base))
        except OSError:
            continue
    chosen.append(base)
    if len(chosen) == n:
        break
if len(chosen) < n:
    sys.exit(f"随机端口池 [{lo}, {hi}] 之外找不到 {n} 段空闲端口")
print(" ".join(map(str, chosen)))
PY
)"
if [ "${#PORT_GROUPS[@]}" -ne "$NUM_GROUPS" ]; then
    echo "空闲端口分配失败（需要 $NUM_GROUPS 个，实得 ${#PORT_GROUPS[@]}）" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# The generation driver handles one baseline or checkpoint step per process.
# Load the model once with tensor_parallel_size=$TP on the assigned CUDA_VISIBLE_DEVICES.
# Generate all samples for each benchmark in one call and collect every item in out.outputs.
# Reuse the prompts and sampling settings from gen_vllm.py. Keep the filenames compatible with grade.py.
# ---------------------------------------------------------------------------
cat > "$WORK_DIR/driver_gen.py" <<'PYEOF'
import json, os, sys
from pathlib import Path

sys.path.insert(0, os.environ["EVAL_DIR"])
import gen_vllm

MODEL = os.environ["MODEL_PATH"]
OUT_DIR = Path(os.environ["OUT_DIR"])
TASKS = json.loads(os.environ["TASKS_JSON"])
TP = int(os.environ["TP"])
MAX_TOKENS = int(os.environ["MAX_TOKENS"])
THINKING = os.environ["ENABLE_THINKING"] == "true"
FORCE = os.environ["FORCE"] == "1"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the model only when at least one benchmark needs generation.
pending = []
for task in TASKS:
    out_path = OUT_DIR / (
        f"{task['name'].lower()}_t{gen_vllm.TEMPERATURE}_p{gen_vllm.TOP_P}"
        f"_n{task['N']}-MNT{MAX_TOKENS}.jsonl"
    )
    if out_path.exists() and not FORCE:
        print(f"[skip] {out_path.name} 已存在", flush=True)
    else:
        pending.append((task, out_path))
if not pending:
    sys.exit(0)

from vllm import LLM, SamplingParams

print(f"加载模型 (tp={TP}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}): {MODEL}",
      flush=True)
llm = LLM(model=MODEL, trust_remote_code=True, gpu_memory_utilization=0.9,
          tensor_parallel_size=TP)
tokenizer = llm.get_tokenizer()

stop_token_ids = []
for tok in ["<|im_end|>", "<|endoftext|>"]:
    try:
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if enc:
            stop_token_ids.append(enc[0])
    except Exception:
        pass

for task, out_path in pending:
    N = task["N"]
    samples = gen_vllm.load_samples(task["path"])
    for s in samples:
        s["prompt"] = gen_vllm.PROMPT_TEMPLATE.format(problem=s["prompt"])
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": s["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=THINKING,
        )
        for s in samples
    ]
    sampling = SamplingParams(
        temperature=gen_vllm.TEMPERATURE, top_p=gen_vllm.TOP_P,
        max_tokens=MAX_TOKENS, n=N,
        stop_token_ids=stop_token_ids or None,
    )
    print(f"[gen] {task['name']}: {len(prompts)} prompts x n={N}", flush=True)
    outputs = llm.generate(prompts, sampling)

    written = 0
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for sample, out in zip(samples, outputs):
            for k, cand in enumerate(out.outputs):
                f.write(json.dumps({
                    "example_id": sample["example_id"],
                    "prompt": sample["prompt"],
                    "answer": sample["answer"],
                    "seed": k,
                    "response": cand.text,
                }, ensure_ascii=False) + "\n")
                written += 1
    expected = len(samples) * N
    if written != expected:
        print(f"[fail] {task['name']}: 写入 {written} 条，期望 {expected} 条", flush=True)
        tmp_path.unlink(missing_ok=True)
        sys.exit(1)
    tmp_path.rename(out_path)
    print(f"[ok] {task['name']} -> {out_path} ({written} 条)", flush=True)
PYEOF

cat > "$WORK_DIR/driver_grade.py" <<'PYEOF'
import json, os, sys
from pathlib import Path

sys.path.insert(0, os.environ["EVAL_DIR"])
import grade
from gen_vllm import TEMPERATURE, TOP_P
from transformers import AutoTokenizer

out_dir = Path(os.environ["OUT_DIR"])
tasks = json.loads(os.environ["TASKS_JSON"])
max_tokens = os.environ["MAX_TOKENS"]
paths = [out_dir / f"{task['name'].lower()}_t{TEMPERATURE}_p{TOP_P}_n{task['N']}-MNT{max_tokens}.jsonl" for task in tasks]
tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"], trust_remote_code=True, local_files_only=True)
verifier_path = os.environ["MODEL_VERIFIER_PATH"] if os.environ["MODEL_VERIFIER"] == "1" else None
grade.grade_results(paths, out_dir / "grading_results.json", tokenizer, verifier_path, int(os.environ["TP"]))
PYEOF

# Combine grading_results.json from each model into a table and write summary.csv.
cat > "$WORK_DIR/driver_report.py" <<'PYEOF'
import csv, json, os, sys
from pathlib import Path

root = Path(os.environ["RESULT_ROOT"])
rows = os.environ["ROW_DIRS_CSV"].split(",")
benches = os.environ["BENCHMARKS"].split(",")

table = {}
for r in rows:
    f = root / r / "grading_results.json"
    if not f.exists():
        continue
    for item in json.load(f.open()):
        task = item["hyperparameters"]["task_name"].upper()
        table[(r, task)] = item

if not table:
    print("没有找到任何评分结果")
    sys.exit(0)

label_w = max(16, max(len(r) for r in rows) + 2)
width = max(12, max(len(b) for b in benches) + 2)
header = "model".ljust(label_w) + "".join(b.upper().ljust(width) for b in benches) + "avg"
print("\n" + "=" * len(header))
print("mean_score % (pass@1, 越高越好)")
print("=" * len(header))
print(header)
print("-" * len(header))
for r in rows:
    row = r.ljust(label_w)
    vals = []
    for b in benches:
        item = table.get((r, b.upper()))
        if item is None:
            row += "-".ljust(width)
        else:
            v = item["mean_score"] * 100
            vals.append(v)
            row += f"{v:.2f}".ljust(width)
    row += f"{sum(vals)/len(vals):.2f}" if vals else "-"
    print(row)
print("=" * len(header))

# Write pass@1 and pass@k columns for each benchmark in summary.csv.
csv_path = root / "summary.csv"
fieldnames = ["model"]
for b in benches:
    fieldnames += [f"{b.upper()}_mean", f"{b.upper()}_best"]
fieldnames += ["avg_mean", "avg_len"]

with csv_path.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        rec = dict.fromkeys(fieldnames, "")
        rec["model"] = r
        means, lens = [], []
        for b in benches:
            item = table.get((r, b.upper()))
            if item is None:
                continue
            m = item["mean_score"] * 100
            rec[f"{b.upper()}_mean"] = f"{m:.2f}"
            rec[f"{b.upper()}_best"] = f"{item['best_score'] * 100:.2f}"
            means.append(m)
            lens.append(item["avg_output_length"])
        if means:
            rec["avg_mean"] = f"{sum(means) / len(means):.2f}"
            rec["avg_len"] = f"{sum(lens) / len(lens):.0f}"
        writer.writerow(rec)

print(f"\n汇总已保存: {csv_path}")
print("  列含义: {B}_mean = pass@1 (mean_score), {B}_best = pass@k (best_score),")
print("          avg_mean = 各 benchmark pass@1 均值, avg_len = 平均输出 token 数")
print("更多指标（solve_none / solve_all / format_error_rollouts / distinct_4gram）")
print(f"见各子目录下的 grading_results.json，根目录: {root}")
PYEOF

# Build the task list with absolute dataset paths. An explicit --n overrides the
# per-benchmark defaults of 8 for AIME24, AIME25, AIME26, and HMMT25, and 4 elsewhere.
bench_n() {
    if [ -n "$N_SAMPLES" ]; then echo "$N_SAMPLES"; return; fi
    case "$1" in
        AIME24|AIME25|AIME26|HMMT25) echo 8 ;;
        *) echo 4 ;;
    esac
}
TASKS_JSON="["
BENCH_DESC=""
for b in "${BENCH_ARR[@]}"; do
    n=$(bench_n "$b")
    TASKS_JSON="${TASKS_JSON}{\"name\":\"$b\",\"path\":\"$DATA_ROOT/$b/test.parquet\",\"N\":$n},"
    BENCH_DESC+="${BENCH_DESC:+ }$b(n=$n)"
done
TASKS_JSON="${TASKS_JSON%,}]"

# Use eval_results_8-4/ for the default sample counts and eval_results_<n>/ for an explicit --n.
RESULT_ROOT="${EVAL_DIR}/eval_results_${N_SAMPLES:-8-4}"
if [ -n "$CKPT_DIR" ]; then
    RESULT_ROOT="$RESULT_ROOT/$(basename "$CKPT_DIR")"
fi
mkdir -p "$RESULT_ROOT"

# List baselines before checkpoint steps for comparison.
ROW_DIRS=("${BASE_DIRS[@]}")
ROW_MODELS=("${BASE_MODELS[@]}")
for s in "${STEP_ARR[@]}"; do
    ROW_DIRS+=("global_step_$s"); ROW_MODELS+=("$CKPT_DIR/global_step_$s/actor/merged")
done

echo "=========================================="
echo "checkpoint : $CKPT_DIR"
echo "steps      : ${STEPS}"
echo "base model : ${BASE_MODELS[*]:-（不评测）}"
echo "benchmarks : $BENCH_DESC  (max_tokens=$MAX_TOKENS)"
echo "GPU 分组   : ${#GPU_GROUPS[@]} 组 x tp=$TP  ->  ${GPU_GROUPS[*]}"
echo "端口分组   : ${PORT_GROUPS[*]}"
echo "待评测对象 : ${#ROW_DIRS[@]} 个  ->  ${ROW_DIRS[*]}"
echo "thinking   : $ENABLE_THINKING"
echo "结果目录   : $RESULT_ROOT"
echo "=========================================="

ROW_DIRS_CSV=$(IFS=,; echo "${ROW_DIRS[*]}")
export EVAL_DIR TASKS_JSON TP ENABLE_THINKING MAX_TOKENS RESULT_ROOT
export MODEL_VERIFIER BENCHMARKS ROW_DIRS_CSV
export FORCE

# Stage 1. Generate responses in parallel across GPU groups. Each group handles its models one at a time.
echo
echo "### 阶段 1/3: 生成（${#GPU_GROUPS[@]} 组并行，动态领取）"
total=${#ROW_DIRS[@]}
mkdir -p "$WORK_DIR/claimed"
for ((g = 0; g < ${#GPU_GROUPS[@]}; g++)); do
    (
        # Use atomic mkdir to claim the next available model in list order.
        for ((i = 0; i < total; i++)); do
            mkdir "$WORK_DIR/claimed/$i" 2>/dev/null || continue
            name="${ROW_DIRS[$i]}"
            log="$RESULT_ROOT/$name/gen.log"
            mkdir -p "$RESULT_ROOT/$name"
            echo "  [组$g 卡${GPU_GROUPS[$g]}] 开始 $name"
            if (cd "$EVAL_DIR" && \
                CUDA_VISIBLE_DEVICES="${GPU_GROUPS[$g]}" \
                VLLM_PORT="${PORT_GROUPS[$g]}" \
                MODEL_PATH="${ROW_MODELS[$i]}" \
                OUT_DIR="$RESULT_ROOT/$name" \
                "$PYTHON" "$WORK_DIR/driver_gen.py" > "$log" 2>&1); then
                echo "  [组$g] 完成 $name"
            else
                echo "  [组$g] 失败 $name（日志: $log）"
                echo "$name" >> "$WORK_DIR/failed_gen"
            fi
        done
    ) &
done
wait

# Stage 2. Grade one model at a time. Rule-based grading runs on CPU and the optional verifier uses the first GPU group.
echo
echo "### 阶段 2/3: 评分"
for i in "${!ROW_DIRS[@]}"; do
    name="${ROW_DIRS[$i]}"
    if [ -f "$WORK_DIR/failed_gen" ] && grep -qxF "$name" "$WORK_DIR/failed_gen"; then
        echo "  跳过 $name（生成阶段失败）"
        continue
    fi
    if (cd "$EVAL_DIR" && CUDA_VISIBLE_DEVICES="${GPU_GROUPS[0]}" \
        MODEL_PATH="${ROW_MODELS[$i]}" OUT_DIR="$RESULT_ROOT/$name" \
        "$PYTHON" "$WORK_DIR/driver_grade.py" > "$RESULT_ROOT/$name/grade.log" 2>&1); then
        echo "  完成 $name"
    else
        echo "  失败 $name（日志: $RESULT_ROOT/$name/grade.log）"
        echo "$name" >> "$WORK_DIR/failed_grade"
    fi
done

# Stage 3. Summarize results.
echo
echo "### 阶段 3/3: 汇总"
(cd "$EVAL_DIR" && "$PYTHON" "$WORK_DIR/driver_report.py")

if [ -f "$WORK_DIR/failed_gen" ] || [ -f "$WORK_DIR/failed_grade" ]; then
    echo
    [ -f "$WORK_DIR/failed_gen" ] && echo "生成失败: $(paste -sd' ' "$WORK_DIR/failed_gen")"
    [ -f "$WORK_DIR/failed_grade" ] && echo "评分失败: $(paste -sd' ' "$WORK_DIR/failed_grade")"
    exit 1
fi
