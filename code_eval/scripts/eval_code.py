"""代码评测 driver，由 run_eval_code.sh 调用。

子命令:
  gen     加载一次模型，为分到的 shard 生成全部 benchmark 的回答（一次 generate 提交）
  grade   合并某个评测对象的所有 shard，执行测试，写出 scores.json
  report  把各评测对象的 scores.json 汇总成表格和 summary.csv

benchmark: humaneval (HumanEval/HumanEval+), mbpp (MBPP/MBPP+), lcb (LiveCodeBench)
LiveCodeBench 使用 Qwen3NonThinking 的题目格式。chat template 来自被评测模型的 tokenizer。
"""

import argparse
import csv
import json
import math
import os
import sys
import traceback
from pathlib import Path

CODE_EVAL_DIR = Path(__file__).resolve().parent.parent
EVALPLUS_DIR = CODE_EVAL_DIR / "coding" / "evalplus"
LCB_DIR = CODE_EVAL_DIR / "coding" / "LiveCodeBench"
EVALPLUS_DATA = {
    "humaneval": CODE_EVAL_DIR / "data" / "HumanEvalPlus.jsonl",
    "mbpp": CODE_EVAL_DIR / "data" / "MbppPlus.jsonl",
}
os.environ.setdefault("HUMANEVAL_OVERRIDE_PATH", str(EVALPLUS_DATA["humaneval"]))
os.environ.setdefault("MBPP_OVERRIDE_PATH", str(EVALPLUS_DATA["mbpp"]))
sys.path[:0] = [str(EVALPLUS_DIR), str(LCB_DIR)]

BENCHMARKS = ["humaneval", "mbpp", "lcb"]
TEMPERATURE = 0.7
TOP_P = 0.95
EVALPLUS_MIN_TIME_LIMIT = 10.0
EVALPLUS_GT_TIME_LIMIT_FACTOR = 8.0
LCB_TIMEOUT = 60
LCB_NUM_PROCESS = 24


def gen_path(out_dir: Path, bench: str, args, shard: int) -> Path:
    return out_dir / (
        f"{bench}_t{TEMPERATURE}_p{TOP_P}_n{args.n}_mnt{args.max_tokens}"
        f".shard{shard}of{args.num_shards}.jsonl"
    )


def load_lcb(release: str):
    # lcb_runner.prompts.code_generation 在 import 时按相对路径读 few-shot json
    os.chdir(LCB_DIR)
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset

    problems = load_code_generation_dataset(release)
    if not problems:
        sys.exit(f"LiveCodeBench {release} 没有加载到题目，检查 {LCB_DIR}/code_generation_lite/")
    return sorted(problems, key=lambda q: q.question_id)


def load_tasks(bench: str, lcb_release: str):
    """返回 [(task_id, user 消息正文或 evalplus 原始 prompt)]，按固定顺序。"""
    if bench == "lcb":
        problems = load_lcb(lcb_release)  # 先 chdir，再 import prompts 模块
        from lcb_runner.prompts.code_generation import get_qwen3_user_prompt

        return [(q.question_id, get_qwen3_user_prompt(q)) for q in problems]
    with EVALPLUS_DATA[bench].open() as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    # 与 evalplus/codegen.py 相同的预处理
    return [(t["task_id"], t["prompt"].strip() + "\n") for t in tasks]


def render_prompt(bench: str, text: str, tokenizer, thinking: bool) -> str:
    if bench == "lcb":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        )
    from evalplus.provider.utility import make_raw_chat_prompt

    # instruction/response prefix 在该函数里只做非空断言，实际不参与拼接
    return make_raw_chat_prompt(text, "", "", tokenizer, enable_thinking=thinking)


# ---------------------------------------------------------------------------
# gen
# ---------------------------------------------------------------------------
def cmd_gen(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for bench in args.benchmarks:
        path = gen_path(out_dir, bench, args, args.shard)
        if path.exists() and not args.force:
            print(f"[skip] {path.name} 已存在", flush=True)
        else:
            pending.append((bench, path))
    if not pending:
        return 0

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # 所有 benchmark 的 prompt 合并成一次 generate，减少多次提交的长尾等待
    jobs, prompts = [], []
    for bench, path in pending:
        tasks = load_tasks(bench, args.lcb_release)[args.shard::args.num_shards]
        rendered = [render_prompt(bench, text, tokenizer, args.thinking) for _, text in tasks]
        jobs.append((bench, path, tasks, rendered, len(prompts)))
        prompts.extend(rendered)
        print(f"[gen] {bench} shard {args.shard}/{args.num_shards}: "
              f"{len(tasks)} prompts x n={args.n}", flush=True)

    # 不设时 vLLM 用 config 的 max_position_embeddings（如 Qwen3-Coder 为 262144），
    # 单卡放不下这么长的 KV cache；评测只需要最长 prompt + max_tokens。
    max_prompt = max(len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts)
    max_model_len = max_prompt + args.max_tokens

    print(f"加载模型 (tp={args.tp}, max_model_len={max_model_len}, CUDA_VISIBLE_DEVICES="
          f"{os.environ.get('CUDA_VISIBLE_DEVICES')}): {args.model}", flush=True)
    llm = LLM(model=args.model, trust_remote_code=True, max_model_len=max_model_len,
              gpu_memory_utilization=0.9, tensor_parallel_size=args.tp)

    stop_token_ids = []
    for tok in ["<|im_end|>", "<|endoftext|>"]:
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if len(enc) == 1:
            stop_token_ids.append(enc[0])

    sampling = SamplingParams(
        temperature=TEMPERATURE, top_p=TOP_P, max_tokens=args.max_tokens,
        n=args.n, stop_token_ids=stop_token_ids or None,
        repetition_penalty=args.repetition_penalty,
    )
    outputs = llm.generate(prompts, sampling)

    for bench, path, tasks, rendered, offset in jobs:
        tmp = path.with_suffix(".jsonl.tmp")
        written = 0
        with tmp.open("w", encoding="utf-8") as f:
            for j, (task_id, _) in enumerate(tasks):
                for seed, cand in enumerate(outputs[offset + j].outputs):
                    f.write(json.dumps({
                        "task_id": task_id, "seed": seed, "prompt": rendered[j],
                        "response": cand.text, "finish_reason": cand.finish_reason,
                    }, ensure_ascii=False) + "\n")
                    written += 1
        if written != len(tasks) * args.n:
            tmp.unlink(missing_ok=True)
            print(f"[fail] {bench}: 写入 {written} 条，期望 {len(tasks) * args.n} 条", flush=True)
            return 1
        tmp.rename(path)
        print(f"[ok] {bench} -> {path} ({written} 条)", flush=True)
    return 0


# ---------------------------------------------------------------------------
# grade
# ---------------------------------------------------------------------------
def collect_responses(out_dir: Path, bench: str, args, task_ids):
    """合并所有 shard，返回 {task_id: [response x n]}，并检查是否齐全。"""
    responses = {}
    for shard in range(args.num_shards):
        path = gen_path(out_dir, bench, args, shard)
        if not path.exists():
            raise FileNotFoundError(f"缺少生成结果: {path}")
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                responses.setdefault(rec["task_id"], []).append(rec["response"])
    missing = [t for t in task_ids if len(responses.get(t, [])) != args.n]
    if missing or len(responses) != len(task_ids):
        raise ValueError(f"{bench} 生成结果不完整: {len(missing)} 题采样数不为 {args.n}")
    return responses


def grade_evalplus(out_dir: Path, bench: str, args):
    from evalplus.evaluate import evaluate
    from evalplus.sanitize import sanitize

    with EVALPLUS_DATA[bench].open() as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    responses = collect_responses(out_dir, bench, args, [t["task_id"] for t in tasks])

    samples_path = out_dir / f"{bench}_samples.jsonl"
    result_path = out_dir / f"{bench}_eval_results.json"
    with samples_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            for resp in responses[t["task_id"]]:
                # chat 模式下 evalplus/codegen.py 只对模型输出做 sanitize
                solution = sanitize(resp, entrypoint=t["entry_point"])
                f.write(json.dumps({"task_id": t["task_id"], "solution": solution}) + "\n")
    # evaluate 发现结果文件已存在时会复用；i_just_wanna_run 会进入交互确认，所以手动删除
    result_path.unlink(missing_ok=True)
    evaluate(
        dataset=bench, samples=str(samples_path), output_file=str(result_path),
        min_time_limit=EVALPLUS_MIN_TIME_LIMIT,
        gt_time_limit_factor=EVALPLUS_GT_TIME_LIMIT_FACTOR,
        parallel=args.workers,  # None 时用 evalplus 默认值 cpu_count // 2
    )
    pass_at_k = json.loads(result_path.read_text())["pass_at_k"]
    return {bench: pass_at_k["base"]["pass@1"], f"{bench}+": pass_at_k["plus"]["pass@1"]}


def grade_lcb(out_dir: Path, args):
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    from lcb_runner.evaluation.pass_k_utils import extract_instance_results
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.utils.extraction_utils import extract_code

    problems = load_lcb(args.lcb_release)
    responses = collect_responses(out_dir, "lcb", args, [q.question_id for q in problems])
    outputs = [responses[q.question_id] for q in problems]
    codes = [[extract_code(r, LMStyle.Qwen3NonThinking) for r in outs] for outs in outputs]
    metrics, results, metadatas = codegen_metrics(
        [q.get_evaluation_sample() for q in problems], codes, k_list=[1],
        num_process_evaluate=args.workers or LCB_NUM_PROCESS, timeout=LCB_TIMEOUT,
        maximum_memory_bytes=int(args.lcb_memory_gb * 1024**3),
    )
    graded = extract_instance_results(results)
    per_problem = [
        q.insert_output_evaluation(o, c, g, metadata=m)
        for q, o, c, g, m in zip(problems, outputs, codes, graded, metadatas)
    ]
    (out_dir / "lcb_eval_results.json").write_text(json.dumps(
        {"pass@1": metrics["pass@1"], "problems": per_problem}, ensure_ascii=False, indent=2))
    return {"lcb": metrics["pass@1"]}


def cmd_grade(args):
    out_dir = Path(args.out_dir)
    scores_path = out_dir / "scores.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    failed = []
    for bench in args.benchmarks:
        if bench in scores and not args.force:
            print(f"[skip] {bench} 已评分: {scores[bench]:.4f}", flush=True)
            continue
        print(f"[grade] {bench}", flush=True)
        try:
            new = grade_lcb(out_dir, args) if bench == "lcb" else grade_evalplus(out_dir, bench, args)
        except Exception:
            traceback.print_exc()
            failed.append(bench)
            continue
        scores.update(new)
        scores_path.write_text(json.dumps(scores, indent=2))
        print(f"[ok] {bench}: {new}", flush=True)
    if failed:
        print(f"[fail] 评分失败: {failed}", flush=True)
        return 1
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def cmd_report(args):
    root = Path(args.result_root)
    cols = []
    for bench in args.benchmarks:
        cols += [bench] if bench == "lcb" else [bench, f"{bench}+"]
    table = {}
    for row in args.rows:
        f = root / row / "scores.json"
        if f.exists():
            table[row] = json.loads(f.read_text())
    if not table:
        print("没有找到任何评分结果")
        return 0

    label_w = max(16, max(len(r) for r in args.rows) + 2)
    width = max(12, max(len(c) for c in cols) + 2)
    header = "model".ljust(label_w) + "".join(c.upper().ljust(width) for c in cols) + "avg"
    print("\n" + "=" * len(header))
    print(f"pass@1 % (avg@{args.n}, 越高越好)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    csv_rows = []
    for row in args.rows:
        scores = table.get(row, {})
        vals = {c: scores[c] * 100 for c in cols if c in scores}
        avg = sum(vals.values()) / len(vals) if vals else None
        line = row.ljust(label_w) + "".join(
            (f"{vals[c]:.2f}" if c in vals else "-").ljust(width) for c in cols)
        print(line + (f"{avg:.2f}" if avg is not None else "-"))
        rec = {"model": row, **{c.upper(): f"{v:.2f}" for c, v in vals.items()}}
        rec["avg"] = f"{avg:.2f}" if avg is not None else ""
        csv_rows.append(rec)
    print("=" * len(header))

    csv_path = root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model"] + [c.upper() for c in cols] + ["avg"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\n汇总已保存: {csv_path}")
    print("  HUMANEVAL/MBPP = 原始测试，HUMANEVAL+/MBPP+ = EvalPlus 扩充测试，")
    print(f"  LCB = LiveCodeBench {args.lcb_release}；明细见各子目录 *_eval_results.json")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--benchmarks", required=True,
                        type=lambda s: [b for b in s.split(",") if b])
        sp.add_argument("--n", type=int, default=4)
        sp.add_argument("--max-tokens", type=int, default=31744)
        sp.add_argument("--repetition-penalty", type=float, default=1.0)
        sp.add_argument("--num-shards", type=int, default=1)
        sp.add_argument("--lcb-release", default="v6")
        sp.add_argument("--force", action="store_true")

    sp = sub.add_parser("gen")
    common(sp)
    sp.add_argument("--model", required=True)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--shard", type=int, default=0)
    sp.add_argument("--tp", type=int, default=1)
    sp.add_argument("--thinking", action="store_true")

    sp = sub.add_parser("grade")
    common(sp)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--workers", type=int, default=None,
                    help=f"执行测试的进程数；默认 evalplus 用 cpu_count//2，LCB 用 {LCB_NUM_PROCESS}")
    sp.add_argument("--lcb-memory-gb", type=float, default=16,
                    help="每个 LCB 测试子进程的地址空间上限（GiB），含导入库，默认 16")

    sp = sub.add_parser("report")
    common(sp)
    sp.add_argument("--result-root", required=True)
    sp.add_argument("--rows", required=True, type=lambda s: [r for r in s.split(",") if r])

    args = p.parse_args()
    unknown = [b for b in args.benchmarks if b not in BENCHMARKS]
    if unknown:
        p.error(f"未知 benchmark: {unknown}，可选 {BENCHMARKS}")
    if args.cmd == "grade":
        if args.workers is not None and args.workers < 1:
            p.error("--workers 必须是正整数")
        if not math.isfinite(args.lcb_memory_gb) or args.lcb_memory_gb < 1:
            p.error("--lcb-memory-gb 必须是至少 1 GiB 的有限数值")
    # load_lcb 会 chdir 到 LiveCodeBench，路径参数先转绝对路径
    for attr in ("out_dir", "result_root"):
        if getattr(args, attr, None):
            setattr(args, attr, os.path.abspath(getattr(args, attr)))
    if getattr(args, "model", None) and os.path.exists(args.model):
        args.model = os.path.abspath(args.model)
    if args.cmd == "gen" and not 0 <= args.shard < args.num_shards:
        p.error("--shard 必须在 [0, --num-shards) 内")
    return {"gen": cmd_gen, "grade": cmd_grade, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
