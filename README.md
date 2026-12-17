# Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation

## Method

Direction-Stratified Distillation (DSD) selects which response tokens contribute to sampled-token on-policy distillation (OPD). A global ranking by correction magnitude can retain a larger fraction of negative corrections than positive ones. DSD applies the same retention rate to both directions.

For each student-generated response, evaluate the teacher and student log-probabilities of each sampled token on the same prefix. Define the signed correction as $A_t = \log p_T(y_t \mid h_t) - \log p_S(y_t \mid h_t)$. Rank the positive and negative corrections separately by $|A_t|$ and keep the top **40%** of each group, rounding up within each group. Positions with $A_t = 0$ are excluded. The student update uses the original signed corrections and averages the OPD loss over the selected positions. The teacher scores the full response.

![DSD workflow and the retention-rate ablation on 1.5B mathematical reasoning](figs/DSD.png)

## Results

DSD achieves the highest average score among the distillation methods compared in all four settings. The evaluation averages below exclude the validation benchmark. In the 1.5B math and 14B-to-4B code ablations, 40% retention outperforms the other tested fractions. At this fraction, the paper's gradient analysis finds that omitted tokens contribute little in the direction of the full-token update and that the retained gradient's signal-to-noise ratio is near saturation.

| Domain | Teacher | Student | Vanilla OPD | ExOPD | TIDE | TIP | DSD |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Math | JustRL-DeepSeek-1.5B | DeepSeek-R1-Distill-Qwen-1.5B | 33.24 | 33.26 | 33.69 | 32.44 | **35.22** |
| Math | Qwen3-14B | Qwen3-4B-Base | 22.06 | 21.23 | 21.14 | 21.87 | **22.46** |
| Code | Qwen3-14B | Qwen3-4B-Base | 53.89 | 52.45 | 54.12 | 54.69 | **55.47** |
| Code | Qwen3-Coder-30B-A3B-Instruct | Qwen3-4B-Base | 54.73 | 53.44 | 54.94 | 55.39 | **55.79** |

## Installation

From the repository root, create and activate an environment with `uv`.

```bash
uv venv --python 3.12.13 venv
source venv/bin/activate
uv pip install -r requirements.txt
uv pip check
```

With an active Python 3.12 environment, `python -m pip install -r requirements.txt` also works.

## Training

### Training data

Download the mathematical reasoning and code generation training data from the [DSD dataset](https://huggingface.co/datasets/jianxxiong/DSD) on Hugging Face.

```bash
hf download jianxxiong/DSD --repo-type dataset --local-dir datasets/dsd
```

Set `TRAIN_DATASET` to the downloaded math or code parquet for your experiment.

### Run training

The following commands train the Qwen3-14B → Qwen3-4B-Base math setting. Set `TRAIN_DATASET` to the math parquet from the download above. The same configuration can run vanilla OPD over all valid response tokens.

```bash
export ACTOR_MODEL_PATH=Qwen/Qwen3-4B-Base
export REWARD_MODEL_PATH=Qwen/Qwen3-14B
export TRAIN_DATASET=/path/to/downloaded/dapo-math-17k.parquet

bash on_policy_distillation.sh
TRAINING_MODE=vanilla bash on_policy_distillation.sh
```

For code generation, set `TRAIN_DATASET` to the downloaded code parquet and set `TRAIN_DATASET_NAME=Eurus-2-RL-Code`.

## Evaluation

```bash
run_dir=/path/to/experiment
step=25
actor_dir="$run_dir/global_step_$step/actor"

PYTHONPATH="$PWD/verl${PYTHONPATH:+:$PYTHONPATH}" python -m verl.model_merger merge \
  --backend fsdp --local_dir "$actor_dir" --target_dir "$actor_dir/merged"
```

### Mathematical reasoning

Use the paper's limit of 16,384 generated tokens. The launcher samples eight responses per problem for AIME24, AIME25, AIME26, and HMMT25, and four for Minerva and OlympiadBench. AIME24 is the validation benchmark.

```bash
bash run_eval_math.sh --ckpt-dir "$run_dir" --steps "$step" \
  --benchmarks AIME24,AIME25,AIME26,HMMT25,Minerva,Olympiad-Bench \
  --max-tokens 16384
```

### Code generation

Install the additional packages needed by the bundled EvalPlus grader. The code launcher evaluates HumanEval(+), MBPP(+), and LiveCodeBench with four responses per problem and up to 4,096 generated tokens. MBPP is the validation benchmark. With the bundled LiveCodeBench data, the command evaluates the 175 problems in `test6.jsonl`.

```bash
uv pip install -c requirements.txt \
  appdirs==1.4.4 tempdir==0.7.1 wget==3.2 termcolor==3.4.0 \
  tree-sitter==0.27.0 tree-sitter-python==0.25.0

bash run_eval_code.sh --ckpt-dir "$run_dir" --steps "$step" \
  --benchmarks humaneval,mbpp,lcb --lcb-release release_v6 --n 4 --max-tokens 4096
```

## Citation

If you find our work helpful, please consider giving a cite.

```bibtex
@misc{xiong2026directionstratifieddistillationdirectionalsupervision,
      title={Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation}, 
      author={Jian Xiong and Jingbo Zhou and Lemao Liu and Dejing Dou and Hua Wu},
      year={2026},
      eprint={2612.26111},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.26111}, 
}
```

## Acknowledgments

This implementation builds on the code from [Rethinking On-Policy Distillation of Large Language Models](https://github.com/thunlp/OPD). The training stack uses [verl](https://github.com/verl-project/verl) and [vLLM](https://github.com/vllm-project/vllm).
