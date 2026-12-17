<h1 align="center">Agentic Reinforcement Learning with<br>Observation-Calibrated Self-Distillation</h1>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-22577A" alt="AAAI 2027">
  <a href="https://arxiv.org/abs/2608.04788"><img src="https://img.shields.io/badge/arXiv-2608.04788-B31B1B" alt="arXiv:2608.04788"></a>
  <a href="https://arxiv.org/pdf/2608.04788"><img src="https://img.shields.io/badge/Paper-PDF-287A65" alt="Paper PDF"></a>
</p>

<p align="center">
  Official implementation of <a href="https://arxiv.org/abs/2608.04788"><strong>Observation-Calibrated Self-Distillation (OCSD)</strong></a>, accepted at <strong>AAAI 2027</strong>.
</p>

## Motivation

Group Relative Policy Optimization (GRPO) and its variants share a trajectory-level reward signal across tokens, providing limited guidance on how strongly individual tokens generated at each step should be updated. On-Policy Self-Distillation (OPSD) addresses this limitation by re-scoring generated tokens under a privileged replay view to obtain dense token-level distillation signals.

However, **changes in token log-probabilities (replay support) may reflect both the privileged information and the added replay scaffold**.

In the example below, the agent incorrectly generates “take the mug from shelf 1”, after which the environment reports “there is no mug on the shelf”. The **Full** replay view incorporates this observation into the context and re-scores the original output. However, it also introduces an additional replay format and future-action scaffold.

<p align="center">
  <img src="fig/motivation.png" alt="Full and Observation-Ablated replay views assign similar support to “I” and “should” but different support to “take”, “mug”, and “shelf”." width="100%">
</p>

Even after removing the true observation, the **Observation-Ablated** view still assigns similar support to the Full view for some tokens, indicating that these changes are not entirely attributable to the environment feedback. Full-view support therefore conflates changes tied to the future observation with those shared by the replay scaffold.

## Method

**Observation-Calibrated Self-Distillation (OCSD)** contrasts two structurally matched replay views (Full and Observation-Ablated) that differ only in the presence of actual future observations. This contrast yields an **observation residual** that discounts score shifts shared by the two replay views.

<p align="center">
  <img src="fig/methodology.png" alt="OCSD selects high-uncertainty steps, contrasts Full and Ablated teacher scores, and modulates the GRPO advantage for each token." width="100%">
</p>

1. **NLL-Guided Step Selection.** Within each trajectory, we prioritize interaction steps with high average token negative log-likelihood (NLL) under the rollout policy.
2. **Observation-Calibrated Distillation Signal.** For each generated token in the selected steps, we compute the difference in log-probabilities between the Full and Observation-Ablated teachers and map this residual to a bounded signal.
3. **Sign-Preserving Integration with GRPO.** We use this signal to adjust the update strength of individual tokens while preserving the trajectory-level update direction. Tokens in unselected steps retain the original GRPO advantage.

## Main Results

OCSD improves ALFWorld success rates over GRPO by **8.9–14.0 percentage points** across the three model scales, ranking first or second in all six task categories. It also achieves the highest WebShop success rates and Search-QA average EM scores at each scale.

<div align="center">
<table>
  <thead>
    <tr>
      <th width="160">Model</th>
      <th width="160">Method</th>
      <th width="145">ALFWorld ↑</th>
      <th width="145">WebShop ↑</th>
      <th width="145">Search-QA ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr align="center">
      <th rowspan="4" scope="rowgroup" valign="middle">Qwen3-1.7B</th>
      <td>GRPO</td><td>46.6</td><td>48.4</td><td>40.9</td>
    </tr>
    <tr align="center"><td>RLSD</td><td>44.5</td><td>52.1</td><td>41.0</td></tr>
    <tr align="center"><td>SDAR</td><td>51.6</td><td>53.4</td><td>41.8</td></tr>
    <tr align="center"><td><strong>OCSD (ours)</strong></td><td><strong>55.5</strong></td><td><strong>54.4</strong></td><td><strong>43.1</strong></td></tr>
  </tbody>
  <tbody>
    <tr align="center">
      <th rowspan="4" scope="rowgroup" valign="middle">Qwen3-4B</th>
      <td>GRPO</td><td>70.6</td><td>69.5</td><td>45.5</td>
    </tr>
    <tr align="center"><td>RLSD</td><td>79.2</td><td>68.5</td><td>46.3</td></tr>
    <tr align="center"><td>SDAR</td><td>73.2</td><td>71.9</td><td>45.9</td></tr>
    <tr align="center"><td><strong>OCSD (ours)</strong></td><td><strong>82.8</strong></td><td><strong>73.7</strong></td><td><strong>47.5</strong></td></tr>
  </tbody>
  <tbody>
    <tr align="center">
      <th rowspan="4" scope="rowgroup" valign="middle">Qwen3-8B</th>
      <td>GRPO</td><td>73.2</td><td>75.5</td><td>48.7</td>
    </tr>
    <tr align="center"><td>RLSD</td><td>85.4</td><td>74.2</td><td>48.4</td></tr>
    <tr align="center"><td>SDAR</td><td>75.0</td><td>75.0</td><td>47.0</td></tr>
    <tr align="center"><td><strong>OCSD (ours)</strong></td><td><strong>87.2</strong></td><td><strong>78.1</strong></td><td><strong>49.1</strong></td></tr>
  </tbody>
</table>
</div>

We report overall success rate (%) on ALFWorld, success rate (%) on WebShop, and average exact match (EM, %) on Search-QA. See [Table 1](https://arxiv.org/pdf/2608.04788v2#page=5) and [Table 2](https://arxiv.org/pdf/2608.04788v2#page=6) for all baselines and standard deviations.

## Getting Started

### Requirements

- Linux with CUDA and Python 3.12 for training
- 8 NVIDIA A100 or H100 GPUs for the provided training scripts
- Java for WebShop (see the benchmark setup below)

### Installation

```bash
git clone https://github.com/yiy1x/OCSD.git
cd OCSD
conda env create -f environment.yml
conda activate verl-agent
python -m pip install -e . --no-deps
```

### Benchmark Setup

Run the commands for your benchmark from the repository root. Set `WORKSPACE_ROOT` to a writable directory for ALFWorld and Search-QA, and `MODEL_DIR` to the directory containing your model folders (e.g., `Qwen3-4B`).

```bash
export WORKSPACE_ROOT=/path/to/workspace
export MODEL_DIR=/path/to/pretrained_models
```

<details>
<summary><strong>ALFWorld</strong></summary>

The Conda environment includes ALFWorld. Download the game files to the location used by the OCSD scripts:

```bash
export ALFWORLD_DATA="$WORKSPACE_ROOT/alfworld_data"
alfworld-download
```

</details>

<details>
<summary><strong>WebShop</strong></summary>

Use the bundled [WebShop environment](agent_system/environments/README.md#2-webshop) rather than a separate clone. Build the product index in a separate Python 3.10 environment to avoid changing the training dependencies. The setup script installs OpenJDK 11.

```bash
conda create -n verl-agent-webshop python=3.10 -y
conda activate verl-agent-webshop
(
  cd agent_system/environments/env_package/webshop/webshop || exit 1
  bash setup.sh -d all
  python run_web_agent_text_env.py
)
conda activate verl-agent
```

The OCSD WebShop scripts write data and checkpoints under `$MODEL_DIR/sdar`, not `$WORKSPACE_ROOT`. Make sure this directory is writable and the WebShop dependencies are available to the training workers.

</details>

<details>
<summary><strong>Search-QA</strong></summary>

Prepare the training and evaluation splits and create a writable log directory:

```bash
python -m pip install faiss-cpu
python examples/data_preprocess/preprocess_search_r1_dataset.py \
  --local_dir "$WORKSPACE_ROOT/data/searchR1_processed_direct"
export LOG_DIR="$WORKSPACE_ROOT/logs"
mkdir -p "$LOG_DIR"
```

Follow [Search-R1](https://github.com/PeterGriffinJin/Search-R1) to prepare the index and corpus. The [OCSD Search-QA scripts](examples/oc_opsd_trainer/run_search_qwen3_4b.sh) expect these paths relative to `$WORKSPACE_ROOT`:

- `cbmodel/data/agent/search/searchR1_index/e5_Flat.index`
- `cbmodel/data/agent/search/searchR1_index/wiki-18.jsonl`
- `cbmodel/models/e5-base-v2/` — the [E5 retriever](https://huggingface.co/intfloat/e5-base-v2)

The scripts start the retriever on port `8000` automatically. Before training, use double quotes for `env.search.search_url="http://127.0.0.1:${SEARCH_PORT}/retrieve"` in your script so Bash expands the port number.

</details>

## Quick Start

After completing the benchmark setup, configure the model and data paths in the corresponding training script. For example, to train Qwen3-4B with OCSD on ALFWorld:

```bash
export MODEL_DIR=/path/to/pretrained_models
export WORKSPACE_ROOT=/path/to/workspace

bash examples/oc_opsd_trainer/run_alfworld_qwen3_4b.sh
```

We provide training scripts for **ALFWorld, WebShop, and Search-QA** across **Qwen3-1.7B, 4B, and 8B**, with nine scripts per method.

| Method | Training Scripts |
| :--- | :--- |
| **OCSD (ours)** | [examples/oc_opsd_trainer](examples/oc_opsd_trainer/) |
| OPSD | [examples/opsd_trainer](examples/opsd_trainer/) |
| GRPO+OPSD | [examples/grpo_opsd_trainer](examples/grpo_opsd_trainer/) |
| SDAR | [examples/sdar_trainer](examples/sdar_trainer/) |
| RLSD | [examples/rlsd_trainer](examples/rlsd_trainer/) |
| GRPO | [examples/grpo_trainer](examples/grpo_trainer/) |

## OCSD Hyperparameters

The following settings are used in the provided OCSD training scripts and passed through `+algorithm.oc_opsd.*`.

| Parameter | Script Setting | Description |
| :--- | :---: | :--- |
| `top_step_ratio` | `0.2` | Fraction of eligible steps selected by highest average token NLL within each trajectory |
| `beta` | `0.5` | Advantage modulation coefficient |
| `eps_A` | `1e-6` | Threshold for excluding trajectories with near-zero advantages from calibration |
| `env_name` | Task-dependent | `alfworld`, `webshop`, or `search` |

> The scripts explicitly set `top_step_ratio=0.2`. If omitted, the trainer uses `1.0`, applying calibration to all eligible steps.

## Acknowledgements

Our codebase is built upon [verl](https://github.com/volcengine/verl) (ByteDance) and [SDAR](https://github.com/ZJU-REAL/SDAR) (ZJU-REAL). We thank their authors for making these frameworks available to the research community.

We also thank the developers of [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/webshop), and [Search-R1](https://github.com/PeterGriffinJin/Search-R1) for providing the benchmark environments and evaluation infrastructure.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
