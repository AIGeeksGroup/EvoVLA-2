<div align="center">
  <img width="100%" src="assets/banner.gif" alt="EvoVLA-2 — aerial exploration, ground navigation and manipulation">
</div>

# EvoVLA-2: Self-Evolving Vision-Language-Action Model for Multi-Agent Loco-Manipulation

This is the official repository for the paper

> **EvoVLA-2: Self-Evolving Vision-Language-Action Model for Multi-Agent Loco-Manipulation**
>
> [Ting Huang](https://believeht029.github.io/)\*, [Ziyan Mao](https://github.com/KouKou1210)\*, [Zishang Xiang](https://jason-xzs.github.io/)\*, [Zeyu Zhang](https://steve-zeyu-zhang.github.io/)\*<sup>†</sup>, [Zida Yang](https://scholar.google.com/citations?user=0XE_GW4AAAAJ&hl=zh-CN), [Tat-Seng Chua](https://www.comp.nus.edu.sg/~chuats/), and [Hao Tang](https://ha0tang.github.io/)<sup>‡</sup>
>
> Peking University · National University of Singapore
>
> \*Equal contribution. <sup>†</sup>Project lead. <sup>‡</sup>[Corresponding author](mailto:bjdxtanghao@gmail.com).
>
> ### [Paper](https://arxiv.org/abs/xxx) | [Website](https://aigeeksgroup.github.io/EvoVLA-2/) | [Models](https://huggingface.co/AIGeeksGroup/EvoVLA-2) | [Data](https://huggingface.co/datasets/AIGeeksGroup/EvoVLA-2)

---

## 🥳Introduction

EvoVLA-2 coordinates a drone, a Unitree Go2 quadruped and a robotic arm on long-horizon tasks. A drone can spot a target from above, but the quadruped still needs to find a traversable route and stop where the arm can reach the target.

Three components connect these stages.

- **Drone-EgoView Memory (DEM)** links landmarks, target candidates and uncertain observations to the UAV keyframes that support them.
- **Ground Plan** translates this evidence into subgoals that Go2 can verify from the ground. The plan specifies what the robot should see, when to recover and when to hand control to the arm.
- **Stage-verifiable multi-agent self-supervised reinforcement learning (SSRL)** uses feedback from exploration, navigation, handoff and manipulation to refine the policies at each stage.

<div align="center">
  <img width="100%" src="assets/overview.png" alt="EvoVLA-2 framework showing the UAV memory, Go2 ground plan, verified handoff, arm policy and stage-specific learning signals">
</div>

## 📦Data and model resources

This release covers [ground planning](ground_plan_generator/README.md), [Go2 data collection](unitree0714/), navigation training and offline replay. The figure above shows the full research framework. The arm policy and an end-to-end three-robot launcher are outside this release.

| Resource | Source | Use |
| --- | --- | --- |
| EvoVLA-2 Go2 navigation weights | [Hugging Face](https://huggingface.co/AIGeeksGroup/EvoVLA-2/tree/main) | Eight-frame navigation inference and offline replay |
| UAV and Go2 recordings | [EvoVLA-2 dataset](https://huggingface.co/datasets/AIGeeksGroup/EvoVLA-2) | Aerial observations, navigation training and replay |
| Manipulation demonstrations | [Discoverse-L](https://huggingface.co/datasets/AIGeeksGroup/Discoverse-L) | Simulated manipulation tasks |
| Navigation initialization | [NaVILA-Llama3-8B-8F](https://huggingface.co/a8cheng/navila-llama3-8b-8f) | Eight-frame navigation fine-tuning |
| Ground planner | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Generate plans from keyframes and DEM |
| Example inputs | [DEM](ground_plan_generator/examples/dem_example.json) · [Ground Plan](ground_plan_generator/examples/ground_plan_example.json) | Validate the plan format locally |

### Download the Go2 navigation checkpoint

The [released checkpoint](https://huggingface.co/AIGeeksGroup/EvoVLA-2/tree/76776d74b9a6cb5780147d3b5dcf1ea58bf6c1be) is the Go2 navigation policy fine-tuned for 9,154 steps (approximately 29 epochs). It includes the language model and tokenizer, vision tower, multimodal projector and inference configuration. The download is approximately 17 GB.

From the root of the cloned repository, install the Hugging Face CLI and download the exact revision for this release.

```bash
python -m pip install "huggingface_hub==0.35.0"
hf download AIGeeksGroup/EvoVLA-2 \
  --revision 76776d74b9a6cb5780147d3b5dcf1ea58bf6c1be \
  --local-dir ./checkpoints/EvoVLA-2
```

Use `./checkpoints/EvoVLA-2` as `MODEL_PATH` for [offline replay](#-evaluation). Keep `config.json`, `llm/`, `vision_tower/` and `mm_projector/` together in this directory.

### Prepare the training data

For the default training split, download [the cleaned Go2 data](https://huggingface.co/datasets/AIGeeksGroup/EvoVLA-2/tree/main/data_dog/NaVILA-RealNav-Dog-Combined-Cleaned-20260813) and preserve its directory structure. Set `REALNAV_DATA_ROOT` to the directory containing `annotations.json` and `train/`. For your own recordings, use the [marked capture converter](scripts/convert_marked_capture_to_navila_vlnce_dog.sh).

## ⚙️Environment setup

Run commands from the repository root. With Python 3.10 or later, you can validate the bundled plan and its keyframe references without downloading weights or installing GPU dependencies.

```bash
git clone https://github.com/AIGeeksGroup/EvoVLA-2.git
cd EvoVLA-2
python3 ground_plan_generator/generate_ground_plan.py \
  --task "Find the red box" \
  --dem ground_plan_generator/examples/dem_example.json \
  --validate-plan ground_plan_generator/examples/ground_plan_example.json \
  --output /tmp/ground_plan.json
```

Validation prints `[OK] Valid Ground Plan` and exits. The CLI requires `--output` but only writes a new file in generation mode.

For navigation training and inference, use Linux x86-64, Conda and an NVIDIA GPU. The [setup script](environment_setup.sh) creates a Python 3.10 environment and installs the project's patched Transformers and DeepSpeed dependencies. See [pyproject.toml](pyproject.toml) for package versions.

```bash
bash environment_setup.sh evovla2
conda activate evovla2
python -m pip install websockets==12.0
```

For new plans, use a separate environment with PyTorch, `qwen-vl-utils` and a Transformers release that supports Qwen3-VL. Point `PYTHON_BIN` to that environment's interpreter. Replace the example image paths with the UAV views referenced by your DEM and a current Go2 view.

```bash
PYTHON_BIN=/path/to/planner/bin/python GPU_ID=0 \
bash ground_plan_generator/run_qwen3vl_ground_plan.sh \
  --task "Find the red box and stop within reach of the arm" \
  --dem ground_plan_generator/examples/dem_example.json \
  --uav-image kf_000=/path/to/uav_000.jpg \
  --uav-image kf_001=/path/to/uav_001.jpg \
  --ground-image /path/to/go2_current.jpg \
  --output /tmp/ground_plan.json
```

## 🔥 Training

Fine-tune the eight-frame navigation policy on Go2 observations and action labels. This example runs one GPU in the foreground. Set `MODEL_PATH` to a local NaVILA checkpoint and adjust the paths for your machine.

```bash
export REALNAV_DATA_ROOT=/path/to/NaVILA-RealNav-Dog-Combined-Cleaned-20260813
export MODEL_PATH=/path/to/navila-checkpoint
OUTPUT=train_out/checkpoints/evovla2-go2 \
CUDA_VISIBLE_DEVICES=0 GPUS_PER_NODE=1 RUN_IN_BACKGROUND=0 \
bash scripts/train/sft_8frames_realnav_dog.sh
```

To prepare a second training pass from execution feedback, provide the original capture sessions and their stage labels. The [offline SSRL builder](scripts/run_realnav_ssrl_dog.sh) filters examples by reward. A stop action alone does not establish a successful handoff.

```bash
SOURCE_DATA_ROOT="$REALNAV_DATA_ROOT" \
RAW_SESSIONS_ROOT=/path/to/raw-sessions \
STAGE_LABEL_MAP=/path/to/stage-labels.json \
OUTPUT_ROOT="$PWD/train_out/ssrl" \
bash scripts/run_realnav_ssrl_dog.sh
```

The default run prepares data only. To fine-tune on the retained examples, repeat the training command with `REALNAV_DATA_ROOT="$PWD/train_out/ssrl/sft_high_reward"` and a new `OUTPUT` directory.

### 🪟 Offline value learning

The [discrete CQL trainer](scripts/train_realnav_discrete_cql.py) learns an ensemble of action-value models from recorded transitions. It only accepts eligible transitions with valid labels. Run a two-step CPU check on the bundled fixture before training on your own rollouts.

```bash
python -m scripts.train_realnav_discrete_cql \
  evaluation/real_navila/tests/fixtures/rl_transitions.jsonl \
  --device cpu --steps 2 --batch-size 2 --min-transitions 1 \
  --output /tmp/evovla2-critic-smoke.pt
```

For a full run, use your own transition logs and the default minimum of 100 eligible transitions.

```bash
python -m scripts.train_realnav_discrete_cql /path/to/rl_transitions.jsonl \
  --output train_out/checkpoints/go2-critic.pt
```

## 📊 Evaluation

Run the planning and navigation unit tests. The second suite requires PyTorch and covers action encoding, candidate scoring, shadow policies and terminal labels.

```bash
python -m unittest discover -s ground_plan_generator -p 'test_*.py'
python -m unittest discover -s evaluation/real_navila/tests -p 'test_*.py'
```

For offline replay, activate the navigation environment and start the inference service with the [downloaded Go2 checkpoint](#download-the-go2-navigation-checkpoint) in one terminal.

```bash
conda activate evovla2
MODEL_PATH="$PWD/checkpoints/EvoVLA-2" \
bash evaluation/real_navila/run_navila_infer_service_dog.sh
```

In a second terminal, activate the same environment and replay ten annotated samples over WebSocket. The client connects to `127.0.0.1:8001` by default. No robot connection is required.

```bash
conda activate evovla2
ANNOTATIONS=/path/to/realnav-dataset/annotations.json LIMIT=10 \
RUN_DIR="$PWD/runs_navila_replay_dog" \
bash evaluation/real_navila/client/run_navila_replay_dataset_ws_client_dog.sh
```

Inspect `results.jsonl` for individual predictions, `summary.json` for aggregate results and `trajectory_summary.json` for per-trajectory results. Replay measures agreement with recorded actions. Physical task completion requires a separate robot trial.

## 🤖Visualization and simulation

To inspect the eight-frame observations sent to the model, run the [replay client](evaluation/real_navila/client/replay_dataset_ws_client_dog.py) in dry-run mode. It saves the input images and request metadata without starting the inference service.

```bash
ANNOTATIONS=/path/to/realnav-dataset/annotations.json \
DRY_RUN=1 LIMIT=1 RUN_DIR="$PWD/runs_navila_preview" \
bash evaluation/real_navila/client/run_navila_replay_dataset_ws_client_dog.sh
```

For simulated navigation, use a separate Python 3.10 environment and follow the [VLN-CE setup guide](https://github.com/jacobkrantz/VLN-CE#setup) to build Habitat-Sim and Habitat-Lab v0.1.7. Install the [evaluation dependencies](evaluation/requirements.txt) alongside the navigation dependencies above and pin `webdataset==0.1.103`. See the [Habitat compatibility fix](evaluation/scripts/habitat_sim_autofix.py) if you encounter NumPy errors.

Place the R2R annotations under `evaluation/data/datasets/R2R_VLNCE_v1-3_preprocessed/` and the Matterport3D scenes under `evaluation/data/scene_datasets/mp3d/`. Run a single evaluation worker from the `evaluation` directory.

```bash
cd evaluation
bash scripts/eval/r2r.sh /absolute/path/to/navigation-checkpoint 1 0 "0"
```

For physical Go2 data collection, install the [Unitree Python SDK](https://github.com/unitreerobotics/unitree_sdk2_python/tree/794fb2b3fd9165fd245a7b568698d9e97d8ac0a0) and set `UNITREE_SDK_ROOT` to its checkout. The [recording tools](unitree0714/) capture front-camera images, poses, velocities and manual annotations.

## 🫶Acknowledgements

We thank the authors of [NaVILA](https://navila-bot.github.io/), [VILA](https://github.com/NVlabs/VILA), Qwen3-VL and DISCOVERSE for their open-source contributions.
