# DEM to Ground Plan

This module runs `Qwen3-VL-8B-Instruct` locally to generate a validated Ground Plan in JSON format. It takes front-facing UAV keyframes, Drone-EgoView Memory (DEM) and, optionally, a current image from the Go2 quadruped's front camera.

## What does DEM contain?

DEM records what the UAV observed and links each observation to supporting visual evidence. It works without a bird's-eye view (BEV), an occupancy grid or a global metric map.

- `keyframes` stores selected front-facing UAV images with an `id`, image path, timestamp, caption, visible objects and confidence score.
- `visual_anchors` identifies stable landmarks that Go2 can recognize from the ground, such as door frames, corridor boundaries, tables and objects with distinctive colors.
- `target_candidates` lists possible matches for the target, including their categories, appearance, supporting frames and confidence scores. Each match still needs confirmation.
- `topological_events` records events such as passing through an opening, entering a new area or spotting a potential target. These events describe relative movement without assigning exact coordinates.
- `action_trace` pairs the UAV's mid-level actions with their observed outcomes to explain the sequence of keyframes.
- `goal_hypotheses` lists possible target locations, the evidence for each and the associated confidence scores.
- `uncertainties` records occlusions, viewpoint differences, ambiguous matches and areas where ground access remains uncertain.
- `platform_constraints` specifies the quadruped's operating limits. Go2 must use local obstacle avoidance and verify that spaces visible from the air are traversable on the ground.

See [the example DEM](examples/dem_example.json) for the full structure. The `keyframes` array must contain at least one entry, and each entry must have a unique `id`.

## Running the planner

### Generate a Ground Plan

Each `image_path` can be relative to the DEM file. Use `--uav-image ID=PATH` to override individual paths. Including a current front-camera image from Go2 helps the model match aerial landmarks to the ground view.

From the parent directory of the cloned repository, run the following commands with your own image and output paths.

```bash
cd EvoVLA-2

GPU_ID=1 ground_plan_generator/run_qwen3vl_ground_plan.sh \
  --task "Find the red box and stop where the robotic arm can reach it." \
  --dem ground_plan_generator/examples/dem_example.json \
  --uav-image kf_000=/path/to/uav_000.jpg \
  --uav-image kf_001=/path/to/uav_001.jpg \
  --ground-image /path/to/go2_current.jpg \
  --output /path/to/ground_plan.json
```

The default model is `Qwen/Qwen3-VL-8B-Instruct`. Set `QWEN_MODEL`, `GPU_ID` and `PYTHON_BIN` to select a different checkpoint, GPU or Python interpreter.

The planner uses deterministic decoding. If the output fails validation, the planner makes one repair attempt by default using the original visual evidence.

### Validate an existing plan

Run this command from the repository root to check the [example Ground Plan](examples/ground_plan_example.json) without loading the model. The CLI requires `--output`, but validation leaves that path untouched.

```bash
python ground_plan_generator/generate_ground_plan.py \
  --task placeholder \
  --dem ground_plan_generator/examples/dem_example.json \
  --output /tmp/unused.json \
  --validate-plan ground_plan_generator/examples/ground_plan_example.json
```

### Run the unit tests

Start from the repository root.

```bash
cd ground_plan_generator
python -m unittest -v test_generate_ground_plan.py
```

## Is supervised fine-tuning required?

Start with a zero-shot baseline. Qwen3-VL can interpret images, follow instructions and generate structured JSON. A clear prompt, a fixed schema, explicit evidence references, programmatic validation and a repair pass are usually sufficient for an initial implementation.

Evaluate the baseline on real episodes. Measure the valid JSON rate, landmark consistency, the fraction of executable plans, the false stop rate and the handoff success rate.

Consider supervised fine-tuning (SFT) once the output format is reliable but domain-specific errors persist. For example, the planner may fail to match landmarks across UAV and Go2 views, route Go2 through an inaccessible area or choose subgoals that are too broad or too detailed for NaVILA.

Collect human-corrected `(task, images, DEM) -> Ground Plan` examples for these cases. Aim for at least several hundred high-quality examples before deciding whether to fine-tune with LoRA or full SFT. Keep the zero-shot planner as a baseline for comparison, and retain schema validation and safety constraints throughout.
