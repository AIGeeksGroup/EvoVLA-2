# DEM to Ground Plan

该目录使用本机 `Qwen3-VL-8B-Instruct`，将无人机前视关键帧、Drone-EgoView Memory（DEM）和可选的机器狗当前图像转换为经过校验的 Ground Plan JSON。

## DEM 包含什么

DEM 不是 BEV、占据栅格或全局 metric map，而是一份带证据引用的前视语义记忆：

- `keyframes`：筛选后的 UAV 前视关键帧，含 `id`、图像路径、时间、caption、可见物体和置信度。
- `visual_anchors`：门框、走廊边界、桌子、显著颜色物体等可供机器狗重新识别的稳定视觉锚点。
- `target_candidates`：目标候选的类别、外观描述、证据帧和置信度，候选不等于已确认目标。
- `topological_events`：经过开口、进入新区域、看到目标候选等弱拓扑事件，不表示精确位置。
- `action_trace`：UAV 的中层动作及观测结果，用来解释关键帧之间的观察顺序。
- `goal_hypotheses`：目标可能位置及证据和置信度。
- `uncertainties`：遮挡、视角差异、候选歧义和地面可通行性未知等风险。
- `platform_constraints`：机器狗必须使用本地避障、不能把 UAV 可见自由空间直接当作可通行空间等约束。

完整字段示例见 [`examples/dem_example.json`](examples/dem_example.json)。至少需要一个具有唯一 `id` 的 `keyframes` 项。

## 运行

DEM 中的 `image_path` 可以是相对 DEM 文件的路径，也可以用 `--uav-image ID=PATH` 覆盖。建议同时提供机器狗当前前视图，以减轻 UAV/地面跨视角差异。

```bash
cd EvoVLA-2

GPU_ID=1 ground_plan_generator/run_qwen3vl_ground_plan.sh \
  --task "找到红色箱子并到达机械臂可操作位置" \
  --dem ground_plan_generator/examples/dem_example.json \
  --uav-image kf_000=/path/to/uav_000.jpg \
  --uav-image kf_001=/path/to/uav_001.jpg \
  --ground-image /path/to/go2_current.jpg \
  --output /path/to/ground_plan.json
```

默认权重路径为 `Qwen/Qwen3-VL-8B-Instruct`。可用 `QWEN_MODEL`、`GPU_ID` 和 `PYTHON_BIN` 环境变量覆盖。模型输出采用确定性解码，格式错误时默认带原始视觉证据自动修复一次。

只校验已有结果、不加载模型：

```bash
python ground_plan_generator/generate_ground_plan.py \
  --task placeholder \
  --dem ground_plan_generator/examples/dem_example.json \
  --output /tmp/unused.json \
  --validate-plan ground_plan_generator/examples/ground_plan_example.json
```

运行单元测试：

```bash
cd ground_plan_generator
python -m unittest -v test_generate_ground_plan.py
```

## 是否需要 SFT

第一阶段不需要。Ground Plan 是受约束的结构化生成任务，Qwen3-VL 已具备图像理解、指令遵循和 JSON 生成能力；高质量 prompt、固定 schema、证据引用、程序校验和失败重试通常足以建立可运行 baseline。

先在真实 episode 上评估：JSON 有效率、锚点一致性、计划可执行率、错误停止率和 handoff 成功率。若格式已经稳定，但持续出现领域性语义错误，例如 UAV/机器狗跨视角匹配失败、把不可通行区域写进计划、子目标粒度不适合 NaVILA，才收集人工修正的 `(task, images, DEM) -> Ground Plan` 样本进行 LoRA/SFT。SFT 用来学习领域判断，不应替代 schema 校验和安全约束。

建议积累至少数百条高质量修正样本后再决定是否训练，并保留当前零样本版本作为对照实验。
