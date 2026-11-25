# EvoVLA-2

EvoVLA-2 基于 NaVILA，包含从无人机前视观测生成地面导航计划、用 Go2 采集记录构造训练样本，以及对导航模型做微调和离线回放评测的代码。规划、训练和推理各有独立入口，可以分别运行。

| 模块 | 入口 | 输入与输出 |
| --- | --- | --- |
| 地面导航规划 | [ground_plan_generator](ground_plan_generator/README.md) | 根据无人机关键帧、语义记忆和可选的地面图像生成 Ground Plan JSON |
| Go2 实机采集 | [unitree0714](unitree0714/) | 记录前视图像、位姿、速度和人工标记 |
| 数据准备 | [数据转换脚本](scripts/convert_marked_capture_to_navila_vlnce_dog.sh) · [离线样本构建](scripts/run_realnav_ssrl_dog.sh) | 将采集记录转换为多帧导航样本，根据回报筛选微调数据 |
| 模型微调 | [训练入口](scripts/train/sft_8frames_realnav_dog.sh) | 从基础权重和标注生成导航模型检查点 |
| 推理与评测 | [推理服务](evaluation/real_navila/run_navila_infer_service_dog.sh) · [离线回放](evaluation/real_navila/client/run_navila_replay_dataset_ws_client_dog.sh) | 通过 WebSocket 返回动作，按标注回放并记录预测 |
| 离线强化学习 | [离散 CQL 训练](scripts/train_realnav_discrete_cql.py) | 从带终止标签的有效转移样本训练动作价值模型 |

## 运行示例

在仓库根目录运行下列命令。验证附带的计划示例只需要 Python 3.10，无需下载权重。

```bash
python ground_plan_generator/generate_ground_plan.py \
  --task "Find the red box" \
  --dem ground_plan_generator/examples/dem_example.json \
  --validate-plan ground_plan_generator/examples/ground_plan_example.json \
  --output /tmp/ground_plan.json
```

生成新计划需要实际图像、Qwen3-VL 权重及支持该模型的 Transformers 环境。NaVILA 训练使用单独的 Python 3.10、PyTorch 和 CUDA 环境。上游安装脚本针对 Linux x86_64，依赖版本见 [pyproject.toml](pyproject.toml)。模拟器安装、R2R / RxR 数据准备和上游引用见 [NaVILA 说明](docs/NaVILA.md)。

```bash
bash environment_setup.sh evovla2
conda activate evovla2
python -m pip install websockets==12.0
```

微调需要自行准备模型权重和数据。`REALNAV_DATA_ROOT` 应包含 `annotations.json` 和 `train/` 图像目录。以下命令使用一张 GPU，在前台训练。可以通过 `OUTPUT` 指定检查点目录。

```bash
MODEL_PATH=/path/to/navila-checkpoint \
REALNAV_DATA_ROOT=/path/to/realnav-dataset \
CUDA_VISIBLE_DEVICES=0 GPUS_PER_NODE=1 RUN_IN_BACKGROUND=0 \
bash scripts/train/sft_8frames_realnav_dog.sh
```

在两个终端分别启动推理服务和回放客户端。客户端默认连接本机的 8001 端口，按标注发送图像并保存动作预测。执行这组命令无需连接机器人。

```bash
# 终端 1
MODEL_PATH=/path/to/finetuned-checkpoint \
bash evaluation/real_navila/run_navila_infer_service_dog.sh

# 终端 2
ANNOTATIONS=/path/to/realnav-dataset/annotations.json LIMIT=10 \
bash evaluation/real_navila/client/run_navila_replay_dataset_ws_client_dog.sh
```

实机客户端另外依赖 Unitree 官方 SDK。在机器人上按 SDK 说明安装依赖，并将 `UNITREE_SDK_ROOT` 指向 SDK 源码目录。开发版本为 `794fb2b`。[Unitree SDK](https://github.com/unitreerobotics/unitree_sdk2_python/tree/794fb2b3fd9165fd245a7b568698d9e97d8ac0a0)

## 测试

第一组测试覆盖计划格式和关键帧引用。第二组需要 PyTorch，覆盖动作编码、候选评分、影子策略和终止标签处理。

```bash
python -m unittest discover -s ground_plan_generator -p 'test_*.py'
python -m unittest discover -s evaluation/real_navila/tests -p 'test_*.py'
```

## 来源与许可

本仓库保留了 NaVILA / VILA 的代码、版权声明和 Apache-2.0 许可证。基础模型、数据集和外部 SDK 的获取方式见各自项目。[NaVILA](https://navila-bot.github.io/) · [LICENSE](LICENSE)
