# act_manipulation · v0.1.0（后续增加触觉和残差）

## 1.项目结构和环境安装

1. isaaclab环境

安装isaaclab2.2.1，同时isaacsim是5.1.0版本，看官方安装，那几个RL框架可以都安装上

2. act环境

我的设备，cpu是R7 9700X的CPU，GPU是RTX5060TI 16G  注意这里isaaclab安装最低显存要求是16G，运行内存最低32G
```bash
cd ~/isaac_space_01/act_manipulation

conda create -n env_act python=3.12 -y
conda activate env_act
conda install -c conda-forge ffmpeg -y  #会使用视频编码和解码，官方建议安装 FFmpeg
# 我的驱动是570用的CUDA12.8，在env_act下安装
python -m pip install --upgrade pip

python -m pip install \
  torch==2.10.0 \
  torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install torchcodec==0.10.0 \
  --index-url https://download.pytorch.org/whl/cpu

#安装 LeRobot ACT
python -m pip install \
  'lerobot[training]==0.7.0' \
  'torch==2.10.0' \
  'torchvision==0.25.0' \
  'torchcodec==0.10.0' \
  h5py
```
看看ACT有没有安装完成：
```bash
python -m pip check

python -c "from importlib.metadata import version; print('LeRobot:', version('lerobot'))"

python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; from lerobot.policies.act.modeling_act import ACTPolicy; print('LeRobot Dataset & ACT imports OK')"

lerobot-train --help
```

## 2.脚本化专家（IK状态机收集数据流程）

### 2.1 IK状态机设置

- 环境要求和状态机思路
    
    这里延续强化学习和实机部署的IK设置部分，可以适当让PD变得比较软，但是这里注意不能够让它抓不上东西的软弱，只是可以适当延长响应时间，这样抖动这些可能变小

```python
    cd ~/isaac_space_01/IsaacLab
    conda activate env_isaaclab
    ./isaaclab.sh -n #新建外部安装包
    # 然后改代码迁移过来，这里你用官方的lift做迁移也是可以，记得换你要的机械臂，我这里就还是lebai，放在assets里
    # 环境增加一个托盘，两个相机，在source/act_manipulation/act_manipulation/tasks/manager_based/lift/lift_env_cfg.py文件下：
    tray = AssetBaseCfg(……),
    wrist_camera = CameraCfg(……),
    front_camera = CameraCfg(……),# 参数自己看着设置，但是记得和自己要部署的尽量一样
```
- 机械臂配色对比

之前一直没给机械臂配色，因为没怎么用到视觉，现在ACT需要视觉输入，所以还是得配色的，先配一个粗糙版本的吧

<img src="./docx/机械臂腕部相机.png" width=300><img src="./docx/机械臂腕部相机彩色版.png" width=300>

### 2.2 专家数据收集
在env_isaaclab下
[这里链接一下收集数据的文件可以看看注释思路是什么](./scripts/record/scripted_act_data_colletion.py)
- 1.确认流程没有错误之后，专家数据成功率要100%，在scripts/record/下设置demo_recorder.py
- 2.把状态机文件也搬到这个文件夹下，增加要收集数据的代码scripted_act_data_colletion.py
- 3.运行修改好的代码看有没有收集5个episode_000000.hdf5
- 4.检查hdf5文件有没有问题，运行inspect_dataset.py会在开始中间和结束都截图看对不对，就是下面这张图
- 5.检查自己对物体的随机域化有没有设置错误，不能只录一个位置的动作，运行initial_position_test.py看输出的物体位置是不是随机的

<img src="./docx/数据收集检查图片彩色版.png" width=400>



## 3.数据处理（Schema、转换与回放验证）

### 3.1 将hdf5的数据转换为LeRobot Dataset的数据格式

- 在env_act的环境下，检查收集的数据格式运行scripts/act/inspect_hdf5.py
- 同样环境下运行convert_hdf5_to_lerobot.py,完成从 HDF5 的 uint8、HWC 格式到 LeRobot 的归一化、CHW 格式转换
### 3.2 数据集总体信息
第一轮和第二轮数据收集

| 项目 | 实际数据1 | 实际数据2 |
|---|---|---|
| 数据格式 | HDF5 (.hdf5) | HDF5 (.hdf5) |
| Episode 数量 | 200 | 200 |
| 总帧数 | 13,662 | 13,662✖2.5 |
| 最小帧数 | 66 | 66✖2.5 |
| 最大帧数 | 72 | 72✖2.5 |
| 平均帧数 | 68.31 | 68.31✖2.5 |
| 采集频率 | 10 Hz | 25 Hz |
| 图像分辨率 | 320 × 180 | 320 × 180 |
| 相机数量 | 2（Wrist + Front） | 2（Wrist + Front） |
| 机械臂 | Lebai LM3 + LMG90 | Lebai LM3 + LMG90 |
| 专家控制方式 | IK + FSM 状态机 | IK + FSM 状态机 |
| 是否同时收集深度图 | 否 | 是 |

### 3.3 HDF5 数据字段

以下是单条 Episode 的数据结构。T 表示当前 Episode 的帧数。

| 数据路径 | Shape（单条 Episode） | 数据类型 | 数据含义 |
|---|---|---|---|
| action | (T, 8) | float32 | 末端目标位姿及夹爪控制 |
| fsm_state | (T,) | int64 | 状态机当前状态 |
| object_position | (T, 3) | float32 | 方块世界坐标 |
| observations/ee_pose | (T, 7) | float32 | 末端位姿 |
| observations/images/wrist | (T, 180, 320, 3) | uint8 | 腕部 RGB 图像 |
| observations/images/front | (T, 180, 320, 3) | uint8 | 外部 RGB 图像 |
| observations/qpos | (T, 12) | float32 | 12 维关节位置 |
| observations/qvel | (T, 12) | float32 | 12 维关节速度 |
| timestamp | (T,) | float64 | 采集时间戳 |

### 3.4 HDF5 根属性（Root Attributes）

| 属性名称 | 示例值 | 含义 |
|---|---|---|
| action_format | x,y,z,qw,qx,qy,qz,gripper | 动作维度定义 |
| fps | 10 | 数据采集频率 |
| num_frames | 70 | 示例 Episode 帧数 |
| fsm_done | True | 状态机执行完成 |
| success | -1 | 成功标记，当前未有效标注 |
| termination_reason | fsm_completed | 终止原因 |
| joint_names | 12 个关节名称 | 关节排列顺序 |

### 3.5 数据质量检查结果

- 状态说明

| 检查项目 | 检查结果 | 说明 |
|---|---|---|
| Episode 完整性 | 通过 | 200 条数据均已保存 |
| 图像数据 | 通过 | 双相机 RGB 数据完整 |
| 关节状态 | 通过 | qpos、qvel 维度正常 |
| 动作数据 | 通过 | 8 维动作，包含夹爪开合 |
| 状态机完成 | 通过 | 200 条均为 True |
| 成功标签 | 待完善 | success 全部为 -1 |
| 深度图数据 | 未采集 | 当前版本只使用 RGB |

2. hdf5转换成lerobot的数据
```bash
cd ~/isaac_space_01/act_manipulation
conda activate env_act

python scripts/act/convert_hdf5_to_lerobot_25hz.py \
    --scan-only  #检查FPS、时间戳、RGB、Depth、34维状态所需字段和成功标签。
#如果成功轨迹不足200条，但想先用现有成功数据训练
python scripts/act/convert_hdf5_to_lerobot_25hz.py \
    --allow-fewer-successes
# 然后正式转换数据：
python scripts/act/convert_hdf5_to_lerobot_25hz.py
```

## 4.ACT训练配置、依赖版本、checkpoint 说明

### 4.1第一轮ACT训练的参数设置：
| 参数 | 建议值 | 原因 |
|---|---|---|
| batch_size | 8 | 先保证显存稳定 |
| chunk_size | 30 | 预测未来 3 秒 |
| n_action_steps | 10 | 每执行 1 秒重新推理 |
| learning rate | 1e-5 | ACT 默认学习率 |
| steps | 30000 | 第一轮基线训练 |
| vision backbone | ResNet18 | ACT 默认视觉骨干 |
| use_vae | True | 保留 ACT 原始结构 |

运行指令：(暂时不传huggingface,这里还需要注意的是batch_size，不一定是越大越好，需要根据这个任务情况和电脑配置情况)
较大的 batch 不一定带来更好的泛化能力。第一轮应该先获得一个可靠的训练基线
```bash

conda activate env_act
cd ~/isaac_space_01/act_manipulation

lerobot-train \
    --dataset.repo_id=local/lebai_lm3_pick_place_v1 \
    --dataset.root=datasets/lerobot/lebai_lm3_pick_place_v1 \
    --policy.type=act \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.chunk_size=30 \
    --policy.n_action_steps=10 \
    --batch_size=8 \
    --steps=30000 \
    --output_dir=outputs/train/act_lebai_lm3_v1 \
    --job_name=act_lebai_lm3_v1
    #是否开启训练参数查看：
    --trackio.enable=true \
    --trackio.project=<名字>
    #评估代码
    python scripts/act/eval_act_isaaclab_v2.py     --checkpoint /home/l/isaac_space_01/act_manipulation/outputs/train/act_lebai_lm3_v6/checkpoints/060000/pretrained_model     --num-episodes 1
    # 实验3和实验4的评估代码：
    set -o pipefail

    python scripts/act/eval_act_isaaclab_v7.py \
        --checkpoint outputs/train/act_lebai_lm3_25hz/checkpoints/060000/pretrained_model \
        --policy-fps 25 \
        --max-policy-steps 240 \
        --success-stable-steps 13 \
        --num-episodes 100 \
        --output-dir outputs/eval/act_lebai_lm3_25hz \
        --headless \
        2>&1 | grep --line-buffered -v '^\[DEBUG\]'
```

## 5.效果分析Loss、成功率、失败案例
### 5.1 实验设计和数据使用设计
Observation / Action 数据使用矩阵
[成功率记录文档](./docx/数据记录.docx)

☑ 表示当前实验已经使用；☐ 表示待选择。实验 1 根据当前实际训练配置预填。
实验123使用的是数据第一版，实验45使用的是数据第二版

| 数据字段 | 数据格式 | 实验 1 | 实验 2 | 实验 3 | 实验 4 | 实验 5 |
|---|---|---|---|---|---|---|
| Wrist RGB | (3,180,320) | ☑ | ☑ | ☑ | ☑ | ☑ |
| Front RGB | (3,180,320) | ☑ | ☑ | ☑ | ☑ | ☑ |
| Joint Position | (12,) | ☑ | ☑ | ☑ | ☑ | ☑ |
| Joint Velocity | (12,) | ☐ | ☑ | ☑ | ☑ | ☑ |
| EE Pose | (7,) | ☐ | ☑ | ☑ | ☑ | ☑ |
| Object Position | (3,) | ☐ | ☐ | ☑ | ☑ | ☐ |
| FSM State | (1,) | ☐ | ☐ | ☐ | ☐ | ☐ |
| Depth Image |  | 未采集 | 未采集 | 未采集 | 采集未使用 | 采集未使用 |
| Action Label | (8,) | ☑ | ☑ | ☑ | ☑ | ☑ |

实验设计表格：
| 实验记录 | 实验 1 | 实验 2 | 实验 3 | 实验 4 | 实验 5 |
|---|---|---|---|---|---|
| 实验名称 | ACT Baseline | 待定 | 待定 | 待定 | 待定 |
| Batch Size | 8 | 8 | 8 | 8 | 9 |
| Chunk Size | 30 | 30 | 30 | 75 | 75 |
| Action Steps | 10 | 10/18/22/25/30 | 10 | 10/20/30/40 | 20/30/35/40/45/50 |
| Learning Rate | 1e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 |
| Training Steps | 30000 | 60000 | 60000 | 60000 | 60000 |
| Vision Backbone | ResNet18 | ResNet18 | ResNet18 | ResNet18 | ResNet18 |
| VAE | True | True | True | True | True |
| Train L1 Loss | 待填写 | — | — | — | — |
| Validation L1 Loss | 待填写 | — | — | — | — |
| KL Loss | 待填写 | — | — | — | — |
| 抓取成功率% | 0 | 0/59/99/100/99 | 35 | 40/80/96/97 | 35/71/88/90/92/65 |
| 放置成功率% | 0 | 0/59/99/100/99 | 35 | 40/80/96/97 | 35/71/88/90/92/65 |
| 完整任务成功率% | 0 | 0/59/99/100/99 | 35 | 40/80/96/97 | 35/71/88/90/92/65 |
| 平均推理时间 | 0 | — | — | — | — |
| 实验结论 | 0 | — | — | — | — |

### 5.2 前期验证实验实验结果(实验1234)

实验1和实验二一开始都没对上，视频如下,右边是IK的专家视频

<img src="./docx/非rel数据收集v1和v2的评估视频结果.gif" width=400> <img src="./docx/IK的专家动作视频.gif" width=400>

实验3的结果视频，成功率大概35%

<img src="./docx/实验3的结果视频成功率35%25.gif" width=400> <img src="./docx/实验3的35%25的成功率.png" width=400>

实验4的结果视频，同样为100次评估，这里展示成功率比较高的两个策略输出步的视频
左边`model.config.n_action_steps = 40`成功率为97%
右边`model.config.n_action_steps = 30`成功率为96%

<img src="./docx/策略一次输出40步带方块相对位置效果图.gif" width=400> <img src="./docx/策略一次输出30步带方块相对位置效果图.gif" width=400>

### 5.3 移除物块相对位置输入的 ACT 消融实验(实验5)

- 实验输入设置更改

    本次实验保持25Hz双视角RGB输入、75步Action Chunk、ResNet18骨干网络及原有训练参数不变，将机器人状态输入由34维减少至31维，移除仿真提供的物块相对位置真值。

    模型经过60,000步训练，Trackio记录显示L1重建损失和总体训练损失持续下降并逐渐趋于稳定，未观察到明显的训练发散现象。

    <img src="./docx/实验5的trackio结果图1.png" width=300> <img src="./docx/实验5的trackio结果图2.png" width=300>

- 实验结果分析

    本实验在移除物块相对位置真值后，固定25Hz双相机输入、ResNet18骨干网络、`chunk_size=75`及同一60K训练Checkpoint，仅调整推理阶段的`n_action_steps`。

    | n_action_steps | 执行时间 | 成功次数 | 成功率 |
    |---|---|---|---|
    | 30 | 1.2s | 71/100 | 71% |
    | 35 | 1.4s | 88/100 | 88% |
    | 40 | 1.6s | 90/100 | 90% |
    | 45 | 1.8s | 92/100 | 92% |
    | 50 | 2.0s | 65/100 | 65% |

    实验发现，随着动作块执行长度由30步增加至45步，闭环成功率由71%提升至92%；但继续增加至50步时，成功率下降至65%。

    结果表明，ACT的动作执行长度与闭环任务性能密切相关。过短的执行长度可能破坏预测轨迹的连续性，而过长的执行长度可能降低策略根据新观测修正偏差的能力。

    *** 当前35～45步均取得较高成功率，其中45步达到最高观测成功率92%。后续将分析不同执行长度下的失败轨迹，进一步验证性能变化的具体机制。**

- 突然又测试了一下之前的10HZ，实验结果如下：上面的表格也有记录但是这里单独分析一下原因

    | 模型 | Chunk Size | 执行步数 | 执行时间 | 成功率 |
    |---|---|---|---|---|
    | 10Hz / 31D | 30 | 18 | 1.8s | 59% |
    | 10Hz / 31D | 30 | 25 | 2.5s | 100% |
    | 10Hz / 31D | 30 | 30 | 3.0s | 99% |
    | 25Hz / 31D | 75 | 30 | 1.2s | 71% |
    | 25Hz / 31D | 75 | 45 | 1.8s | 92% |
    | 25Hz / 31D | 75 | 50 | 2.0s | 65% |
    这里核心的问题不是模型有没有学会这个抓取放置，而是这个跃变的原因是什么

    基本成功的都是这样的视频就是说我就不重复放了：

    <img src="./docx/策略一次输出30步没有方块相对位置效果图.gif" width=400>

### 5.4 LeRobot 0.7.0 用什么看训练曲线
- 使用`trackio show --project lebai_act_25hz`看，像tensorboard
使用实验5训练的图进行分析，图片在5.3那里

| 指标 | 图中现象 | 判断 |
|---|---|---|
| L1 Loss | 从约0.2持续下降，末期接近0.02 | 训练动作重建误差明显降低 |
| KL Loss | 早期快速下降，后期接近0 | 潜变量使用情况值得关注 |
| Total Loss | 快速下降后趋于平稳 | 未见明显训练发散 |
| Gradient Norm | 从较高水平逐渐下降并稳定 | 未见持续的梯度爆炸 |
| Learning Rate | 始终约1e-5 | 符合你设置的固定学习率 |
| Samples/s | 约155～157 | 训练吞吐量较稳定 |

### 5.5 DAgger和HIL怎么实现
#### 5.5.1 纯游戏手柄遥操作

- 初始化 Se3Gamepad并确认正确识别手柄
```bash
lsusb #找游戏手柄设备
sudo apt update #安装检测工具
sudo apt install joystick evtest
ls -l /dev/input/js*   #检查设备，如果是js0
jstest --normal /dev/input/js0  #然后动一动手柄看数值变化
python scripts/record/teleop_test_gamepad_isaaclab.py  #查看isaaclab有没有识别上手柄名字和操作变化
```



实现 7D 输入到现有 8D Action 的转换



控制 LM3 完成抓取、搬运和放置
采集 5 条左右人工示教



回放 HDF5，检查时间戳和动作连续性

#### 5.5.2 ACT + 人工接管
ACT 自主执行



检测到即将失败时暂停策略



手柄接管并完成恢复



记录人工控制区间



清除 ACT 旧动作队列



重新推理并交还控制权

#### 5.5.3训练与对照

---

## 6. SmolVLA 微调与闭环评估（25Hz / 31D）

> 详细调试记录保存在 [GEMINI.md](./GEMINI.md)，新代码统一整理在 [scripts/smolvla/](./scripts/smolvla/) 下（旧目录 `smolvla_lebai/` 仅保留预训练基座权重，旧脚本已弃用）。

### 6.1 配置要点（与 ACT 实验 5 公平对比）
- **同一份数据**：直接使用 `datasets/lerobot/lebai_lm3_pick_place_25hz_noobject_position`（25 Hz、双 RGB + 31D 本体状态，**无物体坐标真值**，160 train / 40 val），语言指令固定为 `Pick up the cube and place it into the tray.`。
- **独立环境**：训练/推理用 `.conda/smolvla_lebai`（在 `env_act` 基础上加装 `transformers` 与 `num2words`），仿真仍用 `env_isaaclab`，双进程通信互不冲突。
- **关键训练参数**（`scripts/smolvla/train_smolvla_25hz.yaml`）：
  - 基座 `lerobot/smolvla_base`（总参 450M，冻结视觉与 VLM 仅微调 **100M Action Expert** + `state_proj`）
  - `batch_size=16`、`bf16`、`steps=20000`（320,000 样本 ≈ 11.5 epoch，峰值显存仅 **4.52 GB**，耗时 2h 36m）
  - `chunk_size=50`（2.0s），学习率 `1e-4 → 2.5e-6`（warmup 1000 步 + 余弦退火）
  - *（旧版失败根因：仅 `bs=1` 训 1000 步严重欠训练，且 `n_action_steps=10` 过短 + 评估截断在 95 步）*

### 6.2 常用命令
```bash
cd ~/isaac_space_01/act_manipulation

# 1. 启动微调（自动复用本地离线缓存，每 5000 步存一次 checkpoint）
bash scripts/smolvla/train_smolvla_25hz.sh

# 2. 查看 Trackio 训练曲线
HF_HOME=$PWD/.cache/huggingface .conda/smolvla_lebai/bin/trackio show --project lebai_smolvla_25hz

# 3. 验证集离线误差检查（40 集 val）
.conda/smolvla_lebai/bin/python scripts/smolvla/eval_smolvla_offline.py \
  --checkpoint outputs/train/smolvla_lebai_25hz_31d/checkpoints/020000/pretrained_model --episodes 40

# 4. Isaac Lab 闭环评估（在 env_isaaclab 环境下运行，支持 --action-steps 扫参）
conda activate env_isaaclab
python scripts/smolvla/eval_smolvla_isaaclab.py \
  --checkpoint outputs/train/smolvla_lebai_25hz_31d/checkpoints/020000/pretrained_model \
  --action-steps 35 --num-episodes 100 --seed 2026 \
  --output-dir outputs/eval/smolvla_25hz_31d_20k_n35_test100 --headless
```

### 6.3 实验结果（训练收敛 + 闭环对比）

**① 离线验证（40 集 val，训练 loss 最终降至 `0.005`）：**

| Checkpoint | 全阶段 XYZ MAE | 旋转误差 | 夹爪切换窗口准确率 |
|---|---:|---:|---:|
| 旧版 `1k (bs=1)` | 34.33 mm | 7.33° | 59.06% |
| 新版 `005000` | 11.39 mm | 0.66° | 94.56% |
| 新版 `010000` | 6.52 mm | 0.40° | 96.00% |
| 新版 `020000` | **3.83 mm** | **0.17°** | **97.00%** |

**② Isaac Lab 闭环评估（`020000` 检查点，`bf16`，与 ACT 实验 5 同环境同判据）：**

- 20 集 `n_action_steps` 扫参（固定种子 `2026`）：
  `15 → 55%` | `20 → 80%` | `25 → 75%` | `30 → 85%` | **`35 → 90%`** | `40 → 80%` | `45 → 80%` | `50 → 75%`
- 100 集正式基准对比（25 Hz / 31D，无物体位置真值）：

| 模型 | 参数与设定 | 最优 `n_action_steps` | 100 集成功率 | 均摊推理延迟 |
|---|---|---:|---:|---:|
| ACT（实验 5） | `chunk=75`, `bs=8`, 60k 步 | 45 (1.8s) | **92%** (92/100) | — |
| **SmolVLA（本次）** | `chunk=50`, `bs=16`, 20k 步（仅训 Expert） | **35 (1.4s)** | **81%** (81/100) | **4.80 ms/步** |

25Hz的数据，--action-steps 35下，smolvla的评估结果视频,其实我感觉有点抖，比初始的ACT好像要抖一点

<img src="./docx/smolvla在25HZ相机数据下的微调结果.gif" width=400>


### 6.4 关键结论
1. **同样受 `n_action_steps` 影响**：执行过短（15 步 = 0.6s）易在专家等待阶段停滞（55%），过长（50 步 = 2.0s）纠偏不足（75%），**30–35 步（1.2–1.4s）表现最优**。
2. **失败全集中在抓取对准**：100 集测试中抓起后放入托盘成功率达 **81/81（100%）**；全部 19 次失败均为抓取偏离 2–3 cm（近半位于远端 `x > 0.45 m`）。
3. **后续提分方向**：本次冻结了 VLM 与视觉编码器以换取低显存（4.5 GB），后续可尝试解冻 VLM 语言层（`train_expert_only=false`）或结合 5.5 节的 DAgger / HIL 针对远端抓取纠偏。

1111
