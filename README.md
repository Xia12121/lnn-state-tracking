# LNN State Tracking — 实验代码

按照 `LNN_State_Tracking_Research_Plan.md` 实现的最小可运行实验框架。

## 安装

```bash
conda create -n lnn-state-tracking python=3.10 -y
conda activate lnn-state-tracking
pip install -r requirements.txt
python test_setup.py
```

## 一键跑

```bash
# Phase 1: parity（最关键的实验）
python -m src.run_all --task parity --hidden 64 --epochs 50 --seeds 42 123 456

# Phase 2: 其它状态追踪任务
python -m src.run_all --task mod3 --hidden 64
python -m src.run_all --task dyck1 --hidden 64
python -m src.run_all --task mqar --hidden 128

# Phase 3: 长度泛化（在 train_lengths 上训练，在 test_lengths 上评估）
python -m src.run_all --task parity --train-lengths 20 40 --test-lengths 20 40 80 160 256 512

# Phase 4: 消融 + Jacobian 特征值追踪
python -m src.run_all --task parity --models CfC CfC-fixed-tau CfC-linear --track-eigenvalues
```

结果保存在 `results/<task>/<run-id>.json`，图表在 `figures/`。

## 项目结构

```
src/
  data/         # parity, modular counting, Dyck-1, MQAR
  models/       # CfC/LTC (ncps), LSTM/GRU, minimal Mamba/S4D, diagonal LRNN, CfC 消融
  training/     # 通用训练 + 长度泛化评估
  analysis/     # Jacobian 特征值追踪、绘图
  run_all.py    # 入口
configs/        # 各任务的 yaml 默认值
```

模型注册表在 `src/models/registry.py`，新增模型只要在那里加一行。
