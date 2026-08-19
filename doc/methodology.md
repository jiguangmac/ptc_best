# 方法论 — PTC 分类（resnet50 + TN5000 外部数据）

> 本文档描述**实际执行**的训练与推理方法，对应本目录中 `code/train_cls.py`、
> `checkpoints/ptc/`（5 折权重）与 `logs/`（训练/测试日志）。
> 生成日期：2026-08-19。

---

## 1. 任务定义

| 项 | 内容 |
|---|---|
| 任务 | 输入甲状腺超声图像，预测结节是否为 PTC（甲状腺乳头状癌） |
| 类别 | `ptc` / `non_ptc_pathology`（二分类） |
| 评价指标 | **Macro F1**（主办方指标）、Balanced Accuracy、Accuracy |
| 标签来源 | 患者 `nodule_1.Histopathology` 字段：含 "papillary"/"ptc" → `ptc`，其余 → `non_ptc_pathology` |

## 2. 实际运行环境

| 组件 | 版本/配置 |
|---|---|
| 硬件 | 8× RTX 3090（24GB），本任务与其他实验并行使用 GPU 0/1/2 |
| conda 环境 | `thyroid`，Python 3.10.20 |
| PyTorch | 2.5.1+cu124（匹配驱动 CUDA 12.4） |
| torchvision | 0.20.1 |
| 其他 | scikit-learn 1.7.2、pandas 2.3.3、MONAI 1.5.2（环境层面） |

> 注意：与项目早期 methodology.md 中记录的"单卡 6GB / PyTorch 2.11"不同，
> 本任务实际在 8×3090 集群上完成。

## 3. 数据

### 3.1 主数据（ThyroidXL）

| 集合 | 图像数 | 患者数 | PTC 有效样本 |
|---|---|---|---|
| 训练集 | 9541 | 3354 | **1652**（216 non_ptc / 1436 ptc，少数类仅 13.1%） |
| 测试集 | 2094 | 739 | **578**（41 non_ptc / 537 ptc） |

数据准备流程（脚本在原始项目 `src/` 中，本发布目录未含）：

```bash
# 1. 由注释 JSON 生成扁平 metadata（每行一张图，Linux 绝对路径）
python prepare_metadata.py --root ../data --out_dir data
#    → data/train_metadata.csv (9541 行)
#    → data/test_metadata.csv  (2094 行)

# 2. 筛出有 PTC 标签的测试行（578 行，评估用）
#    → data/test_metadata_ptc.csv
```

训练输入为 `data/train_metadata.csv`，脚本内部筛出 `ptc` 列非空的 1652 条主数据。

### 3.2 外部数据（TN5000）

| 项 | 内容 |
|---|---|
| 来源 | figshare 文章 28455641（TN5000，甲状腺超声公开数据集） |
| 格式 | VOC：5000 张 JPEG + 5000 个 XML（含边界框） |
| 原始标注 | 二值：benign（良性，1426 张）/ malignant（恶性，3574 张），**无病理类型字段** |

**标签映射决策：只用 benign 补充少数类。**

| TN5000 标签 | 若映射为 | 合理性 |
|---|---|---|
| malignant → `ptc` | 假设"恶性 ≈ PTC" | 有噪声：甲状腺恶性中约 85–90% 是 PTC，其余为滤泡癌等 |
| benign → `non_ptc_pathology` | 良性结节不可能是 PTC | 无歧义，方向安全 |

```bash
python convert_tn5000.py --root ../data/TN5000_forReview \
    --out data/ptc_external.csv --keep non_ptc_pathology
#    → 1426 行，列: image, ptc, patient_id, source, split
```

**语义注意**：ThyroidXL 的 `non_ptc_pathology` 意为"有病理证实、非 PTC"；TN5000 的
benign 是临床/影像诊断的良性，未必有病理切片。作为"非 PTC"负样本使用是安全的，
但两者标签语义存在细微差异（报告/答辩时需要说明）。

## 4. 外部数据的加入机制（关键设计）

1. **外部样本只进训练折**：StratifiedGroupKFold 折划分只在主数据（1652 张）上进行，
   外部 1426 张全部追加到每折训练集；验证折保持纯主数据 → 早停与折分数和基线可直接对比
2. **类别计算只基于主数据**：`classes.json` 与 OOF 汇总不受外部样本影响
3. **loss 逐样本降权 0.3**：`external_weight=0.3`，每个外部样本的 loss 贡献打 3 折，
   抑制域差异（不同采集设备/标注标准）影响

均衡效果：

| | 训练集组成 | 少数类占比 |
|---|---|---|
| 不加外部 | 216 non_ptc / 1436 ptc | 13.1% |
| **加 1426 张 benign** | **1642 non_ptc / 1436 ptc** | **53.4%（接近均衡）** |

## 5. 模型与训练配置（resnet50）

| 超参 | 值 |
|---|---|
| 架构 | torchvision resnet50（ImageNet 预训练，`fc` 替换为 2 类线性层） |
| img_size | 224 |
| batch_size | 32 |
| epochs（早停上限） | 30 |
| 单 epoch 耗时 | 主数据 8s / 加外部后 13s（本地 SSD） |
| 早停 | 按验证集 Macro F1，patience 12；每折只保存最佳权重 |

### 训练策略细节（`code/train_cls.py` 实际实现）

- **防泄露切分**：`StratifiedGroupKFold`（5 折，按 `patient_id` 分组）——同一患者的
  所有图像不会同时出现在训练折和验证折；每折类别分布保持一致
- **类别不平衡**：逆频率 `class_weight` + `label_smoothing=0.05`
- **Mixup**：Beta(0.3, 0.3)，混合像素与标签（reduction=none 的 CE 支持逐样本权重）
- **训练增强**：RandomResizedCrop(scale 0.75–1.0) / 水平翻转 0.5 / 垂直翻转 0.3 /
  旋转 ±20° / ColorJitter / 高斯模糊 / RandomErasing(p=0.3)
- **优化器**：AdamW（lr 3e-4，weight_decay 1e-4）
- **学习率**：5 epoch 线性 warmup + 余弦退火（step-level LambdaLR）
- **梯度裁剪**：3.0；**AMP**：GradScaler 混合精度
- **验证**：无 TTA 的 Macro F1 决定早停与保存；保存的权重再用水平翻转 TTA 出该折验证
  预测，汇总为 OOF

### 推理与集成

- **TTA**：水平翻转，`(logit + flip(logit)) / 2`
- **测试集集成**：5 折权重**概率平均**（每折 softmax 概率求和取平均后 argmax）
- 推理入口：`train_cls.py` 的 `--eval_ckpt` 模式（加载 `classes.json` + state_dict 权重）

## 6. 复现命令

训练（在原始项目 `src/` 下，数据路径见第 3 节）：

```bash
python train_cls.py --task_col ptc --num_classes 2 --arch resnet50 \
    --train_csv data/train_metadata.csv \
    --external_csv data/ptc_external.csv --external_weight 0.3 \
    --tta --ckpt_root checkpoints/cls_ext
```

测试集评估（本发布目录 `code/` 下，权重已随附）：

```bash
python train_cls.py --task_col ptc --num_classes 2 --arch resnet50 \
    --test_csv <test_metadata_ptc.csv 路径> --ckpt_root ../checkpoints --tta \
    --eval_ckpt ../checkpoints/ptc/fold0_best.pt,../checkpoints/ptc/fold1_best.pt,\
../checkpoints/ptc/fold2_best.pt,../checkpoints/ptc/fold3_best.pt,../checkpoints/ptc/fold4_best.pt
```

> 该评估命令已于 2026-08-19 用本目录内代码 + 权重复跑验证，结果与
> `logs/test_eval.log` 逐位一致。
