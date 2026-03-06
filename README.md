# Adaptive Semantic Masked Autoencoder (论文第三/四章复现实验代码)

本仓库对应你论文 PDF 第三章、第四章的核心技术路线：
- 第三章：基于数据自适应的语义区域划分与掩蔽（Adaptive Semantic Masking）
- 第四章：基于掩码自编码器的遮挡补全（Mask-Conditioned MAE Inpainting）

> 说明：该仓库强调“可复现的工程实现”和“消融/对比实验统一入口”。
> 其中视觉语言模型（LLaVA）提取语义先验的部分，提供了**可选**的离线脚本与接口。
> 如果你希望完全不依赖大模型，也可以直接用 COCO 的 GT bbox/segmentation 生成 H_sem。

---

## 1. 环境安装

建议 Python>=3.10，PyTorch>=2.1，CUDA>=11.8。

```bash
pip install -r requirements.txt
```

如你需要 COCO 解析：
```bash
pip install pycocotools
```

---

## 2. 数据准备

### 2.1 ImageNet100
使用 ImageNet-1K 的 100 类子集（具体类别列表请在 configs 中填写），并整理为：
```
data/imagenet100/train/<class_name>/*.jpg
data/imagenet100/val/<class_name>/*.jpg
```

### 2.2 MSCOCO（用于图像补全）
标准 COCO 2017 结构：
```
data/coco/train2017/*.jpg
data/coco/val2017/*.jpg
data/coco/annotations/instances_train2017.json
data/coco/annotations/instances_val2017.json
```

---

## 3. 先验数据（可选）

### 3.1 语义先验 H_sem
- 方案A（推荐：可复现）：由 COCO 标注 bbox/segmentation 生成
```bash
python tools/precompute_semantic_prior_coco.py \
  --ann data/coco/annotations/instances_train2017.json \
  --img_dir data/coco/train2017 \
  --out data/coco_priors/hsem_train.pt
```

- 方案B（可选）：由 LLaVA 离线提取 bbox（需要你自行配置 LLaVA 环境）
见 `tools/precompute_semantic_prior_llava.py`（占位接口，按你的 LLaVA 版本对接即可）。

### 3.2 视觉先验 H_att
- 方案A（轻量可复现）：用 Sobel 边缘强度近似纹理复杂度（不依赖 ViT 注意力）
- 方案B（可选）：用 ViT/MAE 注意力作为 H_att（需要你启用 `--visual_prior vit_attn` 并加载预训练权重）

---

## 4. 训练与评测

### 4.1 第三章：自适应掩蔽 MAE 预训练
```bash
python -m src.train_pretrain \
  --config configs/pretrain_imagenet100.yaml
```

### 4.2 线性探测 / 微调（ImageNet100 分类）
```bash
python -m src.linear_probe \
  --config configs/linear_probe_imagenet100.yaml
```

### 4.3 第四章：遮挡补全微调与评测（COCO）
```bash
python -m src.train_inpaint \
  --config configs/finetune_coco_inpaint.yaml
```

```bash
python -m src.eval_inpaint \
  --config configs/eval_coco_inpaint.yaml
```

---

## 5. 实验组织建议

- 对比：Random Mask / Block Mask / Grid Mask / 本文 Adaptive Semantic Mask
- 消融：w/o SPE、w/o VPE、w/o MSM、w/o ASM(Gumbel)、w/o Fusion、w/o Gate、w/o L_sem
- 统一随机种子：保证不同方法对比公平（见 `src/utils/seed.py`）

---

## 6. 结果输出

默认输出到 `outputs/`：
- `checkpoints/` 模型权重
- `logs/` 训练曲线（tensorboard）
- `samples/` 可视化重建/补全结果

---

如你希望我把本仓库进一步“完全对齐你论文符号与章节编号”，可以在下一轮把你论文目录/符号表/公式编号规则发我，我可以直接把变量命名和注释统一到论文版本。
