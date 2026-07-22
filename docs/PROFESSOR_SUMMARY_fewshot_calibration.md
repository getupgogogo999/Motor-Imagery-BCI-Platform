# 少样本校准曲线 — 给教授的 1 页摘要

## 一句话

在已完成的 BCI Competition IV 2a 运动想象四分类平台上，新增 **跨被试少样本校准**：从朴素拼接做到 **EA + 多流水线投票**，九人平均由零校准 **39%** 提升至 40 试次 **57%**、80 试次 **60%**；好被试可回到 **72–76%**。

---

## 已有基础（证明能力）

| 内容 | 结果 |
|------|------|
| 完整 MI 流水线 | 预处理 → CSP/FBCSP → SVM/LDA → 严格 5 折 CV |
| 方法对比 | EEGNet（PyTorch）52.4% vs 调优 CSP/FBCSP **72.7%** |
| 平台 | Streamlit / Pygame / FastAPI；Universal 路由 holdout **76.8%** |
| 局限认知 | 跨人困难；A04/A06 为难被试（对照文献） |

**仓库：** https://github.com/getupgogogo999/Motor-Imagery-BCI-Platform

---

## 延伸结果（九人平均）

| 方法 | n=0 | n=40 | n=80 |
|------|-----|------|------|
| 朴素拼接（v1） | 38.6% | 44.1% | — |
| EA + 目标加权（v2） | 38.6% | 53.9% | — |
| **投票融合（v3b）** | **40.8%** | **57.3%** | **60.2%** |

**投票 · n=40 分人：** A08/A03/A09/A01 ≈ **72–76%**（4/9 ≥70%）；A04/A06/A02/A05 仍约 36–43%。

**解读（给教授讲）：**

1. **n=0 ≈39%** 复现跨人困难。  
2. **域对齐 + 投票** 把平均从 44%（朴素）拉到 **57%**，相对零校准 **+19pp**。  
3. **可迁移被试** 40 试次后可接近被试内水平；**难被试**仍低，与文献一致。  
4. Demo 仍用每人专用模型（76.8%）；少样本曲线证明「跨人可用需要校准」，而非空谈迁移。

### 关于 A04 / A06（严谨表述）

- 竞赛冠军 FBCSP：A04 kappa≈0.48（~61%），A06 kappa≈0.27（~45%）  
- 文献中二者长期偏难；**不是完全不可分，也没有被彻底攻克**  
- 跨人校准对其帮助有限 → 适合作为后续研究动机

---

## 协议（可复现）

- Source = 其余 8 人；Target：50% 校准池 / 50% 固定测试集  
- 推荐脚本：`python run_fewshot_calibration_v3b.py`  
- 结果：`outputs/experiments/fewshot_calibration_v3b/`  
- 详表：`docs/FEWSHOT_V2_RESULTS.md`

---

## 英文一句话（邮件可用）

> On BCI IV 2a I built a full MI pipeline (72.7% within-subject CV; 76.8% platform holdout). Extending it with few-shot cross-subject calibration, Euclidean Alignment + multi-pipeline voting lifts overall accuracy from **~39% (n=0) to 57% (n=40) / 60% (n=80)**, with 4/9 subjects recovering **72–76%** — while hard subjects remain difficult, motivating further domain adaptation rather than within-subject score chasing.
