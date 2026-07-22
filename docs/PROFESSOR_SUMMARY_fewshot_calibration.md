# 少样本校准曲线 — 给教授的 1 页摘要

## 一句话

在已完成的 BCI Competition IV 2a 运动想象四分类平台上，新增 **跨被试少样本校准曲线**：量化「零校准跨人 → 加 5/10/20/40 个目标试次」后准确率如何变化。

---

## 已有基础（证明能力）

| 内容 | 结果 |
|------|------|
| 完整 MI 流水线 | 预处理 → CSP/FBCSP → SVM/LDA → 严格 5 折 CV |
| 方法对比 | EEGNet（PyTorch）52.4% vs 调优 CSP/FBCSP **72.7%** |
| 平台 | Streamlit / Pygame / FastAPI；Universal 路由 holdout **76.8%** |
| 局限认知 | 跨人 LOSO ~39%；A04/A06 为难被试（对照文献） |

**仓库：** https://github.com/getupgogogo999/Motor-Imagery-BCI-Platform

---

## 本次延伸结果（CSP+SVM，5 seeds）

| 校准试次 n | 九人平均测试准确率 |
|------------|-------------------|
| 0（零校准 / LOSO） | **38.6% ± 9.5%** |
| 5 | 39.5% ± 9.5% |
| 10 | 40.4% ± 10.5% |
| 20 | 42.1% ± 12.3% |
| 40 | **44.1% ± 13.1%** |

**解读（给教授讲）：**

1. **n=0 与先前 LOSO ~39% 一致**，复现了跨人困难。  
2. **简单「源域 + n 条目标试次联合训练」有缓慢上升**（38.6% → 44.1%），但远未回到被试内 70%+。  
3. **个体差异大：** A09 从约 53% 升到约 68%（校准有效）；A04/A06 几乎不动（~30–34%）。  
4. 说明：**少样本校准是真问题**；朴素 fine-tune 不够，下一步可做更好的域适应 / EA / 目标加权。

### 关于 A04 / A06（严谨表述）

- 竞赛冠军 FBCSP：A04 kappa≈0.48（~61%），A06 kappa≈0.27（~45%）  
- 文献中二者长期偏难；**不是完全不可分，也没有被彻底攻克**  
- 本实验：校准几乎帮不上它们 → 与「难被试」文献一致，适合作为后续研究动机

---

## 协议（可复现）

- Source = 其余 8 人全部 trial  
- Target：50% 校准池 / 50% **固定测试集**  
- n=0：仅 Source；n>0：Source + n 个目标校准试次  
- 脚本：`python run_fewshot_calibration.py`  
- 结果：`outputs/experiments/fewshot_calibration/`

---

## 英文一句话（邮件可用）

> I built a full MI-BCI pipeline on BCI IV 2a (72.7% within-subject CV). Extending it with a **few-shot calibration curve** (n=0→40), naive source+target fine-tuning rises only from **38.6% to 44.1%** overall — with large gains for some subjects (e.g. A09) but almost none for hard subjects A04/A06 — motivating better domain adaptation rather than within-subject score chasing.
