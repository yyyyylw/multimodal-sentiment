# 多模态情感分析 · 实验五

一条短帖附上图片后，情感判断会更准吗？本项目根据同一 `guid` 的文字和图片预测 `negative`、`neutral` 或 `positive`。在按重复图文分组留出的 **800 条验证样本**中，图文融合答对 593 条，比仅用文本多 24 条。最终模型的准确率为 **74.13%**，宏平均 F1 为 **64.59%**。

下文给出从安装到生成预测的完整流程。只想检查代码时，运行第 1 节的单元测试即可。复现实验需要课程提供的 `project5.zip`，仓库不含原始数据、模型权重、报告或逐条预测。

## 1. 获取代码与安装环境

实测环境为 Windows 11、Intel Core i9-13900H、64 位 Python 3.13.7 和 PyTorch 2.12.1 CPU。所有计算都可以在 CPU 上完成。直接依赖的版本见 [requirements.txt](requirements.txt)。首次运行特征提取需要下载约 1.1 GB 的两个预训练模型。课程数据始终在本地读取。

在 PowerShell 中运行以下命令。若已解压代码，直接进入含 `requirements.txt` 的目录，从创建虚拟环境开始。

```powershell
git clone https://github.com/yyyyylw/multimodal-sentiment.git
cd multimodal-sentiment
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v test_pipeline
```

- 用 Python 3.13 创建虚拟环境。若 PowerShell 禁止执行激活脚本，跳过激活，并将之后的 `python` 换成 `.\.venv\Scripts\python.exe`。Linux 或 macOS 的激活命令为 `source .venv/bin/activate`。
- [5 项单元测试](test_pipeline.py)使用合成数据，覆盖文本清洗、名单顺序、传递重复、训练折隔离、单模态消融及指标计算。安装完成后无需联网、课程数据或模型权重，预期显示 `Ran 5 tests` 和 `OK`。

## 2. 数据和目录

将原始压缩包放在仓库的上一级，无需解压。后文命令都在 `multimodal-sentiment/` 内执行。

```text
工作目录/
├── project5.zip                课程提供的压缩包
└── multimodal-sentiment/
    ├── README.md               运行说明、实验结果与参考资料
    ├── requirements.txt        依赖版本
    ├── dataset.py              读取名单、解码文本、处理图片、写出预测
    ├── splits.py               合并重复组，完成外层留出和内层四折划分
    ├── features.py             冻结两个编码器，提取并校验图文特征
    ├── model.py                训练分类器、搜索参数、融合与计算指标
    ├── experiment.py           执行主实验、消融、随机重排和配对抽样
    ├── plot.py                 绘制权重曲线和混淆矩阵
    ├── verify.py               复核划分、指标和测试文件格式
    ├── test_pipeline.py        单元测试
    ├── cache/                  首次提取后生成
    └── results/                运行实验后生成
```

[数据读取程序](dataset.py)按两份名单的顺序匹配图文，`guid` 为数字编号，表头均为 `guid,tag`。

| 压缩包内路径 | 格式及用途 |
| --- | --- |
| `project5/train.txt` | 4,000 条带标签记录，包括 1,193 条负面、419 条中性、2,388 条正面 |
| `project5/test_without_label.txt` | 511 条待预测记录，标签字段为 `null` |
| `project5/data/<guid>.txt` | 对应编号的短帖，先尝试 UTF-8，失败后使用 GB18030 |
| `project5/data/<guid>.jpg` | 同一编号的配图，读取后转为 RGB |

数据目录里另有 358 对图文没有出现在名单中，程序会跳过它们。若压缩包不在上一级目录，请在下文所有命令中使用相同的 `--data` 实际路径。

## 3. 从原始数据运行

```bash
python features.py --data ../project5.zip
python experiment.py --data ../project5.zip
python plot.py
python verify.py --data ../project5.zip
```

| 步骤 | 生成的文件 | 复核要点 |
| --- | --- | --- |
| 1. 特征提取 | `cache/clip.npz`、`cache/tweet.npz` | 4,511 行，按训练名单、测试名单的顺序排列 |
| 2. 划分和选参 | `results/split.csv`、`results/search.csv` | 4,000 条划分记录，63 个融合设置和 14 个单模态参照 |
| 2. 评估和预测 | `results/validation.csv`、`results/metrics.json`、`results/test_without_label.txt` | 800 条验证记录，各组指标、选参依据及 511 条测试预测 |
| 3. 作图 | `results/weights.png`、`results/confusion.png` | 折外权重曲线、独立验证集混淆矩阵 |
| 4. 校验 | `results/audit.json` | 终端显示 `All checks passed`，`grouped_overlap` 为 0 |

**预测结果在 `results/test_without_label.txt`。** 程序只替换 `null` 字段，保留原编号、顺序、表头和换行符。[校验程序](verify.py)将预测还原为 `null` 后与源文件逐字节比较，并用 scikit-learn 复算准确率、宏平均 F1 和混淆矩阵。测试集标签未公开，因此只能核对预测文件的完整性，不能计算测试准确率。

### 复用缓存和指定目录

已有两份匹配的缓存时可以跳过第 1 步。下面的命令使用独立输出目录复跑，保留原有结果。

```bash
python experiment.py --data ../project5.zip --cache cache --output results/recheck
python plot.py --output results/recheck
python verify.py --data ../project5.zip --output results/recheck
```

| 参数 | 适用脚本 | 默认值与用途 |
| --- | --- | --- |
| `--data` | `features.py`、`experiment.py`、`verify.py` | 默认 `project5.zip`，可传入相对或绝对路径 |
| `--cache` | `features.py`、`experiment.py` | 默认 `cache`，两步须指向同一目录 |
| `--output` | `experiment.py`、`plot.py`、`verify.py` | 默认 `results`，三步须指向同一目录 |
| `--batch`、`--threads` | `features.py` | 默认每批 32 条，6 个 CPU 计算线程 |
| `--weights` | `features.py` | 指向包含两个模型子目录的本地目录，省略时按固定版本下载 |
| `--force` | `features.py` | 重新计算并覆盖指定缓存目录里的两份特征文件 |

### 离线使用模型

[特征提取脚本](features.py)固定了两个模型的修订版本。首次运行不能联网时，可在有网络的环境中先准备下列文件，将两个子目录放在同一个 `weights/` 目录中。

| 本地子目录与模型来源 | 固定修订 |
| --- | --- |
| [clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| [twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/tree/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7) | `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` |

两个目录均包含 `config.json`、`pytorch_model.bin`、`vocab.json`、`merges.txt` 和 `special_tokens_map.json`。CLIP 目录另含 `preprocessor_config.json`、`tokenizer.json` 和 `tokenizer_config.json`。若 `weights/` 与仓库同级，使用以下命令替换第 1 步，然后按原流程运行第 2 至 4 步。

```bash
python features.py --data ../project5.zip --weights ../weights
```

## 4. 模型与实验设计

### 避免同一条图文出现在训练折和验证折

[分组代码](splits.py)将清洗后忽略大小写的相同文本、字节完全相同的图片按传递关系合并。例如 A 与 B 文字相同，B 与 C 图片相同，三者会进入同一组。4,000 条带标签样本共形成 3,778 组。其中 43 个组含有多种标签，程序保留每条记录的原标签。

| 阶段 | 数据范围 | 用途 |
| --- | --- | --- |
| 外层分层分组五折，种子 408 | 第一折 800 条作为验证集，其余 3,200 条训练 | 固定划分，保留独立评估样本 |
| 内层分层分组四折，种子 409 | 仅使用 3,200 条训练样本 | 每条记录得到一次折外预测，用于选参 |
| 验证 | 用 3,200 条重新拟合，在 800 条上评估 | 固定参数，比较融合、消融和对照 |
| 测试预测 | 在全部 4,000 条上重新拟合 | 保留选定参数，按原顺序输出 511 条标签 |

普通分层随机划分时，800 条验证样本中有 60 条与训练样本同组。采用上述分组方案后，该数量降为 0。特征均值、TF-IDF 词表及逆文档频率、类别比例都在每次拟合对应的训练折内计算。

### 特征与后期融合

- **文本分支**将用户名、网址替换成统一标记，保留话题词和标点。拼接 CLIP 文本向量（512 维）、Twitter-RoBERTa 首词元向量（768 维）、三类情感概率和 TF-IDF。两种分词器的最大长度分别为 77 与 128，包含特殊词元。TF-IDF 使用单词和相邻词对，按至少出现于两篇文档的条件筛选，最多保留 6,000 项。
- **图像分支**将 RGB 图片短边缩放到 224 像素，中心裁剪为 224 × 224，按 CLIP 的通道均值与标准差归一化，再用 ViT-B/32 提取 512 维向量。
- **分类器**冻结两个预训练模型，缓存与课程标签无关的输出。两个 CLIP 向量和首词元向量分别减去训练折均值并做 L2 归一化。两路分类器分别训练带 L2 正则的多分类逻辑回归。

[模型代码](model.py)按下式计算每个类别 `k` 的得分，选取得分最高的一类。

```text
score[k] = (1 - w) * text_logit[k] + w * image_logit[k] - gamma * log(class_frequency[k])
```

`w` 控制图像的贡献。`class_frequency[k]` 为当前训练折中该类样本的比例。`gamma` 越大，低频类别获得的补偿越多。分开训练两路分类器，可以在保持分类器不变的条件下比较单模态和融合模型。

| 参数 | 内层选择方法 | 选定值 |
| --- | --- | --- |
| 文本和图像分支的 `C` | 在 0.25、1、4、16 中分别取折外对数损失最小值对应的参数 | 文本 0.25，图像 1 |
| `w` 与 `gamma` | `w` 取 0.1 至 0.9，步长 0.1。`gamma` 取 0 至 0.9，步长 0.15。联合搜索 63 组 | `w = 0.5`，`gamma = 0.45` |

融合参数按折外准确率与宏平均 F1 的算术平均值选择。同分时优先选择准确率更高、其次校正更弱的组合。单模态参照分别固定 `w = 0` 和 `w = 1`，不参与融合参数选择。

## 5. 验证结果与消融实验

下表各行使用同一批 800 条验证记录。宏平均 F1 为三类 F1 的算术平均值。完整数值见运行后生成的 `results/metrics.json` 中的 `scores` 字段。

| 设置 | 输出字段 | 准确率 | 宏平均 F1 | 中性 F1 |
| --- | --- | ---: | ---: | ---: |
| 始终预测正面 | `majority` | 59.63% | 24.90% | 0.00% |
| 仅文本，固定校正强度 | `text` | 71.13% | 61.42% | 41.38% |
| 仅图像，固定校正强度 | `image` | 70.00% | 62.49% | 48.86% |
| 仅文本，独立调校 | `text_tuned` | 71.63% | 60.57% | 38.76% |
| 仅图像，独立调校 | `image_tuned` | 69.25% | 59.69% | 42.38% |
| 等权融合，未校正 | `uncorrected` | 75.00% | 60.51% | 33.33% |
| **等权融合，校正后** | `fusion`、`equal` | **74.13%** | **64.59%** | **45.03%** |

两路单模态独立调校都选到 `gamma = 0.30`。融合搜索恰好选到等权，因此 `fusion` 与 `equal` 相同。类别校正使 84 条中性样本中的正确预测由 18 条增至 34 条，同时总正确数从 600 降至 593。这说明准确率与类别均衡之间存在取舍。

[实验脚本](experiment.py)还提供三组分析，可在 `metrics.json` 中按字段复核。

| 字段 | 对照方法 | 观察结果 |
| --- | --- | --- |
| `changes` | 按文本分支校正后最高与次高概率的差值分组 | 差值小于 0.20 的 207 条中，加入图片纠正 51 条、误改 27 条。其余 593 条中各有 25 条，净增为 0。该阈值只用于分析 |
| `shuffle` | 固定分类器，随机打乱验证集图像得分 200 次 | 平均准确率 63.09%，宏平均 F1 47.69%，均低于正确配对的结果 |
| `bootstrap` | 对 748 个验证组做 2,000 次配对自助抽样 | 融合相对文本的准确率增量 95% 区间为 0.24 至 5.70 个百分点，宏平均 F1 增量为 −0.57 至 6.82 个百分点 |

宏平均 F1 的增量区间包含 0，仍需在其他划分上验证改善能否稳定复现。不同硬件和数学库可能引入小幅浮点差异。

## 6. 常见问题

| 现象 | 处理方法 |
| --- | --- |
| `Expected one train.txt` 或找不到图片 | 确认 `--data` 指向原始课程压缩包，内部只有一份训练名单，图文与名单同属一个根目录 |
| 模型下载超时 | 按第 3 节准备固定版本的本地权重，传入 `--weights`，检查两个子目录名称 |
| 提取阶段内存不足 | 尝试 `python features.py --data ../project5.zip --batch 8 --threads 4` |
| `Data or model changed` | 核对数据与模型版本，使用 `python features.py --data ../project5.zip --force` 重建缓存。修改预处理逻辑后也应重建 |
| 出现两项 `roberta.pooler.dense` 未使用提示 | 本实现取最后一层首词元向量并使用情感分类头，无需池化层。若提示缺少分类头、编码器或投影层权重，请检查本地文件是否齐全、版本是否匹配 |
| 图表标签显示为英文 | [作图脚本](plot.py)未检测到可用中文字体时自动使用英文。安装微软雅黑、思源黑体等受支持字体后可重新作图 |

## 7. 参考实现与论文

本项目使用下列公开模型和库。分组划分、分类器训练、融合搜索、消融实验与结果核对均可在仓库源码中查看。

- [OpenAI CLIP](https://github.com/openai/CLIP) 提供图文双编码器与图像预处理依据。Radford A, Kim J W, Hallacy C, et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML, 2021, 8748–8763.
- [Cardiff NLP TweetEval](https://github.com/cardiffnlp/tweeteval) 与 [Twitter-RoBERTa 模型卡](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) 提供短帖规范化方法与情感标签顺序。Loureiro D, Barbieri F, Neves L, et al. [TimeLMs: Diachronic Language Models from Twitter](https://aclanthology.org/2022.acl-demo.25/). ACL System Demonstrations, 2022, 251–260.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) 用于加载分词器、视觉和文本编码器。[scikit-learn](https://github.com/scikit-learn/scikit-learn) 用于分层分组划分、TF-IDF、逻辑回归和指标复核。
