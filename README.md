# 实验五　多模态情感分析

给定同一 guid 对应的短文本和图片，预测 `negative`、`neutral` 或 `positive`。本项目用 CLIP 提取图像和文本特征，用 Twitter-RoBERTa 提供短帖的情感信息。两路逻辑回归在分类得分层面做后期融合。代码从课程原始压缩包直接读取数据，所有计算均可在 CPU 上进行。

## 1. 环境

本次运行环境为 Windows 11、Intel Core i9-13900H、64 位 Python 3.13.7、PyTorch 2.12.1 CPU。具体依赖见 [requirements.txt](requirements.txt)。首次运行需要下载约 1.1 GB 的两个公开模型，后续可复用缓存。运行代码不需要把课程数据传到外部服务。

在代码所在目录打开终端。以下命令用 Python 3.13 建立独立环境。已有符合要求的环境时可以直接从安装依赖开始。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_pipeline
```

Linux 或 macOS 使用 `source .venv/bin/activate` 激活环境。若 PowerShell 限制脚本执行，可跳过激活，将后续命令中的 `python` 替换为 `.\.venv\Scripts\python.exe`。不需要修改系统执行策略。

## 2. 文件结构

```text
multimodal-sentiment/
├── README.md           运行说明、实验设计和参考资料
├── requirements.txt    依赖版本
├── dataset.py          按名单读取、解码、规范化、生成测试结果
├── splits.py           重复组识别和嵌套分层分组划分
├── features.py         冻结模型提取特征，校验缓存与数据指纹
├── model.py            训练分类器、调参、融合与计算指标
├── experiment.py       主实验、消融、随机配对和重采样
├── plot.py             由实验输出生成报告中的两张图
├── verify.py           独立复核划分、指标和测试文件字节
├── test_pipeline.py    合成数据单元测试
├── cache/              运行后生成的两份特征缓存
└── results/            运行后生成的指标、逐条预测和图表
```

另行准备老师提供的 `project5.zip`，无需解压。程序识别 `project5/train.txt`、`project5/test_without_label.txt` 与 `project5/data/<guid>.txt`、`project5/data/<guid>.jpg`。原始压缩包、下载的权重、特征缓存及逐条验证记录均不随代码分发。

## 3. 完整流程

以下命令假设课程数据放在代码目录的上一级。也可将 `--data` 后的路径换成压缩包的实际路径。如果压缩包就在代码目录，可以省略整个 `--data` 选项。

```bash
python features.py --data ../project5.zip
python experiment.py --data ../project5.zip
python plot.py
python verify.py --data ../project5.zip
```

1. `features.py` 优先按 UTF-8 读取文本，失败时改用 GB18030。它将用户名和网址替换为统一标记，保留话题词，并对 RGB 图像进行短边缩放、中心裁剪和归一化。CLIP 文本最长 77 个词元，Twitter-RoBERTa 最长 128 个词元，包含特殊词元。为了减少填充，文本按长度组批，保存前会恢复名单顺序。输出 `cache/clip.npz` 和 `cache/tweet.npz`。这一步不学习任何课程标签、均值或词表。
2. `experiment.py` 输出 `results/split.csv`（分组、验证集和内层折号）、`search.csv`（63 个双模态组合及 14 个单模态参照）、`validation.csv`（逐条验证预测）、`metrics.json`（选参、混淆矩阵、配对统计及测试预测分布），最后生成 `results/test_without_label.txt`。测试输出与课程输入同名，写入独立目录，只替换标签字段。
3. `plot.py` 输出 `results/weights.png` 和 `results/confusion.png`。有微软雅黑、思源黑体等可用中文字体时使用中文标签，缺少中文字体时改用英文标签。
4. `verify.py` 检查每个样本的分组、内层折号与留出样本，用 scikit-learn 独立复算各组指标。将测试预测标签还原为 `null` 后与原始名单逐字节比较，并输出 `results/audit.json`。

已有特征时可从第二步开始。更换数据或修改特征处理逻辑后执行 `python features.py --data ../project5.zip --force`。`--cache` 可指定特征目录，`--output` 可指定实验、作图和复核所用的结果目录，相关步骤须使用一致的路径。默认提取批量为 32，CPU 线程数为 6，内存不足时可调低 `--batch`。

### 离线模型与版本

默认从 Hugging Face 下载下列固定修订。离线时，先将这两个版本的配置、分词器和 `pytorch_model.bin` 分别放入同一目录下的 `clip-vit-base-patch32/` 与 `twitter-roberta-base-sentiment-latest/`，再运行 `python features.py --data ../project5.zip --weights /path/to/weights`。后两步训练和验证不访问模型服务。

| 模型 | 固定修订 |
| --- | --- |
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` |

Twitter-RoBERTa 加载时可能列出两项未使用的 `roberta.pooler.dense` 参数。本实验从最后一层取首词元向量，再调用情感分类头，不使用该池化层。若提示缺少分类头、编码器或投影层权重，应先检查模型版本和文件完整性。

## 4. 实验设计与复现结果

- 类别顺序固定为负面、中性、正面。仅按两份名单读取 4,000 条带标签和 511 条无标签样本，忽略未入名单的 358 对文件。
- 规范化后忽略大小写的相同文本或字节完全一致的图片都视为关联，按传递关系合并。4,000 条有标签样本形成 3,778 组。外层使用 `StratifiedGroupKFold` 的第一折留出 800 条，随机种子 408。其余 3,200 条按种子 409 做四折交叉验证，训练折内单独计算特征均值、词表、逆文档频率和类别比例。
- 文本分支拼接 CLIP 文本向量、Twitter-RoBERTa 首词元向量与情感概率，以及词级 TF-IDF。图像分支使用 CLIP 图像向量。两个逻辑回归分类器都用 L2 正则，在 0.25、1、4、16 中按折外对数损失分别选 C，得到 0.25 与 1。
- 对每一类，使用 `(1-w) * text_logit + w * image_logit - gamma * log(class_frequency)`，选最高分类得分。图像权重从 0.1 到 0.9，间隔 0.1。校正强度从 0 到 0.9，间隔 0.15。按训练集折外准确率与宏平均 F1 的算术平均值选参，同分先选准确率高的，再选校正强度低的。最优组合是 `w=0.5` 和 `gamma=0.45`，所以 `equal` 与 `fusion` 的结果相同。
- 主要消融只把 w 改为 0 或 1，保留同样的校正。另列各自独立调校的 `text_tuned` 和 `image_tuned`。额外对照将验证图像得分随机重排 200 次。按验证组进行 2,000 次配对自助抽样，得到融合与仅文本的指标差区间。概率差 0.20 仅用于分组分析。
- 测试阶段固定选出的参数，在全部 4,000 条带标签样本上重新拟合特征统计量和分类器。测试集无公开标签，无法计算测试准确率。

| 800 条验证样本上的设置 | 准确率 | 宏平均 F1 |
| --- | ---: | ---: |
| 始终预测正面 | 59.63% | 24.90% |
| 仅文本 | 71.13% | 61.42% |
| 仅图像 | 70.00% | 62.49% |
| 等权融合，未校正 | 75.00% | 60.51% |
| 等权融合，校正后 | 74.13% | 64.59% |

本次预测分布为 322 条正面、35 条中性和 154 条负面。使用不同的数学库或硬件可能产生微小浮点差异。

## 5. 参考实现与论文

本项目使用下列公开模型与库。数据分组、实验循环、参数搜索、融合及结果检查见本仓库源码。

- [OpenAI CLIP](https://github.com/openai/CLIP) 提供图文双编码器及图像预处理依据。Radford A, Kim J W, Hallacy C, et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML, 2021, 8748–8763.
- [Cardiff NLP TweetEval](https://github.com/cardiffnlp/tweeteval) 与上表所列情感模型卡提供短帖规范化和情感标签顺序。Loureiro D, Barbieri F, Neves L, et al. [TimeLMs: Diachronic Language Models from Twitter](https://aclanthology.org/2022.acl-demo.25/). ACL System Demonstrations, 2022, 251–260.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) 用于加载分词器、视觉和文本编码器。[scikit-learn](https://github.com/scikit-learn/scikit-learn) 用于分组划分、TF-IDF、逻辑回归和指标复核。
