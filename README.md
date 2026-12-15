# Final Project · 用 NumPy 实现 OpenCLIP 图文双向检索

本项目在小项目一的 ViT-B/32 图像编码器基础上，加入文本编码器、图文相似度计算和对称对比损失。输入一句英文，可以找到最匹配的图片。输入一张本地图片，可以找到最匹配的图片描述和新闻标题。

模型使用课程提供的微调权重。前向计算使用基础 NumPy，图片读取和缩放使用 Pillow。项目只进行推理和损失计算，无需训练模型或配置 GPU。

## 1. 检索示例

用下面的英文标题搜索图片，再将返回的图片路径作为输入反向检索。两次查询都命中了同一条新闻。

| 文本搜图                                                                                                         | 图片搜文                                                                                                                                                                                                                              |
| ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 输入英文标题 *For Naomi Watts, Art Is Like a Tattoo. She Explains How.*                                          | 输入左侧查询返回的图片路径                                                                                                                                                                                                            |
| ![检索到的演示图片，Naomi Watts 与家中的艺术作品](demo_data/images/n24_01dd13ff-83c5-58ce-a321-018c6ae986e5.jpg) | **Caption**<br>Naomi Watts at home with “Swing,” a 2011 work in graphite and ink on paper by Alison Simmons, left, and “Tumbling Boy” by Scott Avett.<br><br>**Headline**<br>For Naomi Watts, Art Is Like a Tattoo. She Explains How. |

程序从候选库中选出相似度最高的一条记录。图片搜文返回的是库中已有的描述和标题。图片、文字及原始来源链接见 `demo_data/cases.json`。

## 2. 项目目录

```text
Final-project/
├── README.md
├── preprocess_image.py     # 图像缩放、裁剪和归一化
├── preprocess_text.py      # BPE 分词、截断与补齐
├── image_encoder.py        # 图像编码器与共用的 Transformer 模块
├── text_encoder.py         # 文本编码器
├── clip.py                 # 权重加载、相似度、对比损失与排序
├── test.py                 # 交互查询、结果导出与自动验收
├── openclip.npz            # 图文模型权重与 BPE 合并规则（Git LFS）
├── data.csv                # 20,000 条来源记录
├── docs/check-result.png   # 运行结果截图
└── demo_data/
    ├── images/             # 默认候选库的 10 张图片
    ├── cases.json          # 图文配对、来源链接和双向检索用例
    ├── reference.npz       # 教师提供的 token ID 与图文参考向量
    └── rebuild.py          # 课程提供的数据恢复工具
```

## 3. 环境与运行

本地实测环境为 Windows、Python 3.12.0、NumPy 2.5.2、Pillow 12.3.0。以下命令在 PowerShell 中运行。

### 获取代码和权重

仓库使用 Git LFS 管理约 585 MiB 的 `openclip.npz`。安装 Git 和 Git LFS 后执行以下命令。

```powershell
git lfs install
git clone https://github.com/Ling-yu233/Final-project.git
cd Final-project
git lfs pull
python -m pip install numpy Pillow
```

如果已从课程附件取得完整项目，只需在项目根目录运行 `python -m pip install numpy Pillow`。

### 交互查询

在项目根目录运行 `python test.py`。模型和候选库只加载一次，可以连续查询。

1. 出现 `你 >` 后，输入第一节的英文标题，获取匹配的图片路径。
2. 把图片路径粘贴到下一次提示符后，查看对应的 `caption` 和 `headline`。
3. 输入 `q` 退出。

### 单次查询与验收

```powershell
# 文本搜图
python test.py --text "For Naomi Watts, Art Is Like a Tattoo. She Explains How."

# 图片搜文
python test.py --image "demo_data/images/n24_01dd13ff-83c5-58ce-a321-018c6ae986e5.jpg"

# 运行数值检查与双向检索测试
python test.py --check
```

在查询命令末尾加上 `--output results`，即可将最佳匹配的图片、文字和 JSON 记录保存到 `results/` 目录。

## 4. 输入输出与计算流程

图像和文本分别经过 12 层 Transformer，最终都映射为 512 维单位向量。两个编码器复用同一个 `TransformerBlock` 类，各自加载对应的模型参数。

| 计算阶段         | 图像编码器                                          | 文本编码器                                       |
| ---------------- | --------------------------------------------------- | ------------------------------------------------ |
| 预处理           | 缩放、中心裁剪、像素归一化，得到 `[B, 3, 224, 224]` | BPE 分词，加入起止标记，截断或补齐至 `[B, 77]`   |
| 构造序列         | 49 个 32×32 图块，前置 1 个 CLS，加入位置编码       | 查找词向量并加入位置编码                         |
| Transformer 输入 | `[B, 50, 768]`                                      | `[B, 77, 512]`                                   |
| 多头注意力       | 12 个头，每头 64 维，所有位置互相可见               | 8 个头，每头 64 维，只能访问当前位置及之前的位置 |
| 提取特征         | 取第 0 个位置的 CLS 向量                            | 取每条文本中第一个 EOT（ID 为 49407）对应的向量  |
| 投影与 L2 归一化 | `[B, 512]`                                          | `[B, 512]`                                       |

设 `images` 包含 N 个图像向量，`texts` 包含 M 个文本向量。向量已经归一化，点积就是余弦相似度。

```python
scores = images @ texts.T  # [N, 512] @ [512, M] -> [N, M]
```

- **文本搜图**时，取查询文本对应的一列，在所有图片中按分数降序排列。
- **图片搜文**时，取查询图片对应的一行，在所有文本中按分数降序排列。
- **计算对比损失**时，按相同顺序放入 B 对图文，正确配对位于矩阵对角线。用模型的缩放系数调整分数，分别计算两个方向的交叉熵，再取平均。

## 5. 代码实现

课程框架共设置 9 项练习、45 个填空。图像预处理、BPE 分词、模型加载、排序和测试代码由课程提供。

| 编号    | 文件与方法                                   | 实现内容                                                              |
| ------- | -------------------------------------------- | --------------------------------------------------------------------- |
| TODO-01 | `image_encoder.py` · `ImageEncoder.patchify` | 调整像素轴顺序，将每张图片切分为 49 个长度为 3072 的向量              |
| TODO-02 | `MultiHeadAttention.split_heads`             | 根据头数拆分特征维度，再交换序列轴和注意力头轴                        |
| TODO-03 | `MultiHeadAttention.__call__`                | 计算 Q、K、V 和缩放点积，按行减去最大值后计算 Softmax，合并多头并投影 |
| TODO-04 | `TransformerBlock.__call__`                  | 连接层归一化、自注意力、MLP 和两条残差路径                            |
| TODO-05 | `ImageEncoder.embed`                         | 投影图块，拼接 CLS，加入位置编码                                      |
| TODO-06 | `ImageEncoder.__call__`                      | 运行图像编码器，提取 CLS，投影后归一化                                |
| TODO-07 | `text_encoder.py` · `TextEncoder.__call__`   | 启用因果注意力，逐条定位 EOT，提取并投影文本特征                      |
| TODO-08 | `clip.py` · `CLIP.similarity`                | 计算图文余弦相似度矩阵                                                |
| TODO-09 | `CLIP.contrastive_loss`                      | 计算图到文、文到图两个方向的平均交叉熵                                |

## 6. 运行结果

运行 `python test.py --check` 后，图像和文本向量均通过 FP32 参考值检查。文本搜图和图片搜文各命中 5 个用例，合计 **10/10**。

![终端验收结果，图文向量检查通过，双向检索的 10 个用例全部命中](docs/check-result.png)

本次验收使用课程精选的 10 组图文，结果仅反映这组用例的表现。
