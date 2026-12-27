# 语料、许可和版本

原始 UTF-8 文件连同文件内部的许可说明一并保留。具体下载地址、原始和处理后 SHA-256 见 books/manifest.json。复现实验优先使用归档字节，接口日后变化不能替换冻结版本。各书的 Project Gutenberg 目录均标为美国公版。参见[发行许可与适用地域](https://www.gutenberg.org/policy/license.html)。如在其他法域再分发，应按当地要求核对。保留书内原始说明。本研究不代表书库或镜像的背书。

| 划分 | 作品 | 目录 |
|---|---|---|
| 训练 | Charles Dickens, Great Expectations | [1400](https://www.gutenberg.org/ebooks/1400) |
| 训练 | Jane Austen, Emma | [158](https://www.gutenberg.org/ebooks/158) |
| 训练 | Bram Stoker, Dracula | [345](https://www.gutenberg.org/ebooks/345) |
| 开发 | Charles Dickens, A Tale of Two Cities | [98](https://www.gutenberg.org/ebooks/98) |
| 开发 | Mary Shelley, Frankenstein | [84](https://www.gutenberg.org/ebooks/84) |
| 独立留出 | Jane Austen, Pride and Prejudice | [1342](https://www.gutenberg.org/ebooks/1342) |
| 独立留出 | Herman Melville, Moby Dick | [2701](https://www.gutenberg.org/ebooks/2701) |

基于 GITenberg 发布的文本，书级分割独立，作者和文体可重合。本研究在有效正文中选取连续字节，保留标点和空白。每个候选的书号和终点由 design.py 决定。合成键值序列由独立随机数流生成，全部种子和分配保存在代码与结果中。

开发记录中，首次尝试 84 号书时旧镜像名不存在，通过[实际目录](https://github.com/GITenberg/Frankenstein_84)订正。345 号采用无后缀版本。未使用未通过边界与编码核对的文件。
