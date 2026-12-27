# 复现记录

## 已有的实验

原始输入、全灰和只给文字是三个不同条件。全灰保留所有视角标签和原图尺寸，像素为 RGB (127, 127, 127)。只给文字没有图像槽位。`required_view_deletion` 这个历史名称容易让人误会，它把所有必要视角替换为灰图。`leave_one_out` 才是每次实际移走一张图。

原始预测由 Qwen3‑VL‑2B‑Instruct 和 Qwen3‑VL‑8B‑Instruct 生成，归档配置为种子 3407、贪心解码、最多生成 64 个 token。历史推理依赖没有随包提供的消息构造和评分模块。下面的流程从已经保存的结果开始，不能逐 token 重放旧推理。

### 本地校验

如有完整归档，把 `ARCHIVE` 换成解压后含 `behavior_experiments` 和 `annotations` 的根目录。

```bash
python ingest.py ARCHIVE
python figure.py --data outputs/outcomes.csv
python explore.py --data outputs/outcomes.csv --archive ARCHIVE --out outputs/private.html
```

带 `--archive` 的页面包含题干、原始回答和相对图片链接，仅供本地复盘。不要将它连同原始数据发布。默认运行 `python explore.py` 只使用数值记录。

[导入程序](ingest.py) 对照两个运行配置检查清单摘要、实验键、筛选集合、输入顺序、必要视角位置、灰图尺寸及原图校验值。原始清单指向旧服务器，导入时只接受归档内的图片目录。两组结果均核对了原报告中各条件的命中率、平均分和解析率。选择题按解析出的选项复核，SpatialUAV 沿用已有评分。

- 核对了 383 个被引用图片文件。每个模型 632 条记录全部完成，按同题、同问题文本、同视角标签顺序、同图片文件内容归为 493 组输入。重复输入的原始回答和得分一致。不同条件可能共享输入，各条件不合并计算一个总分。
- 8B 有 12 条输出未成功解析，其中一部分是同输入重复。主分析保留原判分。`valid_n` 和 `valid_drop` 只保留对照两侧全部变体均可解析的题。2B 的输出全部解析成功。
- 50 道题经过筛选，三套任务的评分方式、选项数量和难度各异。总体数字描述这批题，不能外推为三个完整基准的性能。

### 数据表怎么读

`data/outcomes.csv` 中每行对应一个模型在一个条件下的记录。`item` 为重新编号的题目，`group` 只在该题内部标识输入。`role` 只记录逐张移除时被移走图片的角色。`correct` 是原参考答案的二值判分，`score` 保留原连续得分，`valid` 标记是否解析成功。`gold_p` 用参考选项首 token 的 logit 在当题实际选项内重新做 softmax。它无法代替生成答案的完整概率，也未做置信度校准。非选择题这一列为空。`same_option` 将原选项映射到新字母后再比对，避免把字母变化误判成内容变化。

[分析程序](analyze.py) 对同一道题的同类变体先取均值，再在适用题目内等权平均。逐张移除有 162 个变体。若直接按变体加权，2B 的命中率下降 9.88 个百分点。改按题目加权后为 11.13 个百分点。图多的题不会因为可以多移除几次就占更高权重。

| 对比项 | 左侧 | 右侧 |
| --- | --- | --- |
| 13 个历史条件 | 同题原始输入 | 对应变体 |
| mask_all / mask_partial | 原图 | 必要视角置灰后等于全灰 / 仍保留图片 |
| loo_required / loo_distractor | 同时具有两种角色的题的原图 | 逐张移除该角色后取均值 |
| role_gap | 逐张移除干扰图 | 逐张移除必要图 |
| remove_vs_gray | 移走唯一必要图 | 同一张图原位置灰 |

`drop` 是左侧减右侧，结果表用比例表示，乘以 100 得百分点。`worse` 与 `better` 是右侧题均值更低和更高的题数。`model_gap.csv` 先对每道题计算 8B 的 drop 减去 2B 的 drop，再取平均。各区间以题目为单位有放回重采样 10,000 次，固定种子 3407，取 2.5% 和 97.5% 分位数。没有重复训练种子或多重检验校正。并列太多时区间可能退化，不能据此断言不存在差异。

## 下一组对照

现有实验缺少对干扰视角逐张置灰的完整记录。[matched.py](matched.py) 为同一批 11 题生成 113 个输入。每题一次原图，13 张必要图和 38 张干扰图各做一次移除、一次原位置灰。两种处理都沿用同一题干、同一参考选项。角色信息不进入提示词。

```bash
python matched.py ARCHIVE --out outputs/design
```

这一步只生成本地清单。若具备本地 Qwen3‑VL 权重和相应算力，可在另一个环境运行下面的独立实验，每种模型使用各自的新目录。

```bash
python -m pip install -r requirements.txt torch torchvision "transformers>=4.57,<5" accelerate
python matched.py ARCHIVE --model LOCAL_MODEL_DIR --device cuda:0 --out outputs/new-run
```

新脚本只加载本地权重，在选项字母中比较首 token 的概率。输出 `scores.csv` 和 `contrasts.csv`，其中 `gray_minus_remove` 表示两种操作的角色差值之差。这个强制选择协议与旧实验的自由生成评分不同，要在同一次新运行中比较各组。当前已验证清单及统计代码，未在真实权重上验证这条新推理路径。
