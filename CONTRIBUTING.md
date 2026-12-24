# Glacier 协作开发指南

> 冰川恒静，默有千钧

## 先弄清一件事：GitHub 上为什么没有数据

仓库里只有代码（约 1 MB），`data/` 和 `.venv/` 都不在。

原因不是"忘了传"，是**数据不该进 Git**：

| 目录 | 体积 | 为什么不入库 |
|---|---|---|
| `data/raw/` | 657 MB | 可从接口再生；raw 层是不可变的原始证据，一旦提交就再也改不动（一改 Git 历史就脏了） |
| `data/processed/` | 54 MB | 派生产物，`*.parquet` 已在 `.gitignore` 里 |
| `.venv/` | 504 MB | 可重建 |

GitHub 单文件上限 100 MB，`data/raw/daily` 里就有超限文件，硬传必然失败。Git LFS 免费额度只有 1 GB 存储 / 1 GB 月流量，一个 clone 就吃掉大半 —— 也不合适。

**所以数据走「两条路」，见下。**

---

## 一分钟上手

```bash
git clone https://github.com/KeKejsy/Dragon-Tiger-List-Limit-Up-Prediction-Quant-Tool.git
cd Dragon-Tiger-List-Limit-Up-Prediction-Quant-Tool
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
./.venv/Scripts/python.exe -m unittest discover tests   # 应输出 Ran 288 tests ... OK
```

代码到这一步就能跑测试了，但**跑模型还缺数据**。

## 数据怎么拿（两条路）

### 路线 A：直接下载成品数据集（适合只做建模/改模型的人）

从 GitHub Releases 页面下载成品压缩包并解压到 `data/processed/`（含 `dataset_v1.parquet`、`seal_features.parquet` 等清洗后特征表），解压即用。

### 路线 B：自己跑一遍数据管线（适合改特征/加数据源的人）

```bash
./.venv/Scripts/python.exe scripts/01_fetch_lhb.py                 # 龙虎榜，约 2.5 分钟
./.venv/Scripts/python.exe scripts/01b_fetch_lhb_seats.py          # 买卖前五营业部席位明细
./.venv/Scripts/python.exe scripts/01c_fetch_sector_map.py         # 官方二级行业映射
./.venv/Scripts/python.exe scripts/04b_fetch_daily_sina.py         # 日线（新浪源，稳）
./.venv/Scripts/python.exe scripts/02_fetch_minute.py              # 5 分钟线，最慢，6 小时+
./.venv/Scripts/python.exe scripts/03_build_features.py
./.venv/Scripts/python.exe scripts/03b_build_seat_features.py
./.venv/Scripts/python.exe scripts/10_build_seal_features.py
./.venv/Scripts/python.exe scripts/10b_build_intraday_and_regime.py
./.venv/Scripts/python.exe scripts/10c_build_sector_features.py
./.venv/Scripts/python.exe scripts/05_build_dataset.py
```

**注意**：东财 `stock_zh_a_hist_em` 限流极狠（约 700 只后触发，冷却 40 分钟以上，重试会延长冷却）。日线请用新浪源 `04b`。5 分钟线只有 baostock 有，2020 年起、需要断点续传，跑一整晚是正常的。

改特征的人必须走路线 B —— 成品数据集里没有 raw 层。

---

## 开发流程

### 分支与 PR

`main` 是受保护的，**不要直接往 main 推**。

```bash
git switch -c feat/cooc-feature        # 新功能
git switch -c fix/limit-price-rounding # 修 bug
git switch -c docs/update-readme       # 文档
```

提交后推上去，在 GitHub 上开 Pull Request，等 CI 绿了再合并。

### 提交信息

用「类型: 做了什么」，中文即可：

```
feat: 加入板块共现特征（实测 ΔAUC +0.0001，未采用）
fix: 修正 rename 方向写反导致机构字段静默丢失
docs: 补充数据获取的两条路线
refactor: 把 isotonic 校准抽到 src/models/calibrate.py
test: 补 NDCG 手算校验
```

**一次提交只做一件事。** 顺手改的格式、无关重构另开提交。

### Review

代码改动需要至少一个人看过。重点看三件事：

1. **有没有未来函数**（见下）
2. **结论有没有被数据支持** —— 说"提升了"就得有 AUC/收益对比，不能只贴一句"效果不错"
3. **失败也要写进去** —— 试过没用的方案，写进 README 或 docstring，别让下一个人再试一遍

---

## 这个项目的特殊规矩

### 1. 未来函数是头号大敌

任何特征都不许用 T+1 及以后的信息。三条硬规则：

- `shift` 只允许 `shift(+k)`
- 历史统计量的分子分母都取「当前行之前」的累计量（`cumsum` 错位）
- 市场情绪类的滚动基准必须先 `shift(1)`，把当日排除在外

`tests/test_features_lhb.py::TestNoLookahead` 用截断法强制校验，别绕过它。

### 2. 涨停价必须用 Decimal

`round(p * 1.1, 2)` 有 **1.3%** 的错误率（1.15 应为 1.27 却得 1.26）。一律走 `src/labels/limit_price.py`。

### 3. 注释写「为什么」，不写「是什么」

```python
# 差：把涨幅限制为 10%
# 好：主板 10%，但 2026-07-06 起 ST 从 5% 提到 10%，日期从 regime.py 取，不要硬编码
```

这个项目里大量注释记录的是**踩过的坑**（哪一行日志、差多少个点、误判了多少条），它们是资产，别删。

### 4. 新特征必须做消融

加特征不看单跑效果，看「加进去 AUC / RankIC 涨多少」。同一个折、同一个种子、只换特征集，统一在 `scripts/29_deep_upgrade_lab.py` 做消融验证。

**ΔAUC < 0.005 基本等于白加** —— 换种子就能抖出来。没有消融就提 PR，会被打回去。

### 5. 改标签要全链路重跑

标签动了，之前所有回测数字作废。README 里的结论要一起更新，否则后人会拿着过期数字做判断。

### 6. 换行符统一 LF，别把 CRLF 带进来

仓库根目录有 `.gitattributes`（`* text=auto eol=lf`），正常用编辑器改不会出问题。

但**用脚本批量改文件时必须显式指定换行符** —— Windows 上 Python 的
`Path.write_text()` 默认把 `\n` 转成 `\r\n`：

```python
p.write_text(s, encoding="utf-8", newline="\n")   # 对
p.write_text(s, encoding="utf-8")                  # 错，会写进 CRLF
```

这个坑真踩过：用脚本批量补 README 时，4 个文件被写成 CRLF 提交，
剩下 12 个是索引 LF / 工作区 CRLF，混在一起。后果是别人改一行、
你看到整个文件都变了，`git blame` 也全乱。

提交前自查一条命令就够：

```bash
git ls-files --eol | grep crlf    # 应该没有输出
```

纯换行符的提交已经记进 `.git-blame-ignore-revs`，blame 会跳过它。

---

## PR 检查清单

- [ ] `./.venv/Scripts/python.exe -m unittest discover tests` 全绿
- [ ] 没有提交 `data/`、`.venv/`、`*.parquet`、`*.log`
- [ ] 新特征做了消融，ΔAUC 写在 PR 描述里
- [ ] 新结论更新了 README（包括失败的尝试）
- [ ] 没有硬编码日期/涨跌幅比例，走 `src/config/regime.py`
- [ ] 密码/token/API key 没有出现在任何文件里

---

## 千万不要提交

```
.venv/          虚拟环境
data/raw/       原始数据（657 MB）
data/processed/ 中间产物
*.parquet
*.log
```

`.gitignore` 已经覆盖，但 `git add -f` 能强行绕过去 —— 一旦提交了大文件，清理 Git 历史很麻烦（要 `filter-repo` 重写整条历史）。

**提交前先跑 `git status`，看一眼要提交什么。**
