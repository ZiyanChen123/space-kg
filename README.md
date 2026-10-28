# space_kg

从文献批量构建知识超图，再对科学问题生成假说并核验。Web 界面 + 命令行两套入口。

```bash
conda activate langgraph_env
pip install -r requirements.txt
```

日常最常用的三件事，直接跳到对应小节：

| 我要做什么 | 去哪 |
|---|---|
| 打开界面用（含集群建隧道） | [§1 启动服务 + 访问地址](#1-启动服务--访问地址) |
| 跑某个脚本 / 出某张表 | [§2 脚本速查](#2-脚本速查) |
| 换 LLM 后端 | [§3 LLM 接入](#3-llm-接入) |

---

## 1. 启动服务 + 访问地址

**启动方式和对应的网址写在一起，看场景挑一个。**

### A. 本机运行

```bash
python run_web.py
```

打开 → **http://127.0.0.1:8000**

### B. 集群运行（服务在 mu01，本机要建隧道才能看）

**第 1 步** —— 在集群上把服务跑起来：

```bash
ssh czy@223.3.50.9
cd ~/space_kg && conda activate langgraph_env
nohup python run_web.py --host 127.0.0.1 --port 8000 > ~/web.log 2>&1 &
```

**第 2 步** —— 在**本机**另开一个终端，把隧道挂起来（这个窗口不要关）：

```bash
ssh -L 8000:localhost:8000 czy@223.3.50.9 -p 22
```

**第 3 步** —— 浏览器打开 → **http://127.0.0.1:8000**

本地和集群跑，网址是同一个 `http://127.0.0.1:8000`，区别只是集群那台要靠第 2 步的隧道接过来。

> 端口要对齐：`ssh -L 本地端口:localhost:集群端口`，两个端口要和 `run_web.py --port` 一致。
> 换端口就写成 `ssh -L 9000:localhost:8000 ...`，此时网址变成 http://127.0.0.1:9000。

集群上服务的日常维护：

```bash
tail -f ~/web.log        # 看日志
pkill -f run_web.py      # 停服务
```

隧道断了（网络抖动、笔记本休眠）就重跑第 2 步，网址不变。

### C. 局域网直连（同一网络内，不用隧道）

```bash
python run_web.py --host 0.0.0.0 --port 8000
```

启动时会直接打印出可用地址，照打即可：

```
本机访问 : http://127.0.0.1:8000
远程访问 : http://192.168.x.x:8000
提示     : 服务未启用认证，请仅在受信任网络中使用
```

**服务没有用户认证**，只在可信网络里这样开；要公网访问请套 Nginx + Basic Auth / HTTPS。

### run_web.py 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 监听地址，`0.0.0.0` 允许远程 |
| `--port` / `-p` | `8000` | 端口 |
| `--kg` | 空（自动挑 `data/final/` 里的） | 启动时预加载的知识图谱 |
| `--no-preload` | 关 | 不预加载 |
| `--reload` | 关 | 开发模式，改代码自动重载 |
| `--log-level` | `info` | `critical`/`error`/`warning`/`info`/`debug`/`trace` |

---

## 2. 脚本速查

复制即用。

下面的 `data/final/kg_global_*.db` 是**本地产物**，仓库里不带，先按 2.1 构建出来。
`.db`（SQLite）是默认存储；旧 `.json` 图谱仍可直接读取，路径写 `.json` 时会自动找同名
`.db`，反之亦然（`src/kgstore/io.py:existing_kg_path`）。需要 JSON 副本时用
`python -m src.kgstore export data/final/kg_global_Q8.db`。

### 2.1 构建知识图谱

```bash
python pipeline.py --batch \
    -i data/raw/md/ \
    --file-list config/subset100.txt \
    -o output/abl_Q8/ \
    --iterative \
    --kg-global-path data/final/kg_global_Q8.db
```

- **断点续跑**：重跑同一条命令即可，已处理过的会跳过；`--force` 强制重做。
- **全局 KG 是边跑边累积的**（`--kg-global-path`），没有「重建全局 KG」这一步，要重跑就归档别删。
- 只看当前配置：加 `--show-config`。完整参数：`python pipeline.py -h`。
- 消融开关：`--direct` / `--iterative`、`--no-conflict`、`--no-dedup`、`--no-summarizer`、`--no-annotator`、`--no-correction`；组合见 [§5.6](#56-消融配置)。

### 2.2 单问题 / 批量推理

```bash
# 单问题
python reasoning_cli.py --query "Does microgravity cause bone loss?" \
    --kg data/final/kg_global_Q8.db

# 批量（queries.txt 每行一个问题）
python reasoning_cli.py --batch --queries queries.txt \
    --kg data/final/kg_global_Q8.db \
    --output output/reasoning_result.json
```

常用开关：`--iterations 3`、`--threshold 0.6`、`--compare-hyperedge`（含/不含超边两种配置对比）、`--rag`（RAG 基线）。

**一次推理要多久**：本地 9B 上一轮完整推理（检索 + 生成 + 审计 + 迭代 + 结论）通常几分钟。两个开关会明显拉长，按需开：

- `--surprise` 贝叶斯惊奇度：每条断言 2n 次 LLM 调用，界面默认 n=30（论文主实验口径），本机要十几分钟。当「跑实验才开」的选项。
- `--iterations`：每多一轮就多一次审计 + 一次根因分析 + 一次精炼。

### 2.3 表 1–5 统计

```bash
python scripts/kg/stats_kg.py       --kg data/final/kg_global_Q8.db       # 表 1 规模
python scripts/kg/stats_quality.py  --kg data/final/kg_global_Q8.db       # 图 4 三维质量
python scripts/kg/stats_pipeline.py --kg data/final/kg_global_Q8.db
python scripts/kg/stats_dedup.py    --kg data/final/kg_global_Q8.db

python scripts/kg/verify_grounding.py --kg data/final/kg_global_Q8.db --sample 100    # 表 5
python scripts/kg/audit_provenance.py --kg data/final/kg_global_Q8.db --sample 300 --show 3

# 表 4 冲突与重复（--llm 才跑 LLM 辅助分组，慢）
python scripts/kg/stats_conflict.py --kg data/final/kg_global_Q8.db --llm --output data/reports/conflict
# 落盘 data/reports/conflict/kg_global_Q8/stats.json（读取端按这个约定找）
```

批量出报告、汇总 12 个消融组：

```bash
python scripts/kg/generate_report.py --batch --dir data/final/ --pattern "kg_global_*.db" \
    --output data/reports/full_report.json

python scripts/evaluation/ablation_summary.py --kg-dir data/final \
    --groups P1 P2 P3 P4 Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8
```

### 2.4 表 6 四方法对比

```bash
python scripts/evaluation/evaluate_comparison.py --queries queries.txt \
    --kg data/final/kg_global_Q8.db \
    --methods web rag binary hyper \
    --output output/table6_comparison.json
```

- `--surprise --surprise-samples 30` 另出贝叶斯惊奇度
- `--no-figures` 只出表格与统计，不画图
- `--no-mechanism-external` 检索不用外部工具（只用自有图谱；默认允许用）

### 2.5 表 7 基线对比（单智能体 / KARMA / kg-gen / 本系统）

四个方法必须跑在**同一个子集**上，否则不可比：

```bash
# 0) 生成子集清单（固定种子 42）
python scripts/data_prep/make_subset.py --input data/raw/md --count 100 --seed 42 --output config/subset100.txt

# 1) 单智能体基线：跳过多智能体协作与迭代修正，每个文本块一次性产出实体/关系/超边
python scripts/kg/single_agent_baseline.py --batch \
    -i data/raw/md/ \
    --file-list config/subset100.txt \
    -o output/baseline_single_agent/
# 产出 output/baseline_single_agent/kg_global.json
# 常用可选参数：--chunk-size 3000 --max-concurrent 4 --timeout 300 --force

# 2) KARMA 基线
python karma_baseline.py \
    -i data/raw/md/ \
    --file-list config/subset100.txt \
    -o output/karma_baseline/ \
    --kg-global-path data/final/kg_global_KARMA.db
# 产出 output/karma_baseline/kg_global.json + 逐篇 KG
# KARMA 本体不产出节点级三维质量分，适配层置占位值，脚本记为 N/A（占位），不计入均值

# 3) kg-gen（KGGen）基线
~/.local/kggen_env2/bin/python kg_gen_baseline.py \
    -i data/raw/md/ \
    --file-list config/subset100.txt \
    -o output/kggen_baseline/ \
    --kg-global-path data/final/kg_global_KGGEN.db \
    --chunk-size 3000 --provider openai
# 产出 output/kggen_baseline/kg_global.json + data/final/<篇名>_kggen_baseline_kg.json
# **必须用单独的评测环境**（依赖 dspy-ai / sentence-transformers，与 langgraph_env 冲突）：
#     <python3.12> -m venv ~/kggen_env2
#     ~/kggen_env2/bin/pip install --prefer-binary dspy-ai sentence-transformers ...
#     ~/kggen_env2/bin/pip install --no-deps -e <kg-gen 源码目录>
# kg-gen 无类型体系/无质量分/无本体映射/不支持超边，表中相应行记 N/A

# 4) 对比出表
python scripts/evaluation/baseline_comparison.py \
    --single-agent output/baseline_single_agent/kg_global.json \
    --karma        output/karma_baseline/kg_global.json \
    --kg-gen       output/kggen_baseline/kg_global.json \
    --ours         data/final/kg_global_Q8.db \
    -o output/baseline_comparison
# 加 --verify --sample 100 才跑 LLM 抽样验证，补上「加权准确率」那一列（慢）
```

也可以从前端「验证与评测 → 基线对比」跑，填三个产物路径、勾上抽样验证即可。

### 2.6 语料准备（一次性脚本，不是流水线的一部分）

把原始文献变成 `data/raw/md/` 的是 `src/data/` 下这三个：

| 脚本 | 作用 |
|---|---|
| `src/data/downloader.py` | 按 `data/raw/publications.csv` 下载 PDF 到 `data/raw/pdf/` |
| `src/data/pdf_converter.py` | 把 PDF 转成 Markdown，落到 `data/raw/md/` |
| `src/data/cleaner.py` | 删掉空 Markdown 与没有对应 Markdown 的孤儿 PDF |

它们是**一次性、面向 Windows 的数据准备脚本**：`downloader.py` / `pdf_converter.py` 里直接写死了 `D:\space_kg\...` 绝对路径，pipeline 运行时不 import 它们。

同目录/邻目录下另有三个**不是**同类：`src/data/pubtator_annotator.py`、`src/data/ontology_annotator.py`、`src/graph/neo4j_importer.py` —— 它们会在运行时被 import（分别由 `agent/core/annotator.py`、`agent/core/neo4j.py` 调用），**不要当成一次性脚本一起删掉**。

### 2.7 图谱存储与迁移（SQLite / JSON）

默认后端是 SQLite（`src/kgstore/`），后缀决定读写方式：`.db` 走数据库，`.json` 走原文件；
同名的另一种后缀会自动互找，所以旧的 `--kg xxx.json` 命令不用改。

```bash
python -m src.kgstore migrate --dir data/final          # 批量 kg_global*.json -> .db（默认逐张往返校验）
python -m src.kgstore convert data/final/kg_global_Q8.json   # 单张转换
python -m src.kgstore export  data/final/kg_global_Q8.db     # 导出同名 .json
python -m src.kgstore verify  a.json b.db                    # 字段级比较（任意格式组合）
python -m src.kgstore stats   data/final/kg_global_Q8.db     # 规模 + integrity_check
python -m src.kgstore vacuum  data/final/kg_global_Q8.db
```

转换是**无损**的：`store.load()` 与 JSON 字段级一致，未知顶层字段也会原样保留。
`data/final/` 下同名的 `.db` 与 `.json` 同时存在时，Web 列表与脚本默认只读 `.db`，JSON 视为导出副本。

代价是磁盘占用：payload 与索引都落库，`.db` 通常比 `.json` 大 1.4–1.9 倍，换来的是
**不把整图载进内存**与**增量写入**。Q8（5.5k 实体 / 4k 二元关系 / 2.8k 超边）实测：

| 操作 | JSON | SQLite |
|---|---|---|
| 冷启动到首次检索 | ~71 ms | ~23 ms |
| 冷启动到实体详情 | ~81 ms | ~3 ms |
| 增量并入一篇（80 实体 / 80 关系 / 20 超边） | ~410 ms（整图读改写） | ~25 ms（只写涉及行） |
| 峰值 Python 内存（检索一次） | ~66 MB | ~0.3 MB |

小图上把整图读进内存后反复检索，JSON 的纯内存扫描仍更快；数据库的优势在冷启动、
常驻内存、并发读取与增量构建。两者语义在 Web 的检索 / 详情 / 子图 / 统计口径上已对齐
（`tests/test_kgstore.py` 用同一张图跑两种后端逐项比对）。

---

## 3. LLM 接入

任何 OpenAI 兼容接口都能用，代码里没有渠道清单。命令行与后台任务读 `config/.env`：

```ini
LLM_BASE_URL="http://localhost:11434/v1"   # Ollama / LM Studio / 任何兼容口
LLM_MODEL="qwen3.5:9b"
LLM_API_KEY=""                             # 本地不校验，留空即可

EMBEDDING_BASE_URL="https://api.siliconflow.cn/v1"   # 嵌入模型，独立配置
EMBEDDING_API_KEY="sk-..."
EMBEDDING_MODEL="BAAI/bge-m3"
```

- **网页界面**：右上角「LLM 设置」填 Base URL / Model / API Key，留空的项用 `.env` 的值。设置存在浏览器本地、随请求发送，只影响这个浏览器发出的任务；换后端不用登服务器改文件。
- **命令行临时覆盖**：`--base-url ... --api-key ... --model ...`（三个主脚本都支持）。
- **集群兜底**：本地 `.env` 定义 `LLM_BASE_URL` / `LLM_MODEL`，集群 `config/.env` 定义 `LOCAL_BASE_URL` / `LOCAL_MODEL`；解析顺序是 `LLM_*` 优先、`LOCAL_*` 兜底（见 `agent/llm_factory.py`）。两个基线脚本**没有** `--base-url` 之类参数，想让它们换后端就改 `.env`。
- **不要设 LLM 输出长度上限**：关系抽取每条要输出实体名/类型/关系/三个评分/证据句，截断只会把合法输出切成无法解析的 JSON，导致整块关系丢失。真正的边界是 Ollama 的 `OLLAMA_CONTEXT_LENGTH`。

---

## 4. 前端页面

| 分组 | 页面 | 做什么 |
|---|---|---|
| 数据 | 总览 / 知识图谱 | 规模与类型分布；实体检索与详情；交互式子图（实体为圆、超边为菱形） |
| 问答与推理 | 单问题推理 | 机制证据检索 → 生成 → 轨迹审计 → 迭代；结果含结论、机制链条、断言支持率与依据来源、可选惊奇度 |
| | 批量推理 | 多问题批量跑；可同时跑含超边与不含超边两种配置 |
| 验证与评测 | 外部断言核验 / 联网检索基线 / 四方法对比 / 基线对比 | 单条断言实时核验；表 6 的四种方法同尺度对比；表 7 与基线方法的抽取质量对比 |
| 统计与质检 | 指标分布 / 冲突与重复 / 抽样验证 | 三维质量小提琴图；运行期拦截率与事后残留率；表 5 的 LLM 抽样复核 |
| 系统 | 任务 / 产物 / 参数配置 | 后台任务与日志；输出文件浏览下载；当前生效的阈值与权重（不含密钥） |

「四方法对比」「统计与质检」都是 POST 任务，点开始才跑，产物落在 `output/comparison/<job_id>/`、`output/stats/<job_id>/`。

评测问题集手工准备：`queries.txt` 每行一个问题，建议 30 个、每个涉及 3–8 个观察实体，且要落在图谱能解析的实体上，否则断言支持率会系统性偏低。

外部知识库请求有按主机限流 + 磁盘缓存（`cache/external/`）。瞬时故障（429 / 502 / 503 / 504）会退避重试至多 3 次；**500 不重试**（SPOKE 对不存在的路径稳定返回 500，重试只是白打请求）。重试仍失败就返回空结果，并在日志里记 warning：`[spoke] 请求失败（已重试 3 次）…`。

---

## 5. 集群

登录节点 `mu01`（脚本与 Web），推理节点 `gpu01`（Ollama）。`~/space_kg/` 是工程本体，`~/` 平铺集群脚本（仓库里的 `实验室集群脚本/` 同步到那里）。

### 5.1 同步代码

```powershell
pwsh 实验室集群脚本/sync_to_cluster.ps1 -DryRun      # 先看会传什么
pwsh 实验室集群脚本/sync_to_cluster.ps1              # 真传 + md5 校验
pwsh 实验室集群脚本/sync_to_cluster.ps1 -Only web/   # 只推 web/
```

看到 `✅ md5 全部一致` 才算成功。只覆盖代码与配置，**不动** `config/.env`、`data/`、`output/`、`cache/`、`logs/`；**只推不删**，本地删过的文件要手工从服务器删。改完代码要重启对应进程才生效。

### 5.2 Ollama（跑在 gpu01）

```bash
ssh gpu01 "~/ollama-ctl.sh start; ~/ollama-ctl-b.sh start"
ssh gpu01 "~/ollama/dist/linux-amd64/ollama ps"
ssh gpu01 "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"
```

A 组（P1/P3/Q3/Q5/Q7）走 GPU0 的 11434，B 组（P2/P4/Q2/Q4/Q6/Q8）走 GPU1 的 11435。
Ollama 在 gpu01、脚本在 mu01，**不要探测 `localhost`**。

健康标准：`UNTIL=Forever`、`PROCESSOR=100% GPU`，`eval` 约 30 tok/s。启动脚本里的 `OLLAMA_KEEP_ALIVE=-1` 与 `OLLAMA_LOAD_TIMEOUT=30m` 不要改小：`/home` 是 NFS、模型 6.2 GB，默认 5 分钟卸载后重载会超时返回 HTTP 500。

### 5.3 跑消融

```bash
~/check.sh                                                   # 进度与耗时
tail -f ~/ablation_logs/P3.log

pkill -f run_ablation; pkill -f 'pipeline\.py'                # 停
nohup ~/run_ablation_a.sh > ~/ablation_master_a.log 2>&1 &     # 重启（断点续跑）
nohup ~/run_ablation_b.sh > ~/ablation_master_b.log 2>&1 &
~/rerun_failed.sh P3                                          # 补跑失败论文并并回全局 KG
```

### 5.4 各表对应的集群 lane

消融之外，论文各表还有一批集群 lane，源码都在 `实验室集群脚本/`（同步脚本会推到 `~/`）：

| lane | 产出 |
|---|---|
| `run_single_agent.sh` | 表 7 的单智能体基线（100 篇） |
| `watch_lightrag.sh` | 等 kg-gen 让出 GPU1 后建 LightRAG 索引（表 6 那一列的前置） |
| `run_querygen.sh` | 生成表 6 用的 125 题查询集 |
| `lane_table6_v3.sh` | 表 6：125 题 × 六方法（并发 3 + 逐题检查点，用 `lightrag_env` 解释器） |
| `lane_table6_reaggregate.sh` | 采集结束后自动重算并出表 6 |
| `lane_grounding_repeats.sh` | 表 5 的忠实度：每类 100 条 × 3 次取多数票 |
| `lane_table7_repeats.sh` | 表 7 各基线列的忠实度（同一多数票口径） |
| `lane_table7_verify.sh` | 表 7 忠实度的单次版（早期口径，保留作对照） |
| `lane_id_census.sh` | 表 7 的标识符核验（覆盖率 / 可解析率 / 正确率） |
| `lane_karma_prov.sh` | KARMA 基线加溯源重跑（表 7 的 KARMA 列） |
| `lane_karma_followup.sh` | KARMA 跑完后自动补算它的 census 与忠实度 |
| `lane_kggen_prov.sh` / `lane_kggen_prov2.sh` | kg-gen 加溯源重跑；后者补跑因 `ulimit -n 1024` 而 EMFILE 失败的 11 篇 |

`lane_table6.sh` 是 Table 6 的 v1（串行，全量要 6 天），已被 v3 取代，文件内已注明。

### 5.5 数据安全

`kg_global_<组>.db` 由 `pipeline.py --batch` 边跑边累积，没有「重建全局 KG」这一步，要重跑就归档别删；`data/processed/**` 与 `cache/**` 是缓存，删了要多跑好几天。

### 5.6 消融配置

预处理层（表 2，2×2 析因）：

| 组 | 配置 | 含义 |
|---|---|---|
| P1 | `--direct --no-conflict --no-dedup --no-summarizer --no-annotator` | 无预处理基线 |
| P2 | `--direct --no-conflict --no-dedup --no-annotator` | 仅摘要压缩 |
| P3 | `--direct --no-conflict --no-dedup --no-summarizer` | 仅预标注 |
| P4 | `--direct --no-conflict --no-dedup` | 预处理全开 |

后处理层（表 3，Q1–Q8）：在 P4 之上叠加 `--direct` / `--iterative`、`--no-conflict`、`--no-dedup`。

| 组 | 配置 | 含义 |
|---|---|---|
| Q1 | `--direct --no-conflict --no-dedup` | 与 P4 相同：冲突消解关、语义去重关、迭代修正关；直接复制 P4 的全局 KG，别单独跑 |
| Q2 | `--direct --no-dedup` | 冲突消解开、语义去重关、迭代修正关 |
| Q3 | `--direct --no-conflict` | 冲突消解关、语义去重开、迭代修正关 |
| Q4 | `--direct` | 冲突消解开、语义去重开、迭代修正关 |
| Q5 | `--iterative --no-conflict --no-dedup` | 冲突消解关、语义去重关、迭代修正开 |
| Q6 | `--iterative --no-dedup` | 冲突消解开、语义去重关、迭代修正开 |
| Q7 | `--iterative --no-conflict` | 冲突消解关、语义去重开、迭代修正开 |
| Q8 | `--iterative` | 冲突消解开、语义去重开、迭代修正开，即**本系统** |

---

## 6. 指标口径（看到的数字是什么）

- **断言支持率**：一个评估智能体读**生成阶段留下的材料与工具调用轨迹**，逐条判断断言是否有据，并标出依据来自内部（本研究知识超图与原文分块）还是外部（文献库 / 联网 / 外部图谱）。它不检索，所以判定依据完全来自生成时实际查到的东西；超边整体算一条断言。迭代终止看它。
- **图谱锚点覆盖度**：执行器在超图上布尔匹配出的命中比例。辅助量，不是指标。
- **贝叶斯惊奇度**：先验只给最终断言，后验给完整生成上下文（图谱邻域 + 检索材料 + 工具轨迹），两者均值差按理论上界归一化。衡量「这批材料把信念推动了多远」，不区分内外来源。公式讲解见 `贝叶斯惊奇度-公式讲解.md`。
- **表 5 抽取质量**：ReAct 智能体调外部知识库逐条核对，三档 `correct` / `partial` / `incorrect`，加权正确率 = `(correct + 0.5 × partial) / n`。
- **表 6 统计**：均值 ± 标准差，95% 置信区间（均值 bootstrap、达标率 Wilson），方法间配对 Wilcoxon 符号秩检验（Holm 校正），效应量 Cliff's δ，逐问题分布画小提琴图。

口径实现只有一份：断言有效性在 `agent/validation/protocol.py`，质量三指标在 `agent.analysis.kg_stats`，断言支持率在 `agent/reasoning/trajectory_audit.py`。

---

## 7. 回归测试

```bash
python tests/run_all.py     # 33 个模块，不依赖真实数据产物
```

---

## 8. 目录结构

```
agent/                 多智能体流水线（orchestrator / 抽取 / 审计 / 推理 / 验证）
src/                   data（语料准备）、graph（Neo4j）、kgstore（SQLite 存取）
web/                   FastAPI 服务、前端静态资源、API 路由
scripts/
  kg/                  图谱统计、校验、修复、合并
  evaluation/          表 6/表 7 评测、消融显著性、后处理
  figures/             论文图（图 4/图 5、逐问题分布、人工评测报告）
  data_prep/           语料子集、题集、LightRAG 索引、人工评测包
  tools/               docx 编辑、冒烟检查等杂项
tests/                 回归测试（python tests/run_all.py）
config/                流水线 YAML 与 .env
data/                  原始语料与图谱产物（不随仓库分发）
```

`scripts/` 顶层仍保留同名薄入口（如 `scripts/stats_kg.py`），内部 `import` 与命令行都转发到
`scripts/<group>/` 下的实现，旧命令和集群脚本无需修改。新代码请直接引用分组路径。

---

## 附录：全部脚本

脚本只有两处：**仓库根**的 5 个入口，和 **`scripts/`**（按 `kg` / `evaluation` / `figures` /
`data_prep` / `tools` 分组）。集群上不会另有一份（`sync_to_cluster.ps1`
把 `scripts/` 整体推上去），所以**以本仓库为唯一权威**；如果发现集群上有仓库里没有的
`.py`，那是现场改的，必须拉回来。

`scripts/` 顶层的同名文件是兼容入口：命令行用 `runpy` 转发，`import` 直接返回分组里的
模块对象。它们不含实现，改动请去对应分组目录。

按「喂哪张表 / 图」排：

| 脚本 | 用途 |
|---|---|
| **入口（仓库根）** | |
| `pipeline.py` | 知识图谱构建主入口（批量、断点续跑、消融开关） |
| `reasoning_cli.py` | 推理入口：单问题 / 批量 / 超边贡献对比 / RAG 基线 |
| `run_web.py` | Web 服务启动入口，见 [§1](#1-启动服务--访问地址) |
| `karma_baseline.py` | KARMA 基线适配 |
| `kg_gen_baseline.py` | kg-gen（KGGen）基线适配（需单独的评测环境） |
| **语料与题集** | |
| `scripts/data_prep/make_subset.py` | 生成可复现的文献子集清单（`--seed 42`） |
| `scripts/kg/single_agent_baseline.py` | 单智能体基线（跳过多智能体协作与迭代修正，一次性抽取） |
| `scripts/data_prep/generate_query_set.py` | 按 persona–task 方案从语料生成评测问题集（表 6 的题集） |
| `scripts/data_prep/dump_single_agent_chunks.py` | 给单智能体基线补写分块原文缓存（供分块级回溯核验） |
| **表 1** | |
| `scripts/kg/stats_kg.py` | KG 基本规模指标 |
| **表 2 / 表 3 / 图 4 / 图 5** | |
| `scripts/evaluation/ablation_summary.py` | 汇总 12 个消融组的规模与三维质量 |
| `scripts/kg/stats_quality.py` | 置信度 / 清晰度 / 相关性三维质量分布 |
| `scripts/evaluation/ablation_significance.py` | 消融配置的逐篇配对显著性检验（Wilcoxon + Holm 校正 + Cliff's δ） |
| `scripts/figures/figure_ablation_overview.py` | 图 4：消融实验汇总图（a 分布 + b 增量贡献） |
| `scripts/figures/figure_ablation_significance.py` | 图 5：逐篇配对检验的效应量热图 |
| `scripts/kg/stats_pipeline.py` | 各阶段统计汇总 |
| `scripts/kg/stats_dedup.py` | 去重阶段统计 |
| **表 4** | |
| `scripts/kg/stats_conflict.py` | 事后冲突与重复检测（LLM 辅助分组） |
| **表 5** | |
| `scripts/kg/verify_grounding.py` | 来源忠实度核验（裁判只看原文分块，不调工具） |
| `scripts/kg/grounding_repeats.py` | 表 5 的重复判定：同一条目判 N 次取多数票，并报出逐条一致率与重复间波动 |
| `scripts/kg/diagnose_faithfulness_naming.py` | 诊断配置间忠实率差异是否由「实体名与原文逐字形式不一致」造成（**纯离线，不调 LLM**） |
| `scripts/kg/audit_provenance.py` | 审计「KG 知识单元 → 原始文本分块」的回溯可靠性 |
| **表 6** | |
| `scripts/evaluation/evaluate_comparison.py` | 六方法对比评测（列序与论文表 6 表头一致） |
| `scripts/evaluation/table6_postprocess.py` | 表 6 后处理：外部审计 + 方法间 pairwise 四维度胜率 |
| **表 7** | |
| `scripts/evaluation/baseline_comparison.py` | 单智能体 / KARMA / kg-gen / 本系统四者对比 |
| `scripts/kg/id_census.py` | 标识符核验的判据与统计（覆盖率 / 可解析率 / 正确率；可离线复盘已有明细） |
| `scripts/evaluation/id_correctness_significance.py` | 「标识符正确率」的两系统比较检验（Fisher 精确检验） |
| `scripts/tools/smoke_baseline_provenance.py` | 基线「分块级溯源」的轻量冒烟检查（不调 LLM、不占 GPU） |
| **运维与修复** | |
| `scripts/kg/generate_report.py` | 生成整合所有统计的完整报告 |
| `scripts/data_prep/build_lightrag_index.py` | 给 LightRAG 预建索引（只建一次，之后只查询） |
| `scripts/kg/merge_paper_into_global.py` | 把单篇结果并回全局 KG（集群补跑脚本调用） |
| `scripts/kg/repair_unmapped_penalty.py` | 修复「未映射实体被重复惩罚」的 confidence |
| `scripts/kg/repair_entity_types.py` | 把存量 KG 里体系外的实体类型改回兜底类别 `Other`（干跑/`--apply`） |
| `scripts/tools/docx_edit.py` | 安全的 `.docx` 编辑器（只动 run 级文本与段落样式） |
| `scripts/evaluation/score_bench_answers.py` | 把外部分数与过程指标并列成一条记录（SpaceOmicsBench 路径，未纳入论文） |
| `scripts/data_prep/merge_csv.py` | 合并两个 CSV 并按整行或指定列去重（原先散落在集群 `data/raw/` 下的一次性脚本） |

`src/data/` 下另有三个**一次性**数据准备脚本（`downloader.py` / `pdf_converter.py` /
`cleaner.py`），见 [§2.6](#26-语料准备一次性脚本不是流水线的一部分)；它们不在这张表里，
因为 pipeline 运行时不 import 它们。
