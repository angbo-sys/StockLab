# StockLab · A股超短线量化实战终端 & Agent 闭环系统

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB Vectorized](https://img.shields.io/badge/Engine-DuckDB%20%2B%20Parquet-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Data: HiThink Financial-API](https://img.shields.io/badge/Data-HiThink%20Financial--API-0b66ff)](https://fuyao.aicubes.cn/)
[![Agent Skill Ready](https://img.shields.io/badge/Agent-SKILL.md%20Ready-8A2BE2)](#5-ai-agent-技能原生调用指南)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**StockLab** 是一套专为 **A 股超短线交易（打板接力 / 主动断板反包 / 20cm·30cm 弹性套利 / 容量中军低吸 / 老龙头缩量二波）** 原生构建的本地量化复盘、盘中脉搏与全周期风控闭环系统。

不同于泛化的多市场研报摘要工具或静态提示词模版，StockLab 以 **10 年全市场不复权日 K + 全历史除权因子 Parquet（逾 1000 万行，DuckDB 毫秒级向量化聚合）** 为底座，将情绪周期、流行战法动态探针、恶劣龙虎榜席位鉴毒、个股历史股性 DNA、精确控异动安全限高价、全天候时间轴风控（`17:45 → 00:00 → 09:26 → 09:45 → 盘中 → T+1`）与交易员交割单心魔纠偏**真正闭环耦合到每一只候选股的仓位上限、止损线与账户级滚动回测中**。

---

## 目录

- [核心特色与架构闭环](#核心特色与架构闭环)
- [所需数据源、官方申请链接与配置方法](#所需数据源官方申请链接与配置方法)
- [快速开始（安装、同步与启动 Web 终端）](#快速开始安装同步与启动-web-终端)
- [全场景详细使用指南](#全场景详细使用指南)
  - [1. 三栏 Bento Web 量化终端使用](#1-三栏-bento-web-量化终端使用)
  - [2. 每日全时间轴命令行（CLI）实战工作流](#2-每日全时间轴命令行cli实战工作流)
  - [3. 券商交割单离线导入与三大心魔自动纠偏](#3-券商交割单离线导入与三大心魔自动纠偏)
  - [4. 自定义本地单股 / 组合 T+1 策略扩展](#4-自定义本地单股--组合-t1-策略扩展)
  - [5. AI Agent 技能原生调用指南](#5-ai-agent-技能原生调用指南)
  - [6. Docker 容器化启动](#6-docker-容器化启动)
- [仓库目录结构](#仓库目录结构)
- [隐私安全与免责声明](#隐私安全与免责声明)

---

## 核心特色与架构闭环

```mermaid
flowchart LR
    A["10年全市场日K + 除权因子\nDuckDB 向量化底座"] --> B["17:45 盘后引擎\nH/F/L 分位情绪 · 4段心电图 · 断魂层解剖"]
    B --> C["动态流行战法探针\n近10日7大战法胜率 & 电风扇轮动指数"]
    B --> D["硬核鉴毒与排雷漏斗\n股性DNA · 龙虎榜马甲回溯 · 控异动限高价 · 准ST/减持否决"]
    C & D --> E["明日五大实战选股池\n打板 / 绕异动反包 / 20cm套利 / 中军低吸 / 老龙头二波"]
    E --> F["00:00 午夜突发公告排雷\n立案/减持/问询/预亏 命中强制 0%"]
    F --> G["09:26 隔夜外盘 + 集合竞价核对\n撤单诱多识别 · 盘口卡位新星"]
    G --> H["09:45 VWAP 分时均线承接复核\n站稳均线确认 vs 高开破均线诱多"]
    H --> I["盘中双源脉搏 & T+1 持仓诊断\n做T底仓重算保本线 · 连亏刹车 · 心魔纠偏"]
    I --> J["跨日漏斗实盘账本 & 10万本金滚动复利回测"]
```

### 八大核心引擎能力

1. **严格无未来函数的 H / F / L 历史分位情绪周期 & 四阶段心电图**
   - 基于 `[T-250, T-1]` 滚动窗口计算 **热度 `H`、赚钱反馈 `F`、亏钱效应 `L`** 分位数，自动判定七大情绪阶段（`冰点候选 / 退潮 / 修复 / 启动确认 / 主升扩散 / 高潮分化 / 混沌试错`）及 N1–N8 转折节点。
   - **日内情绪四阶段心电图（Intraday ECG）** 与 **非 ST 接力断魂身位解剖台（Tier Kill-Zone）**：若当日出现 `📉 竞价诱多·全天单边派发杀` 或某连板身位晋级率 `≤15%` 且吃面率 `≥45%`，次日对应接力仓位自动降档或拦截非前排跟风至 `0%`。
2. **近 10 日大 A 流行战法动态探针 & 题材一日游 / 5 日资金回流鉴定**
   - 自动用近 10 个交易日全市场真实 T+1 盈亏评测 7 大主流战法（大容量趋势抱团、主动断板反包绕异动、10cm 定锚→20cm/30cm 套利、一进二换手卡位、高标连板、分歧弱转强、首阴龙回头），对冰点失效战法**自动熔断**，同时计算 **量化平铺/电风扇轮动指数（0–100）**。
   - 追踪主流题材近 5 日脉冲轨迹（`🚀 主升强化 / ♻ 分歧回流 / 🥀 峰值退潮余温`），自动对余温退潮题材扣分并减半仓位上限。
3. **120 日涨停股性 DNA 画像（妖股溢价血统 vs 惯性炸板渣男股）**
   - 单次 DuckDB 向量化扫描全市场近 120 日摸板历史：对历史触板 `≥3` 次且封住率 `<45%`（或封板次日平均溢价 `≤-2.5%`）的 **`🚨 惯性炸板骗炮体质(渣男股)`** 直接硬拦截移入黑名单；对封板率 `≥75%` 且次日溢价 `≥+2.2%` 的 **`🔥 顶级妖股溢价血统`** 给予优先加权。
4. **掠夺性龙虎榜席位鉴毒 & 陌生马甲大数据回溯**
   - 不仅识别 **量化砸盘席位、三板组/庄游协同锁筹、营业部自买自卖对倒（自动豁免沪深股通通道）、假机构马甲双向做 T、一日游游资、拉萨散户天团接盘**，还结合本地 10 年日 K 自动回溯买榜任意陌生营业部近 20 次上榜后的真实 T+1 砸盘率与次日溢价率，自动抓获新分仓马甲。
5. **沪深北分板块精确《明日控异动安全限高价》 & 准 ST / 减持硬排雷**
   - 严格按沪深主板、科创板、创业板、北交所对应基准指数偏离值公式，精确倒推明日不触发严重异动的极限股价（`safe_max_price`）与剩余安全涨幅空间。
   - 批量扫描最新季报净资产为负（`holder_equity_total < 0`）、营收利润恶化准 `*ST` 风险、近 45 日大股东实质减持（自动豁免高管 `≤0.15%` 零星减持）、左峰 60 日筹码密集套牢区及次新 `≥55%` 死亡换手。
6. **全天候四道时间轴验证（`00:00` 午夜排雷 → `09:26` 竞价 → `09:45` VWAP → 盘中双源脉搏）**
   - **`00:00` 午夜公告排雷**：自动扫描五大选股池晚间突发的立案、减持、监管函、业绩预亏与解禁公告，命中强制降为 `0%`。
   - **`09:26` 隔夜外盘 + 集合竞价核对**：叠加纳指/标普/恒科/离岸人民币/VIX 宏观风向，核验五大池开盘区间、9:19→9:25 撤单诱多及竞价未匹配量。
   - **`09:45` 分时均价线（`VWAP`）承接复核**：区分“高开站稳均线真强”与“高开破开盘价与均线诱多派发”。
   - **盘中双源高可用容灾**：主接口超时或限流时无缝切换腾讯极速行情源（`qt.gtimg.cn`），并计算 3 分钟斜率脉冲异动（`🚀 3分钟直线抢筹点火` / `⚠ 高位放量跳水破均线`）。
7. **T+1 持仓保本线精算、离线交割单 FIFO 心魔诊断 & 主动闭环纠偏**
   - 精确扣除双边最低 5 元佣金、印花税与滑点计算真实保本价；支持**分批止盈 / 做 T 后重算剩余底仓真实总权益保本线**。
   - **100% 本地离线券商交割单导入**：自动按 FIFO 配对还原完整回合盈亏，诊断三大短线心魔，并**主动反向收紧选股池仓位上限、9:25 盘口脉冲追高锁与持仓硬止损线**。
8. **三层实盘前向漏斗账本 & 10 万本金全市场账户滚动复利回测**
   - `account-backtest` 在全市场历史日 K 上严格按时间因果滚动模拟 10 万元小资金账户（计入高开抢筹附加滑点、秒板不可成交、炸板逆向选择、一字跌停锁死顺延、最低 5 元佣金损耗），同步输出**零摩擦理论净值 vs 真实摩擦损耗审计、水下回撤曲线、月度盈亏矩阵与各战法实盘归因拆解**。

---

## 所需数据源、官方申请链接与配置方法

本仓库**不包含任何内置私有密钥**。运行前只需准备 **1 个核心行情数据源密钥**（其余容灾行情、外盘与日历均已内置免配；大模型与推送均为可选增强）。

### 数据源与外部服务总览表

| 类别 | 服务 / 数据源名称 | 是否必填 | 官方网址 / API Key 申请链接 | 对应 `.env` 变量 | 系统用途说明 |
| --- | --- | :---: | --- | --- | --- |
| **核心主数据源** | **同花顺金融数据服务**<br>（HiThink Financial-API / 扶摇） | **必填** | • 官网：[https://fuyao.aicubes.cn/](https://fuyao.aicubes.cn/)<br>• **申请 API Key**：[https://fuyao.aicubes.cn/admin/](https://fuyao.aicubes.cn/admin/)<br>• 接口文档：[https://fuyao.aicubes.cn/docs/](https://fuyao.aicubes.cn/docs/)<br>• 官方开源仓库：[Hithink-Tech-Org/Financial-API](https://github.com/Hithink-Tech-Org/Financial-API) | `HITHINK_FINANCE_API_KEY`<br>`HITHINK_BASE_URL` | 全市场 10 年不复权日 K 与全历史除权因子 Parquet 导出包（`Market Dumps`）、涨跌停/炸板池、连板天梯、龙虎榜席位与营业部战绩、异动监控、9:25 竞价与盘中快照、季报排雷、交易所公告解读、新股日历、期指 `IM` 与商品基差 |
| **盘中容灾行情** | **腾讯财经极速行情公开接口** | 内置免配 | • 站点：[https://gu.qq.com/](https://gu.qq.com/)（`qt.gtimg.cn`） | 无需配置 | 盘中主接口超时、离线或触发限流时，自动无缝降级接管选股池实时现价、分时均价线（`VWAP`）与 3 分钟斜率先锋异动 |
| **隔夜外盘宏观** | **Yahoo Finance 全球指数接口** | 内置免配 | • 站点：[https://finance.yahoo.com/](https://finance.yahoo.com/) | 无需配置 | 早盘 `09:26` 自动拉取隔夜纳指（`^IXIC`）、标普 500（`^GSPC`）、恒生指数、恒生科技、离岸人民币（`USDCNH`）与 `VIX` 恐慌预警 |
| **A 股交易日历** | **exchange-calendars (`XSHG`)** | 内置免配 | • 仓库：[gerrymanoim/exchange_calendars](https://github.com/gerrymanoim/exchange_calendars) | 无需配置 | 本地离线精确判定上交所/深交所/北交所法定节假日、盘前盘中盘后时段与下一交易日 |
| **AI 语义增强**<br>*(可选)* | **OpenAI 兼容大模型接口**<br>（DeepSeek / OpenAI / 通义千问 / Ollama） | **可选**<br>*(不配亦可完整运行)* | • DeepSeek：[https://platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)<br>• OpenAI：[https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)<br>• 阿里云百炼：[https://bailian.console.aliyun.com/](https://bailian.console.aliyun.com/)<br>• 本地 Ollama：[https://ollama.com/](https://ollama.com/) | `LLM_API_KEY`<br>`LLM_BASE_URL`<br>`LLM_MODEL` | 用于每日涨停碎片化概念的 AI 语义聚类与单股收盘辅助文字解读。**未配置时自动使用内置主线同义词典与纯量化引擎，不影响五大选股池、排雷与回测** |
| **风控消息推送**<br>*(可选)* | **飞书 / 钉钉 / 企业微信机器人** | **可选** | • 飞书机器人：[文档链接](https://open.feishu.cn/document/client-docs/bot-v3/add-custom-bot)<br>• 钉钉机器人：[文档链接](https://open.dingtalk.com/document/robots/custom-robot-access)<br>• 企微机器人：[文档链接](https://developer.work.weixin.qq.com/document/path/91770) | `ALERT_WEBHOOK_URL` | 在 `00:00` 午夜突发暴雷、`09:26` 竞价诱多、盘中临板点火与持仓破止损时自动推送报警（macOS 本地默认支持系统桌面通知） |

### 密钥申请与 `.env` 配置步骤

1. **获取同花顺金融数据 API Key**：
   - 打开 [https://fuyao.aicubes.cn/](https://fuyao.aicubes.cn/) 使用同花顺账号登录；
   - 前往 **[控制台管理页 https://fuyao.aicubes.cn/admin/](https://fuyao.aicubes.cn/admin/)** 创建 API Key 并复制。
2. **创建本地私有 `.env` 文件**（`.env` 已被 `.gitignore` 永久排除，不会进入 Git）：
   ```bash
   cp .env.example .env
   ```
3. **编辑 `.env` 填入配置**：
   ```ini
   # 必填：同花顺金融数据 API Key
   HITHINK_FINANCE_API_KEY=在此粘贴你在_fuyao.aicubes.cn/admin_申请的密钥
   HITHINK_BASE_URL=https://fuyao.aicubes.cn

   # 可选：若希望启用 AI 题材聚类，以 DeepSeek 为例（留空则使用纯量化+内置同义词典）
   LLM_API_KEY=
   LLM_BASE_URL=https://api.deepseek.com/v1
   LLM_MODEL=deepseek-chat

   # 可选：飞书 / 钉钉 / 企业微信机器人 Webhook URL
   ALERT_WEBHOOK_URL=
   ```

---

## 快速开始（安装、同步与启动 Web 终端）

### 第 1 步：克隆仓库与安装依赖

要求 **Python `3.11+`**（推荐使用 `venv` 或 `uv`）：

```bash
git clone https://github.com/angbo-sys/StockLab.git
cd StockLab

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 第 2 步：首次同步 10 年全市场日 K 与除权因子底座

首次使用时，将同花顺官方 `Market Dumps` 全市场日 K（约 1000 万行 Parquet）与公司行动复权因子同步到本地 `data/close_cache/market/`（之后系统每日会自动增量补齐近 10 日日 K，无需重复全量下载）：

```bash
.venv/bin/python scripts/close_sentiment.py sync --full
.venv/bin/python scripts/close_sentiment.py sync --factors
```

### 第 3 步：生成最新收盘日复盘归档并启动 Web 终端

```bash
# 计算并存档最近一个已收盘交易日的全维情绪周期与明日五大选股池
.venv/bin/python scripts/close_sentiment.py today

# 启动本地 Web 服务（默认监听 http://127.0.0.1:8018）
.venv/bin/python app.py
```

打开浏览器访问 **http://127.0.0.1:8018** 即可使用完整量化终端（交互式 OpenAPI 文档位于 **http://127.0.0.1:8018/api/docs**）。

---

## 全场景详细使用指南

### 1. 三栏 Bento Web 量化终端使用

Web 终端顶部分为三大主视图标签（**`情绪周期`** / **`收盘研究`** / **`策略回测`**）及右侧全局 **`单股五关体检`** 搜索框：

- **「情绪周期」主驾驶舱（默认首页）**：
  - **首屏三栏 Bento 驾驶舱**：左侧养家 `0–100°` 综合情绪温度计与仓位总闸门；中栏 `H / F / L` 分位仪、炸板率/晋级率与量化电风扇轮动指数；右栏近 60 日赚钱效应 vs 亏钱效应双曲线交互图表；底部挂载 **日内情绪四阶段心电图**。
  - **盘中实时脉搏与先锋异动**：交易时段点击顶部 `⚡ 实时刷新` 或开启 `每30秒/60秒自动轮询`，实时监控涨跌停家数、1 小时人气飙升榜、3 分钟斜率抢筹/跳水先锋闪讯及选股池 `VWAP` 信号灯。
  - **明日五大实战选股池**：渐进式页签切换 **核心精选 / 打板接力池 / 绕异动反包池 / 20cm·30cm 套利池 / 容量中军与低吸池 / 老龙头二波池 / 排雷黑名单**。每只标的均标注精确开盘买点窗口、股性 DNA、龙虎榜鉴毒标签、《明日控异动安全限高价》及建议仓位上限；点击行末 **`+持仓`** 可一键带入参考买价与战法代号进入持仓管理。
  - **连板晋级天梯 × 接力断魂身位解剖台**：左右双栏直观对照各板层存活龙头与断板大面重灾区。
  - **早盘 `09:25 / 09:45` 双节点核验台**：交易日早盘一键校验隔夜外盘逆风预警、集合竞价未匹配量/撤单诱多及 `09:45` 分时均线站稳情况，结果自动同步回填至上方选股池徽章。
  - **我的 T+1 持仓与离线交割单心魔台账**：支持录入持仓、记录**分批减仓 / 做 T 锁定净利并重算底仓保本线**，以及粘贴券商交割单执行 FIFO 回合配对与三大心魔诊断。
  - **跨日漏斗绩效账本 & 10 万本金滚动复利回测**：可视化展示真实前向归档胜率、零摩擦 vs 真实佣金滑点损耗审计、水下回撤曲线与月度收益矩阵。
- **任意个股「五关体检」抽屉**：
  - 在顶部搜索框输入 6 位代码或中文简称（如 `002439` 或 `启明`），即时弹出该股的 **情绪适配关、题材地位关、量价指标与股性 DNA 关、龙虎榜席位鉴毒关、财务/减持/控异动限高排雷关** 五关体检报告。
- **「收盘研究」与「策略回测」**：
  - 查询任意 A 股或场内 ETF 的 60 日筹码成交密集区、最新财报/基金重仓股与分时催化新闻（也可点击右上角 `个股资讯` 进入独立资讯流检索页 `/news.html`）；并可对最多 6 只标的运行含高开抢筹附加滑点、`T+1 硬止损`、`移动止盈` 与 `T+1 弱势开盘退出` 的日频组合回测。

### 2. 每日全时间轴命令行（CLI）实战工作流

所有功能均可通过 `scripts/close_sentiment.py` 在终端或 `cron` / macOS `launchd` 定时任务中自动化执行（追加 `--json` 即可输出紧凑 JSON）：

| 建议执行时间 | 命令示例 | 作用说明 |
| :---: | --- | --- |
| **17:45（盘后）** | `.venv/bin/python scripts/close_sentiment.py today --refresh` | 增量同步日 K，计算当日情绪周期、战场三维解剖、近 10 日流行战法探针并归档五大选股池 |
| **17:50（盘后）** | `.venv/bin/python scripts/close_sentiment.py picks` | 终端直出题材一日游鉴定、恶劣席位鉴毒、控异动安全限高价与明日五大选股清单 |
| **00:00（午夜）** | `.venv/bin/python scripts/close_sentiment.py night-veto` | 扫描五大选股池晚间突发减持、立案、问询函、业绩暴雷与解禁公告，命中强制锁死 `0%` 仓位 |
| **09:26（竞价后）** | `.venv/bin/python scripts/close_sentiment.py auction --refresh` | 核对隔夜外盘预警 + 9:25 集合竞价强弱、9:19→9:25 撤单诱多与盘口超预期卡位新星 |
| **09:45（开盘后）** | `.venv/bin/python scripts/close_sentiment.py opening --refresh` | 复核 `09:45` 真实分时均价线（`VWAP`）站稳承接有效 vs 高开破均线诱多跳水 |
| **盘中任意时刻** | `.venv/bin/python scripts/close_sentiment.py live --watch 30` | 终端每 30 秒持续盯盘：涨跌停封板率、小时飙升榜、先锋异动与选股池实时触发灯 |
| **盘后 / 周末** | `.venv/bin/python scripts/close_sentiment.py styles`<br>`.venv/bin/python scripts/close_sentiment.py ledger`<br>`.venv/bin/python scripts/close_sentiment.py account-backtest --days 250` | 查看近 10 日赚钱战法排行、跨日实盘漏斗绩效账本与 10 万本金全市场滚动复利回测 |

更多实用单点命令：

```bash
# 单股短线五关排雷体检
.venv/bin/python scripts/close_sentiment.py checkup --code 002439

# 代码或中文名称模糊检索
.venv/bin/python scripts/close_sentiment.py search --query 启明

# 命令行诊断 T+1 持仓（含分批止盈锁定利润后的底仓真实保本价）
.venv/bin/python scripts/close_sentiment.py holdings \
  --positions '[{"code":"002439","buy_date":"2026-12-24","buy_price":10.0,"shares":500,"initial_shares":1000,"realized_pnl":489.75,"pattern":"P1"}]'

# 回补最近 20 个交易日历史情绪存档以初始化跨日漏斗账本
.venv/bin/python scripts/close_sentiment.py backfill --days 20
```

### 3. 券商交割单离线导入与三大心魔自动纠偏

你可以将普通券商客户端导出的 CSV / TSV 交割单文本粘贴进 Web 终端「券商交割单导入」，或通过 CLI 本地导入（**100% 本机离线解析，绝不外传**）：

```bash
.venv/bin/python scripts/close_sentiment.py journal --import-file ./my_broker_trades.csv
```

系统按 FIFO 自动配对买卖回合（扣除最低 5 元佣金与印花税），一旦统计出显著心魔，会**自动介入后续风控参数**：
- 命中 **`⚡ 盘中手痒计划外野单`** → 自动在 `09:25` 竞价盘口新星面板点亮防追高红牌锁；
- 命中 **`❄ 低温逆势管不住手`** → 在冰点/退潮期自动对全选股池仓位上限额外乘以 `×0.6` 强制缩仓；
- 命中 **`⚖ 赚小钱就跑、亏大钱死扛`** → 自动将选股池与持仓诊断硬止损线收紧 `15%`；连亏 2 笔自动半仓、连亏 3 笔强制空仓冷静。

### 4. 自定义本地单股 / 组合 T+1 策略扩展

在 [`custom_strategies/`](custom_strategies/) 下新建小写英文 `.py` 文件（例如 `my_trend.py`），保存后刷新网页或调用 `replay` 即可生效：

```python
NAME = "我的均线突破"
PARAMS = {"days": 15}  # 参数须为 1~250 的整数

def signal(bars, params):
    # bars 为截至当前信号日的升序日 K 列表（无未来数据），返回 1=入场持有, -1=离场空仓, 0=维持现状
    n = params["days"]
    if len(bars) < n:
        return 0
    avg = sum(row["close"] for row in bars[-n:]) / n
    return 1 if bars[-1]["close"] > avg else -1
```

### 5. AI Agent 技能原生调用指南

仓库内置完整 Agent Skill 规范文件：[.agents/skills/a-share-short-term/SKILL.md](.agents/skills/a-share-short-term/SKILL.md)。
在 **Antigravity / Claude Code / Cursor** 等支持 `.agents/skills` 的 Agent 工具中打开本仓库后，你可以直接用自然语言提问：

- *“看看现在大 A 盘中实时情绪怎么样？最近流行什么战法？有哪些题材是一日游陷阱？”*
- *“基于今晚盘后量化归档，给我明天的打板接力、绕异动反包和 20cm 套利备选，标清楚龙虎榜席位鉴毒和控异动安全限高价。”*
- *“帮我给 002439 做个短线五关排雷体检，再诊断一下我昨天 10 块钱买的半仓底仓今天止损线设在哪。”*

Agent 会严格按照 `SKILL.md` 中的八条量化铁律调用本地 CLI `--json` 真实数据作答，杜绝大模型凭空编造股票代码或无视情绪门控仓位上限。

### 6. Docker 容器化启动

```bash
cp .env.example .env
# 编辑 .env 填入 HITHINK_FINANCE_API_KEY 后构建运行（挂载本地 ./data 目录持久化 10 年日 K）：
docker build -t stocklab:latest .
docker run -d --name stocklab --env-file .env -p 127.0.0.1:8018:8018 -v "$(pwd)/data:/app/data" stocklab:latest
```

---

## 仓库目录结构

```text
stocklab/
├── app.py                         # 独立 FastAPI 服务入口（托管 Bento Web 终端与 /api/v1/close-lab/*）
├── .env.example                   # 环境变量配置模板（含数据源申请链接，零真实密钥）
├── stocklab/
│   ├── config.py                  # 环境变量与本地配置加载器
│   ├── client.py                  # 同花顺扶摇原生 REST 客户端与 A 股/ETF 代码规范化
│   ├── calendar.py                # A 股交易日历（exchange-calendars XSHG + 离线兜底）
│   ├── llm.py                     # 可选 OpenAI 兼容 JSON 推理、隔夜外盘快照与 Webhook 推送
│   ├── data/ashare_names.json     # 离线 A 股代码—中文简称基线词典
│   ├── api/router.py              # FastAPI 全量量化接口路由
│   └── services/
│       ├── close_market.py        # 10 年日 K + 除权因子 Parquet 同步与 DuckDB 向量化事件引擎
│       ├── close_sentiment.py     # H/F/L 分位情绪状态机、N1-N8 节点、存档与自动 T+1 复盘归因
│       ├── close_plans.py         # 五大实战选股池、00:00/09:26/09:45 核验与 T+1 持仓诊断
│       ├── close_forensics.py     # 量价八象限、龙虎榜鉴毒、股性DNA、战场解剖、五关体检与账户回测
│       ├── close_live.py          # 近 10 日流行战法探针、题材持续度评估与盘中双源脉搏雷达
│       ├── close_notify.py        # 离线交割单 FIFO 解析、三大心魔画像、连亏刹车与桌面/Webhook 预警
│       ├── close_strategies.py    # 自定义单股/等权组合 T+1 真实摩擦撮合引擎
│       └── close_report.py        # 单股/场内 ETF 收盘事实底座构建
├── web/                           # 零前端构建依赖的原生三栏 Bento 暗黑/浅色双主题 Web 终端
├── scripts/close_sentiment.py     # 统一命令行入口（人类终端 & Agent --json 双模式）
├── custom_strategies/             # 可扩展自定义日频策略插件
├── .agents/skills/a-share-short-term/SKILL.md
├── docs/architecture.md           # 详细量化口径与 API 路由参考文档
└── tests/                         # 完整离线单元测试套件（48 项 pytest 用例）
```

---

## 隐私安全与免责声明

### 隐私与密钥安全设计

- 本仓库不包含任何第三方 API Key；`.env`、`/data/` 行情缓存、个人持仓、券商交割单及交易台账（`account_journal.json`）均已在 [`.gitignore`](.gitignore) 中严格排除。
- 同花顺 `HiThinkClient` 在请求异常、超时或配额限制时绝不在日志或异常消息中拼接 `X-api-key` 或短期预签名下载 URL。
- 单元测试可在完全断网且屏蔽 `.env` 的环境下验证：
  ```bash
  ENV_FILE=/dev/null .venv/bin/python -m pytest -q
  ```

### 免责声明（Risk Disclaimer）

本项目仅供 **量化策略研究、历史数据分析与软件工程学习交流** 使用，**不构成任何证券投资建议、交易指令或收益承诺**。A 股超短线交易具有极高的价格波动与本金亏损风险（包括但不限于一字跌停流动性锁死、严重异动停牌核查、极端退潮连续跌停等）。使用者应独立判断并自行承担一切市场交易风险，项目作者与贡献者不对任何直接或间接投资盈亏承担责任。
