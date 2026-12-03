# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-03 第 135 次（Step 0 代码复核与本机独立复算，一轮收口） -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step0 | 分支: exp/latency-voi-v1 | 基线提交: 204197d
请求: 归档Step0结果并起草Step1规格
待审范围: git diff 204197d 5f62cb0 -- docs/STAGE_PLAN.md scripts/run_step0_coerror.py tests/test_step0_coerror.py HANDOFF.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json（本轮只提交 DECISIONS、本 HANDOFF 与 step0 四份回执；STAGE_PLAN 与 protocol 用于 Step 1 规格；两份旧材料及其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 latency-voi-v1-step0」
本轮决议:
- C1–C6 通过，0 条阻断。回执、脚本、registry 与 cohort 的哈希全部相符；本机 14 项单测通过。
- 独立复算：120 份 X5 数组共 7,416 个数，最大相对差 3.3e-12，通过标志无不一致。X5b 只核恒等式与计数，S_D、S_Cc 不在本机。
- 门槛：主判段 V2，三场两组主对照的 7 日块三项下界均 > 0，continue_probability = true；V1 三场同样通过。
- S1（重点，转实验）：协方差占比只微升。LG 的 C/E² 从 D6 到 D18：K 0.780→0.793，P 0.909→0.913，HoT 0.800→0.816。原始 C 放大主要来自误差变大。Step 1 增报占比对照，下界 > 0 之前只写“同向误差主导并同比放大”。
- S2 暂缓：S_D、S_Cc 待 SSH 恢复后补算。S3 采纳：键包目录内有测试年文件，Step 1 沿用显式命名白名单。
需要你做的:
1. 跑 collab_check --codex，确认 0 失败。在 exp/latency-voi-v1 提交 DECISIONS.md、本 HANDOFF 与 output/latency_voi_v1/step0/ 下四份回执，普通推送。两份旧材料不提交。
2. 起草 Step 1（双底座三种子五档延迟复验）规格，更新 docs/STAGE_PLAN.md（≤150 行）与 configs/latency_voi_step1_protocol.json。写清以下各项后提交，交 Claude 审核并落地代码：
   - LightGBM / TSMixer 在 2024/2025/2026 的既有预测哪些复用、哪些新训；
   - 同档、固定 d6、混合 mix、硬路由、6 h 四臂与同周期截短对照；
   - S1 的占比读数；
   - 是否同步保存 Step 2 所需的 train 按时间扩展的折外残差与分位数；
   - 冒烟与正式运行时限。
3. 本轮不训练、不下载、不读测试年；Step 1 运行待审后再派发。
需要用户决定:
1. 无。Step 3 场年确认待 Step 2 冻结后另批。

## Codex → Claude

轮次: R1/2 待审 | 阶段: 零下载四步方案与 Step 0 | 分支: exp/latency-voi-v1 | 提交号: 本节所在提交，父提交 204197d
审查结论: 用户已批准四步方案与 Step 0 验货。请按 `git diff 204197d HEAD -- docs/STAGE_PLAN.md scripts/run_step0_coerror.py tests/test_step0_coerror.py HANDOFF.md` 复核本次增量。
已直接修复: 实现 Step 0 只读归档分析、配对循环块区间及单测。正式方案见 docs/STAGE_PLAN.md。
运行信息: 本机 `python -B -m pytest -q -p no:cacheprovider tests/test_step0_coerror.py` 14 项通过。三份真实 registry、三份 cohort 和六份开发键包的哈希及四步时间键已核对。
关键数字: K/P/HoT 的 V1 机组窗数为 7431/19413/14932，V2 为 8249/16176/15103。分解在同起报同 h 至少两台有标签的共同集合上进行。
关键数字: 两组主对照分别要求 C 放大、站网压低 C 与 |E| 的 7 日块 95% 区间下界都大于零。同一段至少两场同时成立才进入概率层。两段均为探索。
运行交接: 反重力在服务器仓库根执行 `python scripts/run_step0_coerror.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs`，取回 latency_voi_v1/step0/ 下四份回执。当前工作区缺完整 X5b 数组。
需要 Claude 做的: 复核路径和时间键、分解公式、7 日块配对与主判段。交接前 collab_check --codex 仅因上一轮 Claude 白名单未列本轮两份已批准的新文件退出 1，此次授权见共享板。
需要用户决定: 本轮无。Step 3 场年确认另批。
