# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 按用户 2026-12-09 续办指令由 Codex 对齐字段。历史允许范围保留供门禁核对。 -->
轮次: R1/2 | 阶段: elexon-market-voi-v1 | 分支: codex/self-evolving-wiki | 基线提交: cbe6998
请求: 按用户批准将七组 Elexon 结算证据并入主线，核对原件与阶段回归，更新总台账。
待审范围: git diff cbe6998 -- HANDOFF.md docs/review/DECISIONS.md output/thesis_materials/延迟失盖与决策价值_Step0至5证据收口_20261208.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py, configs/latency_voi_step4_protocol.json, scripts/run_latency_voi_step4.py, scripts/latency_voi_step4_lib.py, tests/test_latency_voi_step4.py, configs/latency_voi_step4b*.json, scripts/run_latency_voi_step4b*.py, scripts/latency_voi_step4b*.py, tests/test_latency_voi_step4b*.py, configs/latency_voi_step5*.json, scripts/run_latency_voi_step5*.py, scripts/latency_voi_step5*.py, tests/test_latency_voi_step5*.py, configs/latency_voi_step2c_protocol.json, scripts/run_latency_voi_step2c.py, scripts/latency_voi_step2c_lib.py, tests/test_latency_voi_step2c.py, configs/elexon_market_voi_v1_protocol.json, scripts/*elexon_market_voi*.py, tests/test_elexon_market_voi_v1.py, output/elexon_market_voi_v1/**
审查文件: 冻结方案见 docs/STAGE_PLAN.md，协议提交 533e37a。
本轮决议: 用户已批准合并，实验归档 6d28fd3。
需要你做的: 主线校验后同步远端。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v1 | 分支: exp/paired-gain-v1 | 提交号: 基线 c2ad81e，新阶段与本节同提交
审查结论: 按用户 12 月 14 日要求先做观测增益，再接机组协同。开发版实现和本机测试已完成，待 Claude 审核本阶段方案与代码，尚未运行真实训练。
审查范围: git diff c2ad81e -- docs/STAGE_PLAN.md scripts/paired_gain_v1.py scripts/run_paired_gain_v1.py scripts/group_consistency_v1.py tests/test_paired_gain_v1.py HANDOFF.md
已直接修复: 无旧协议改动。站网两路共用同一批起报的遮挡与真实预报延迟。增益用 B1+B2，协同用 B3，均按最晚真值可用时刻隔离。HoT 任一段无完整名册时跳过全场台数。
运行信息: 本机合成数据运行真实 LightGBM 拟合及两阶段 PyTorch 训练，新增 11 项通过，Step 1 和 Step 2b 回归 28 项通过。三场 V1/V2 键哈希与登记一致。Windows 本次从已有 precipitation 环境加载 LightGBM 4.6.0，训练环境为 timedart。
关键数字: X2 开发段全员起报数 V1/V2 分别为 K 1168/1295、P 1357/995、HoT 0/0。HoT 同步上限 7/21。精度尚无新结果。
需要 Claude 做的: 只审上述增量与判据，重点核对同周期截短、折外标签到达、训练与起报时名册隔离、台数约束。按新阶段更新 Claude → Codex 的分支及允许范围，在 docs/review/DECISIONS.md 记录结论。
通过后转反重力: 在该实验分支的 Linux timedart 环境用既有开发输入先运行 python -B scripts/run_paired_gain_v1.py --logs outputs/logs --out outputs/logs/paired_gain_v1/smoke --mode smoke --group
小样核验: 先查 inputs、binding、时间边界、三场键、各场有效成对数、名册计数及 sha256.json。若数据错位、时间泄漏、标签异常或程序报错，保留记录并停止。
开发运行: 小样合格后将上述命令的 --mode smoke 改为 --mode dev，--out 改为 outputs/logs/paired_gain_v1/dev。保留全部原件，取回 results.json 和 sha256.json。各场两阶段判据和负结果见 docs/STAGE_PLAN.md。
需要用户决定: 本轮无。旧交接仍指向 elexon-market-voi-v1，协作检查的文件范围与分支须由新审核方在本人一节更新。
