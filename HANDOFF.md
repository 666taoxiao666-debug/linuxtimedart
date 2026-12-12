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

轮次: R1/2 | 阶段: peer-power-v1 | 分支: exp/peer-power-v1 | 提交号: 0101bdb（起点 c2ad81e）
审查结论: 2026-12-12 用户直接委托 Codex 优化、推送、服务器实验与低频巡检，以上 Claude 节仍属上一轮结算归档。本次为新增开发特征试验，待事后复核。
已直接修复: 无。复用已核验的 G1K-confirm 风向向量参照，新增同场其他机组的功率分布和一致变化。
运行信息: 服务器 TimeDARTFirst_peer_0101bdb 干净检出。timedart Python -B -u scripts/run_peer_power.py，数据根 /home/XT/nuist/pythoncode/TimeDARTFirst，--base 为该根下 outputs/logs/peer_power_v1/0101bdb_r1。
冒烟三场已完成，正式进程 PID 1404043 已持锁运行，见同名前缀 .log/.pid、smoke/ 和 train/ 回执。已启用 15 分钟短连接巡检，完成或明确不可继续即暂停。
关键数字: 三场、三个随机种子、四个预测时效，36 次正式拟合；验证段 V1 早停，V2 配对评估。两主场分别 ≥1%、区间下界为正、三个种子均改善。
需要 Claude 做的: 事后复核实时邻机输入来源、同小时排除自身、缺测时差分配对、参照哈希与窗口身份。
验证: Windows 14 项通过、3 项依赖 Linux fcntl。服务器 timedart 原缺 pytest，隔离到临时目录仅供测试，17 项全通过。训练未加载该目录。collab_check --codex 范围和分支仍取上轮 Claude 节。
本轮范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v1.json scripts/run_peer_power.py tests/test_peer_power.py output/peer_power_v1
需要用户决定: 该实验分支如果要合回主线，需另行确认并由 Claude 对齐交接范围。
