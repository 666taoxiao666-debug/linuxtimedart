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

轮次: R1/2 | 阶段: peer-power-v5 | 分支: exp/peer-power-v5 | 提交号: 承接 93b88ba，本提交登记双模型对照
审查结论: 用户要求分析第四轮并继续优化。冻结第二轮与第四轮各占一半，以普通双种子、无时间换算双模型作为对照。
已直接修复: 无。新增脚本、配置及单测，保留旧结果。
运行信息: Windows 35 项通过，3 项限 Linux。服务器计划跑 38 项测试，冒烟通过后只做一轮正式距离对照拟合。
关键数字: K/P/HoT 第四轮相对第二轮 h4 收益在 V1 为 −0.120/−1.176/−0.396，在 V2 为 0.239/1.282/0.496 kW，V2 区间均跨 0。
本轮范围: git diff 93b88ba -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v5.json scripts/run_peer_power_v5.py tests/test_peer_power_v5.py output/peer_power_v5
需要 Claude 做的: 如用户要求，复核等权和同模型数对照。
需要用户决定: 旧结算交接范围未更新，保留独立实验分支。
