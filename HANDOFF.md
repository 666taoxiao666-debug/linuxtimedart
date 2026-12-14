# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-14 按用户授权由 Codex 据实登记第二版设计、执行与复核任务。 -->
轮次: R1/2 | 阶段: paired-gain-v2 | 分支: exp/paired-gain-v2 | 基线提交: c2ad81e
请求: 观测增益优先，复核机组协同，独立设计与完成第二版。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/run_paired_gain_v2.py scripts/audit_paired_gain_v2.py tests/test_paired_gain_v2.py output/paired_gain_v2
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/run_paired_gain_v2.py, scripts/audit_paired_gain_v2.py, tests/test_paired_gain_v2.py, output/paired_gain_v2/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 按用户指定由 Codex 实施及独立代码复算。
需要你做的: 开发段小样、完整运行、独立复算、结果归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v2 | 分支: exp/paired-gain-v2 | 提交号: 基线 c2ad81e
审查结论: 完成第二版，按预设门槛停止扩大。详见 output/paired_gain_v2/RESULTS.md。单路校正事后复算及树分裂次数是补充分析。
已直接修复: 无。训练及方案提交 f7b0571，独立复算与归档随本节提交。
运行信息: Linux outputs/logs/paired_gain_v2/{smoke,dev}。原件 27 项与第一版 142 项每次均通过校验。B3 回放误差 0。Windows 和 Linux 各 37 项测试通过。
关键数字: 相对 LUG 三场 V2 改善 0.447 / 1.558 / 1.085 kW，7 日和 8 起报块均为正。四个实用对照 1/3 场通过，完整归因 0/3。
关键数字: 同周期增强 0/3，越过两路范围 0/3，双路相对单路 1/3。补算单路相对 LUG 改善 0.387 / 1.638 / 0.822 kW。
关键数字: 台数辅助 0/2。Penmanshiel 台数特征分裂 0/288。HoT 无完整名册。
需要 Claude 做的: 无。
需要用户决定: 无。保留 LightGBM-LUG 主参照。
