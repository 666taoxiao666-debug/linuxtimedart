# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 用户于 2026-12-14 指定由 Codex 全程设计、修改、运行和复核。本节由 Codex 据实登记范围。 -->
轮次: R1/2 | 阶段: paired-gain-v1 | 分支: exp/paired-gain-v1 | 基线提交: c2ad81e
请求: 先检验成对增益，再检验机组台数一致性。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/run_paired_gain_v1.py scripts/paired_gain_v1.py scripts/group_consistency_v1.py scripts/audit_paired_gain_v1.py tests/test_paired_gain_v1.py output/paired_gain_v1
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/run_paired_gain_v1.py, scripts/paired_gain_v1.py, scripts/group_consistency_v1.py, scripts/audit_paired_gain_v1.py, tests/test_paired_gain_v1.py, output/paired_gain_v1/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 用户授权 Codex 直接实施，复核采用单独的评分代码。
需要你做的: 运行小样、开发段、复算并记录停止判据。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v1 | 分支: exp/paired-gain-v1 | 提交号: 基线 c2ad81e，初版 923c46e
审查结论: 由 Codex 接手本轮全流程。观测增益使用 B1+B2，台数一致性使用 B3，监督均先做时间隔离。
已直接修复: 按 B3 完整名册数决定能否训练。另查 V1/V2 名册数决定评价资格，保存逐窗口权重与截短预测。
运行信息: Linux timedart，python -u -B scripts/run_paired_gain_v1.py --logs <共享日志根> --out <共享日志根>/paired_gain_v1/smoke --mode smoke --group --workers 3。小样通过再换为 dev。
关键数字: 7 日块 95% 下界为正且至少两场同时通过该项三个对照。HoT 开发段最多 7/21 台同期。
需要 Claude 做的: 无。
需要用户决定: 无。
