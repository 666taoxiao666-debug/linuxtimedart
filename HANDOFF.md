# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-14 用户指定 Codex 独立设计、运行与复核。登记用户任务来源。 -->
轮次: R1/2 | 阶段: paired-gain-v5 | 分支: exp/paired-gain-v5 | 基线提交: c2ad81e
请求: 分解第四版跨场反向收益，预测未来风速变化概率与可信度，开发并独立复核第五版。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/audit_paired_gain_v4.py scripts/paired_gain_v5.py scripts/run_paired_gain_v5.py scripts/audit_paired_gain_v5.py tests/test_paired_gain_v5.py output/paired_gain_v5
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/audit_paired_gain_v4.py, scripts/paired_gain_v5.py, scripts/run_paired_gain_v5.py, scripts/audit_paired_gain_v5.py, tests/test_paired_gain_v5.py, output/paired_gain_v5/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 由 Codex 独立实施及复算。
需要你做的: 小样、完整运行、独立计分与结果归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v5 | 分支: exp/paired-gain-v5 | 提交号: 基线 c2ad81e
审查结论: 第五版训练前判据见 docs/STAGE_PLAN.md。
已直接修复: 无。
运行信息: 待小样及完整运行。
关键数字: 第四版相对第二版平均偏移 0.001 / 9.941 / −10.606 kW。
需要 Claude 做的: 无。
需要用户决定: 无。
