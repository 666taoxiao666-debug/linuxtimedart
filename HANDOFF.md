# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-15 按用户独立执行指令由 Codex 登记本轮任务。 -->
轮次: R1/2 | 阶段: paired-gain-v10 | 分支: exp/paired-gain-v10 | 基线提交: c2ad81e
请求: 研究九版风险扣减与天气不对称性，实现并复核在线学习惩罚的第十版。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/paired_gain_v9.py scripts/run_paired_gain_v9.py scripts/audit_paired_gain_v9.py scripts/paired_gain_v10.py scripts/run_paired_gain_v10.py scripts/audit_paired_gain_v10.py tests/test_paired_gain_v9.py tests/test_paired_gain_v10.py output/paired_gain_v10
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/paired_gain_v9.py, scripts/run_paired_gain_v9.py, scripts/audit_paired_gain_v9.py, scripts/paired_gain_v10.py, scripts/run_paired_gain_v10.py, scripts/audit_paired_gain_v10.py, tests/test_paired_gain_v9.py, tests/test_paired_gain_v10.py, output/paired_gain_v10/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 用户授权 Codex 独立设计、实现、运行与复核。
需要你做的: 开发段小样、全量回放、独立复算和归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v10 | 分支: exp/paired-gain-v10 | 提交号: 运行前登记见本提交
审查结论: 以相同残差支撑估计核验动态惩罚相对固定强度的增量。
已直接修复: 无。
运行信息: 三场开发 V1、V2 独立顺序回放，旧起报满 5 小时才准入。
关键数字: 惩罚在 0 至 2 倍之间，冷启动 0.5 倍。
需要 Claude 做的: 无。
需要用户决定: 无。
