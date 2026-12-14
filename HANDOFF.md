# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-14 用户指定 Codex 独立设计、运行与复核。登记用户任务来源。 -->
轮次: R1/2 | 阶段: paired-gain-v7 | 分支: exp/paired-gain-v7 | 基线提交: c2ad81e
请求: 分解第六版的错向代价，开发并独立复核可主动放弃的第七版。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/paired_gain_v6.py scripts/paired_gain_v7.py scripts/run_paired_gain_v7.py scripts/audit_paired_gain_v7.py tests/test_paired_gain_v7.py output/paired_gain_v7
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/paired_gain_v6.py, scripts/paired_gain_v7.py, scripts/run_paired_gain_v7.py, scripts/audit_paired_gain_v7.py, tests/test_paired_gain_v7.py, output/paired_gain_v7/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 由 Codex 独立实施及复算。
需要你做的: 小样、完整运行、独立计分与结果归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v7 | 分支: exp/paired-gain-v7 | 提交号: 训练 6ebd494，结果见本提交
审查结论: 用户指定 Codex 独立完成。小样及完整开发段复核通过，主动放弃通过 3/3，联合增量、替换和完整机制均 0/3。详见 output/paired_gain_v7/RESULTS.md。
已直接修复: 无。
运行信息: Windows、Linux 各 31 项通过。scripts/run_paired_gain_v7.py --logs <日志根目录> --mode smoke 或 dev，scripts/audit_paired_gain_v7.py 附加 --repo <训练目录> 独立复核。
运行信息: Linux 日志根目录 /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs，paired_gain_v7/{smoke,dev} 各 10 个文件 SHA256 通过。训练目录 /home/XT/nuist/pythoncode/TimeDARTFirst_gain7_6ebd494。
关键数字: 第六版同向放大贡献新增错向损失 1.247 / 2.398 / 0.525 kW。第七版主动放弃相对执行同一建议少错 0.167 / 0.214 / 0.386 kW。
关键数字: 第七版 MAE 139.824 / 188.933 / 199.096 kW，相对第六版 −0.030 / −0.092 / +0.152 kW，三场区间均含零。保留 LightGBM-LUG 主参照。
关键数字: 放弃组全属最小档。P 最大档预计 +8.447，实际 −1.066。HoT 状态 2 仅 50 个起报，贡献 0.149 kW，区间含零。
需要 Claude 做的: 无。
需要用户决定: 无。
