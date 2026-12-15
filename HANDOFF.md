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

轮次: R1/2 | 阶段: paired-gain-v10 | 分支: exp/paired-gain-v10 | 提交号: 运行 50a3de1，归档见本提交。
审查结论: 独立回放及复算一致。四固定惩罚与替换各 1/3，完整机制 0/3，主动放弃 3/3。按预设停止替换，报告见 output/paired_gain_v10/RESULTS.md。
已直接修复: 补入九版原回归测试。扰动合成样本使用两个端点的中值以验证成熟之后的响应。
运行信息: Windows、Linux 各 40 项通过。小样/完整回放 3.01/15.79 秒，独立复核 2.81/21.36 秒。逐窗功率差 0，罚值最大差 <3.89e−13。两轮各 7 个文件及上游 SHA256 核对通过，20 项决议一致。
运行信息: scripts/run_paired_gain_v10.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs --mode smoke 或 dev，复核脚本 scripts/audit_paired_gain_v10.py 另加 --repo /home/XT/nuist/pythoncode/TimeDARTFirst_gain10_50a3de1。
关键数字: MAE 139.394 / 188.836 / 199.051 kW，较九版 +0.317 / +0.033 / +0.025，较零惩罚 +0.095 / −0.034 / −0.007。仅 Kelmarsh 两项下界都大于零。
关键数字: Penmanshiel 两倍惩罚时支撑比例预计 45.54%，实测 51.45%。HoT 漂移与自适应惩罚的交互差 −0.048 kW。
需要 Claude 做的: 无。
需要用户决定: 无。
