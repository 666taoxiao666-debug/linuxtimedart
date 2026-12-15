# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-15 按用户独立执行指令由 Codex 登记本轮任务。 -->
轮次: R1/2 | 阶段: paired-gain-v11 | 分支: exp/paired-gain-v11 | 基线提交: c2ad81e
请求: 分解十版重罚误判，研究天气条件残差和联合决策，实现、运行并独立复核十一版。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/paired_gain_v9.py scripts/run_paired_gain_v9.py scripts/audit_paired_gain_v9.py tests/test_paired_gain_v9.py scripts/paired_gain_v11.py scripts/run_paired_gain_v11.py scripts/audit_paired_gain_v11.py tests/test_paired_gain_v11.py output/paired_gain_v11
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/paired_gain_v9.py, scripts/run_paired_gain_v9.py, scripts/audit_paired_gain_v9.py, tests/test_paired_gain_v9.py, scripts/paired_gain_v11.py, scripts/run_paired_gain_v11.py, scripts/audit_paired_gain_v11.py, tests/test_paired_gain_v11.py, output/paired_gain_v11/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 用户授权 Codex 独立设计、实现、运行与复核。
需要你做的: 开发段小样、全量回放、独立复算和归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v11 | 分支: exp/paired-gain-v11 | 提交号: 运行 6693971，归档见本提交。
审查结论: 开发判据 18 项独立复算一致。主门槛、联合替换及完整机制各 0/3，主动放弃 3/3，按登记停止替换。详见 output/paired_gain_v11/RESULTS.md。
已直接修复: 无。补充起报稳定概率和加减修正分解，原复核字段逐项一致。
运行信息: Windows、Linux 各 40 项通过。小样及完整开发回放 2.99/13.79 秒，最终复核 2.62/17.79 秒。逐窗功率差 0，输入与两轮各 7 个文件 SHA256 核对通过。
运行信息: scripts/run_paired_gain_v11.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs --mode smoke 或 dev，复核脚本 scripts/audit_paired_gain_v11.py 另加 --repo /home/XT/nuist/pythoncode/TimeDARTFirst_gain11_6693971。
关键数字: V2 MAE 139.265 / 188.777 / 198.876 kW，较十版 +0.129 / +0.059 / +0.175，三场区间均含零。
关键数字: 天气层较公共反馈 −0.007 / +0.096 / +0.244，HoT 七日下界 +0.013，八起报区间含零。稳定天气贡献 −0.189 / −0.454 / −0.846。
需要 Claude 做的: 无。
需要用户决定: 无。
