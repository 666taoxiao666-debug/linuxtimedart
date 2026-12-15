# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-14 用户指定 Codex 独立设计、运行与复核。登记用户任务来源。 -->
轮次: R1/2 | 阶段: paired-gain-v9 | 分支: exp/paired-gain-v9 | 基线提交: c2ad81e
请求: 追踪气象过程、成熟残差漂移和动作可信度，设计并检验第九版动态修正。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/paired_gain_v9.py scripts/run_paired_gain_v9.py scripts/audit_paired_gain_v9.py tests/test_paired_gain_v9.py output/paired_gain_v9
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/paired_gain_v9.py, scripts/run_paired_gain_v9.py, scripts/audit_paired_gain_v9.py, tests/test_paired_gain_v9.py, output/paired_gain_v9/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 由 Codex 独立实施及复算。
需要你做的: 小样、完整运行、独立计分与结果归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v9 | 分支: exp/paired-gain-v9 | 提交号: 运行 cac07b8，复核归档见本提交
审查结论: 按用户要求独立实施与复算。相对八版和静态同先验均为 1/3，主动放弃 3/3，联合增量、替换及完整机制均为 0/3。
已直接修复: 无。实测风速分组为计分后的补充诊断，两轮原有复核字段一致。
运行信息: Windows 和 Linux 各 35 项测试通过。小样 1.91 秒，开发回放 8.29 秒，独立复核 1.59 / 11.28 秒。逐窗功率最大差 0，漂移误差小于 1.10e−15，分数和区间误差小于 1.14e−13。
运行信息: scripts/run_paired_gain_v9.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs --mode smoke 或 dev，scripts/audit_paired_gain_v9.py 另加 --repo /home/XT/nuist/pythoncode/TimeDARTFirst_gain9_cac07b8。
运行信息: 日志 paired_gain_v9/{smoke,dev} 各 7 个 SHA256 及上游清单一致。报告见 output/paired_gain_v9/RESULTS.md。
关键数字: 三场九版 MAE 139.711 / 188.869 / 199.077 kW，相对八版 +0.276 / +0.039 / +0.067 kW。保留 LightGBM-LUG 主参照。
关键数字: K 实测稳定时八版收缩损失 0.290，九版追回 0.214。P 八版实测减风贡献 +0.564，增风 −0.427。两场九版实际增风仍有损失。
需要 Claude 做的: 无。
需要用户决定: 无。
