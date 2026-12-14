# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-14 用户指定 Codex 独立设计、运行与复核。登记用户任务来源。 -->
轮次: R1/2 | 阶段: paired-gain-v8 | 分支: exp/paired-gain-v8 | 基线提交: c2ad81e
请求: 复核第七版的大幅修正偏差，独立实现、运行和复核第八版条件分布校正。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/paired_gain_v6.py scripts/paired_gain_v7.py scripts/run_paired_gain_v7.py scripts/audit_paired_gain_v7.py scripts/paired_gain_v8.py scripts/run_paired_gain_v8.py scripts/audit_paired_gain_v8.py tests/test_paired_gain_v8.py output/paired_gain_v8
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/paired_gain_v6.py, scripts/paired_gain_v7.py, scripts/run_paired_gain_v7.py, scripts/audit_paired_gain_v7.py, scripts/paired_gain_v8.py, scripts/run_paired_gain_v8.py, scripts/audit_paired_gain_v8.py, tests/test_paired_gain_v8.py, output/paired_gain_v8/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 由 Codex 独立实施及复算。
需要你做的: 小样、完整运行、独立计分与结果归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v8 | 分支: exp/paired-gain-v8 | 提交号: 训练 0634cc0，归档见本提交
审查结论: 用户指定 Codex 独立实施。小样和完整开发段通过独立复算。联合增量、替换与完整机制各 0/3，主动放弃 2/3。详见 output/paired_gain_v8/RESULTS.md。
已直接修复: 单元测试最初合成样本仅 30 个起报，扩为 60 个使首折满足 5 小时成熟边界及有效起报要求。
运行信息: Windows 和 Linux 各 31 项测试通过。scripts/run_paired_gain_v8.py --logs <日志根目录> --mode smoke 或 dev，scripts/audit_paired_gain_v8.py 追加 --repo <训练目录> 复核。
运行信息: Linux 日志根目录 /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs，paired_gain_v8/{smoke,dev} 每轮 10 个 SHA256 核对通过。训练目录 /home/XT/nuist/pythoncode/TimeDARTFirst_gain8_0634cc0。
关键数字: 第八版 MAE 139.986 / 188.908 / 199.144 kW，较七版 −0.162 / +0.024 / −0.048 kW。保留 LightGBM-LUG 主参照。
关键数字: P 原最大档最后一步多错 2.449，八版实际平均幅度 45.305 kW，组内由 −1.066 变为 +1.281。K 缩小过多，三场新增放弃均损失收益。
需要 Claude 做的: 无。
需要用户决定: 无。
