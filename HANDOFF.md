# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-14 用户指定 Codex 独立设计、运行与复核。登记用户任务来源。 -->
轮次: R1/2 | 阶段: paired-gain-v6 | 分支: exp/paired-gain-v6 | 基线提交: c2ad81e
请求: 解释风速概率与功率剩余误差的关系，开发并独立复核第六版。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/audit_paired_gain_v4.py scripts/paired_gain_v6.py scripts/run_paired_gain_v6.py scripts/audit_paired_gain_v6.py tests/test_paired_gain_v6.py output/paired_gain_v6
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/audit_paired_gain_v4.py, scripts/paired_gain_v6.py, scripts/run_paired_gain_v6.py, scripts/audit_paired_gain_v6.py, tests/test_paired_gain_v6.py, output/paired_gain_v6/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 由 Codex 独立实施及复算。
需要你做的: 小样、完整运行、独立计分与结果归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v6 | 分支: exp/paired-gain-v6 | 提交号: 训练 79b3efb，结果见本提交
审查结论: 用户指定 Codex 独立完成。增量 1/3，运行状态 2/3，替换与整套机制 0/3。详见 output/paired_gain_v6/RESULTS.md。
已直接修复: 无。追加按预报命中拆解收益，复核原始数字及判定一致。
运行信息: Windows、Linux 各 31 项通过。scripts/run_paired_gain_v6.py --logs <日志根目录> --mode smoke 或 dev，scripts/audit_paired_gain_v6.py 加 --repo <训练目录> 独立复核。
运行信息: Linux 日志根目录 /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs，paired_gain_v6/{smoke,dev} 各 10 个文件 SHA256 通过。训练目录 /home/XT/nuist/pythoncode/TimeDARTFirst_gain6_79b3efb。
关键数字: K/P/HoT 第六版 MAE 139.794 / 188.841 / 199.248 kW。较第五版 +0.405 / +0.153 / −0.006 kW。
关键数字: 原功率预测特征使拟合第五版概率的均方误差下降约 55%，去重对功率的改善在 K 和 HoT 方向相反。
关键数字: P 高置信增风命中率 87.5%，第五版命中少错 0.804、失误多错 24.779 kW。保留 LightGBM-LUG 主参照。
需要 Claude 做的: 无。
需要用户决定: 无。
