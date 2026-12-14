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
审查结论: 按用户最新授权完成设计、训练与独立代码复算，两项均按预设规则 STOP，完整结果随本节提交。详见 output/paired_gain_v1/RESULTS.md。
已直接修复: 296c87c 按 B3 完整名册数决定训练资格，另查评价名册，记录逐窗权重与标签到达时间。
运行信息: 训练提交 296c87c，Linux timedart，outputs/logs/paired_gain_v1/{smoke,dev}。本机与 Linux 各通过 39 项。两次各 142 个文件 SHA256 核对通过。
复算信息: scripts/audit_paired_gain_v1.py 使用 X2 开发真值及独立评分代码。开发段主指标、分时距和区间端点最大差小于 0.00006 kW，Penmanshiel V1 等权分延迟差 0.0013574 kW 由单精度求和复现。
关键数字: V2 成对增益较 LUG 改善 0.262 / 0.148 / 0.552 kW，7 日块区间均含零。相对去掉成对项为 −0.015 / 0.036 / −0.404 kW，0/3 通过。
关键数字: 台数一致性较输入多错 1.656 / 0.663 kW，0/2 可评价场通过。HoT 的 B3、V1、V2 均缺完整名册。
关键数字: 按覆盖调权相对仅按时距改善 −0.022 / 0.029 / 0.004 kW，补充比较，只有第二场 7 日区间高于零。
需要 Claude 做的: 无。
需要用户决定: 无。开发判定到此收口，主参照保留 LightGBM-LUG。
