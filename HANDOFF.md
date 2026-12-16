# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 2026-12-15 用户指定 Codex 独立迭代，本节登记本次授权范围。 -->
轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 基线提交: c2ad81e
请求: 从十一版起自主迭代，测试双向功率动作和天气、运行状态、风险反馈的增量，收敛后统一汇报。
待审范围: git diff c2ad81e -- HANDOFF.md docs/STAGE_PLAN.md scripts/paired_gain_v2.py scripts/audit_paired_gain_v2.py scripts/paired_gain_v9.py scripts/run_paired_gain_v9.py scripts/audit_paired_gain_v9.py tests/test_paired_gain_v9.py scripts/paired_gain_v11.py scripts/audit_paired_gain_v11.py tests/test_paired_gain_v11.py scripts/paired_gain_v12.py scripts/run_paired_gain_v12.py scripts/audit_paired_gain_v12.py tests/test_paired_gain_v12.py output/paired_gain_v12
允许改动: HANDOFF.md, docs/STAGE_PLAN.md, scripts/paired_gain_v2.py, scripts/audit_paired_gain_v2.py, scripts/paired_gain_v9.py, scripts/run_paired_gain_v9.py, scripts/audit_paired_gain_v9.py, tests/test_paired_gain_v9.py, scripts/paired_gain_v11.py, scripts/audit_paired_gain_v11.py, tests/test_paired_gain_v11.py, scripts/paired_gain_v12.py, scripts/run_paired_gain_v12.py, scripts/audit_paired_gain_v12.py, tests/test_paired_gain_v12.py, output/paired_gain_v12/**
审查文件: docs/STAGE_PLAN.md
本轮决议: 用户授权 Codex 独立设计、实现、运行与复核。
需要你做的: 开发段迭代、复算与归档。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 提交号: 基点 b88e663，登记 b8f2471，V19–V21 为 6febc3a、ec0ec99、7e46393，复核 94d92b3，补验 83dfd1d。
审查结论: 保留按起报预测功率状态学习时距依赖。V19、V20 未过锁定对照，V21 通过。形变模板的独立增量尚缺证据。V2 重复开发。
实验纪律: 用户要求同一方向至少三轮有实质变化且完成复核的有效实验，连续三轮未达标才考虑放弃。技术重跑不计。
已直接修复: 无。
运行信息: output/paired_gain_v12/joint_v19/RESULTS.md 含三轮方案、同预算复验、命令与清单。服务器 TimeDARTFirst_joint_v17_c532daa，logs/joint_v19_r1，开发段 V1/V2。
运行信息: 3 项合成测试通过。V19–V21 分别 104.54、4.10、7.08 秒，复核 22.07 秒，补验 11.98 秒。权重最大差 <2.14e−14，评分与区间最大差 <4.75e−15，五份清单 SHA256 已核。
关键数字: V2 三场 35,510 个机组窗，4,367 个场内起报。V21 相对 V1 锁定对照，V15 的 VS 降幅 2.52% / 2.61% / 3.62%，强连续 2.36% / 2.51% / 3.61%。
关键数字: 对应 10% 爬坡 Brier 降幅 3.33% / 3.03% / 3.24% 与 3.13% / 2.85% / 3.18%。两个指标各 24/24 个时间分段点估计为正。
关键数字: V17、SimSchaake、递推高斯、同日期实测秩各自加状态校准对全局学习，V2 的 VS、Brier 均 24/24 组双区间正。相同校准下 Penmanshiel 高斯点估计更优，区间含零。
关键数字: 较早 V1 时段 20,376 个机组窗，V15 状态增量 VS 12/12 组双区间正，HoT 的 V17 中心按三场校正后含零。点预测 MAE 与场级区间另行评分。
需要 Claude 做的: 无。
需要用户决定: 无。
