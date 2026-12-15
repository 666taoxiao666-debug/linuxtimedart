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

轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 提交号: 强对照 2d2dcc8，V17 登记 037190f、运行 c532daa、复核 202940b，V18 复核 e62869d。
审查结论: 保留 V15 点预测参照。V17 条件残差路径在两套底座上通过相对近期秩的功率变差评分门槛，V17 连续修正、V18 校准均未过完整门槛。
已直接修复: V17 合成测试发现批量停止引入约 1e−16 数值差，运行前改为逐行停止；审计首次导入了错误的同名模块，修复路径并复核全部结果。
运行信息: output/paired_gain_v12/joint_v17/RESULTS.md 含方案、命令与清单。服务器 TimeDARTFirst_joint_v17_c532daa，logs/joint_v17_r1。原件与回执 SHA256 已核。
运行信息: V17 合成、小样、全量 57.3 秒，V18 13.9 秒，迁移与同日期秩对照 29.2、9.3 秒。独立复算 V17 最大差 <2.6e−14，V18 区间最大差 <3.4e−16。
关键数字: V2 共 39,528 个机组窗，37,519 个可评路径。V17 比 V15 少错 +0.0180 / +0.0010 / −0.0117 kW，比上轮强基线少错 +0.336 / +0.174 / +1.517。
关键数字: 固定边际，相对近期秩，功率变差评分降幅 V15 2.04% / 0.50% / 2.11%，强基线 2.11% / 0.67% / 2.12%。均为 K、HoT 两套区间全正。
关键数字: 同 48 个历史时刻用误差秩对实测功率秩，功率变差及 10% 爬坡 Brier 在强基线均过 K/P，V15 均只过 K。适配对照，V2 重复开发。
关键数字: V18 对 V17 和同法校准强基线的 10% 爬坡 Brier 均为 0/3 场两套区间支持。结果清单 e5695549、b806d77b，迁移 091d70a0，秩对照 5ce63393。
需要 Claude 做的: 无。
需要用户决定: 无。
