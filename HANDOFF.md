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

轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 提交号: 基点 4cdafe6，登记 113d495，实现 fb7e428，复核 8d5d157，补验登记 10fe8b9，补验 51cfaec，归档 46c4b51 和 c40869d。
审查结论: V27 各半混合通过 V22 三场双底座联合评分与保留目标，作为联合预测开发参照。单独自适应分支另列为补验候选，V1/V2 均已接触。
实验纪律: 同一方向完成三轮实质变化后再判断。V25 对 V22、V26 对 V25 存在跨场负结果。
已直接修复: 合成测试对衰减权重改用 13 位小数比较，差 1.11e−16。模型计算与判据沿用登记方案。
运行信息: output/paired_gain_v12/joint_v25/RESULTS.md 含算法、消融、命令、范围和区间。服务器 TimeDARTFirst_joint_v17_c532daa，logs/joint_v25_r1。清单主 231ea4b7fde6，核 dd9af5a2df1c，补 94c1bb32e7f2，已核验。
运行信息: 主 137.70 秒、核 144.75 秒、补 505.20 秒。45 组含早期回放，主输出最大差 <6.50e−15，主评分及区间 <1.59e−15。新增测试 6 项及旧版 4 项通过。
关键数字: V2 35,510 机组窗，V27 对 V22 的 VS 降幅 K/P/H 为 V15 2.09% / 1.72% / 1.55%，强连续 2.11% / 1.79% / 1.52%，对 V24 的 HoT 降幅 6.55% / 6.64%。
关键数字: V15 HoT 高组占比从 V1 拟合库 0.95% 增至 10.90%，观测变差矩从 0.3494 降至 0.1940。相对 V22 的高组贡献从 V24 −1188 到 V27 +22（×10⁻⁶）。
关键数字: V27 相对同状态递推高斯改善 1.32%–1.88%。V2 延迟分组 30/30 正，连续分段 22/24 正。增量反馈延至 24 或 48 小时仍通过目标。
关键数字: 单独自适应分支相对各半混合六组 VS 均好，P/H 两套区间正。早期未过对混合的跨场判据。额外扣减缺乏独立支持，HoT 高组对同结构回退增量在 14 日下限近零。
需要 Claude 做的: 无。
需要用户决定: 无。
