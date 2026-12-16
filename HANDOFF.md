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

轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 提交号: 基点 c9636c8，三轮登记 3bc5cc5，训练 e5d75a5，补验登记 8f25493，复算 23c6052。
审查结论: 保留 V22 为联合评分参照，V23、V24 未过跨场 VS 判据。三轮相对 V21 的 10% 爬坡 Brier 均未过。V1/V2 均为开发数据。
实验纪律: 用户要求同一方向至少三轮实质变化并完成复核，连续三轮未达标才考虑放弃，技术重跑不计。
已直接修复: 无。服务器连接超时后通过同机 IPv6 完成复核与回执取回。
运行信息: output/paired_gain_v12/joint_v22/RESULTS.md 含算法、消融、命令与负结果。服务器 TimeDARTFirst_joint_v17_c532daa，logs/joint_v22_r1。主回执 6063840d2f9d，复算 b5f6486ce03e。
运行信息: 4 项合成测试通过，主回放 85.51 秒，复核 62.51 秒。45 组核对，算法最大差 <1.61e−14，评分与区间 <2.73e−15。
关键数字: V2 共 35,510 机组窗。V22 对 V21 的 VS 降幅 K/P/H 为 V15 1.22% / 0.84% / 2.32%，强连续 1.15% / 0.88% / 2.27%。相对 C21、相似度平均也均支持。
关键数字: 加相同联合匹配的高斯比 V22 再降 0.11%–0.42%，Penmanshiel 两套区间均支持。早期 V1 回放 20,376 窗，V22 相对 C21 三场双区间正，对 V21 仅 Kelmarsh。
关键数字: V23 相对 V22 在 HoT 的 VS 恶化 5.28% / 5.38%。起报 ≥94% 额定占 10.9%，V15 实测变差矩 0.1940、条件目标 0.3017。V24 对 V23 仅 Kelmarsh 双区间正。
需要 Claude 做的: 无。
需要用户决定: 无。
