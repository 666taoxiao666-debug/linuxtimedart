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

轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 提交号: 运行 52940ee，归档 fa38b53。
审查结论: V1 选 V15，V2 晋级和替换门槛均通过 2/3 场，V16 回落。详见 output/paired_gain_v12/RESULTS.md。
已直接修复: 52940ee 将 HoT 尚未成熟的 7 窗排除出选模，复跑后入选结果相同，全部评分窗和两轮逐窗预测哈希一致。
运行信息: Windows、Linux 各 45 项通过。小样和全量回放 3.94/25.27 秒，复算 6.37/50.37 秒。预测差 0，选模与区间核对通过，每轮 8 文件及上游 SHA256 一致。
运行信息: scripts/run_paired_gain_v12.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs --mode smoke 或 dev，复核 scripts/audit_paired_gain_v12.py 另加 --repo /home/XT/nuist/pythoncode/TimeDARTFirst_gain12_52940ee，目录 paired_gain_v12_r1。
关键数字: V15 MAE 138.387 / 188.392 / 197.810 kW，比 V11 少错 0.877 / 0.385 / 1.067。Kelmarsh 和 HoT 两套区间全正。
关键数字: 比 V14 改善 0.255 / 0.361 / 0.532，比 LightGBM-LUG 改善 2.210 / 2.445 / 2.735，三场均通过两套分块。
关键数字: 2026-12-15 投稿核查补算，去掉显式预测轨迹多错 0.111 / 0.240 / 0.185 kW，三场两种区间均正。详见 output/paired_gain_v12/V15_PUBLICATION_CHECK.md。
关键数字: 41 台相对 LUG 的 MAE 点估计均改善，Kelmarsh 平均偏差变为 −10.98 kW。V2 探索性复算，待补同信息在线中位数与独立时间外验证。
需要 Claude 做的: 无。
需要用户决定: 无。
