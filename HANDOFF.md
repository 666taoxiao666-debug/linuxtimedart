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

轮次: R1/2 | 阶段: paired-gain-v12 | 分支: exp/paired-gain-v12 | 提交号: V15 52940ee，原归档 fa38b53，预登记 2a115da，强基线训练 8fbd58c。
审查结论: V15 同信息量三项主张均未通过跨场联合条件。见 output/paired_gain_v12/validation/RESULTS.md。原开发晋级结果见 output/paired_gain_v12/RESULTS.md。
已直接修复: 独立审计首次沿时距归一化导致小样核对失败，改为天气三类归一化并加断言，重做全部复核。训练实现按三类归一化。
运行信息: validation/{test_controls,run,audit,mechanism}.py，服务器 TimeDARTFirst_v15_equal_8fbd58c，logs/v15_equal_info_v1。两端各 4 项边界测试，主运行含小样 708.82 秒，4,350 次分位数树拟合。
运行信息: 清单 cd8950ee、补算 f4d8614c、审计 0131e8ed。独立复算评分差 <3.4e−14，入选对照全量重拟合逐窗一致。
关键数字: V15 MAE 138.387 / 188.392 / 197.810 kW，相对 V1 锁定强连续对照少错 0.318 / 0.173 / 1.529，只有 HoT 两套区间全正。
关键数字: V15 对单一共享偏移 +0.162 / +0.012 / +0.154，对正负各一偏移 +0.059 / +0.034 / +0.028。
关键数字: 比强制修正 +0.191 / +0.159 / +0.329，但比 V1 选定最小档跳过仅 +0.009 / +0.013 / +0.006，后者区间均含零。
关键数字: 轨迹使 V15 少错 0.111 / 0.240 / 0.185，减去连续模型同特征获益后无一场两套区间均正。开发段多次复用，独立时间外有效性仍未知。
需要 Claude 做的: 无。
需要用户决定: 无。
