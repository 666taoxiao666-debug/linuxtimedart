# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-11-30 第 124 次（按用户裁决落实 R2-B1、R2-B2，吸收 R2-S1，I0 方案定稿） -->
轮次: R2/2 | 阶段: I0 | 分支: exp/I0 | 基线提交: 1557145
请求: 只运行（提交定稿，派发 I0-0 服务器只读盘点；方案不再审）
待审范围: git diff 1557145 -- docs/STAGE_PLAN.md docs/review/DECISIONS.md
允许改动: HANDOFF.md, output/i0/inventory/**（反重力回执）, output/thesis_materials/**（已有未提交文件保持现状，不提交）, output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**（均保持现状，不提交）, output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md（保持现状，不提交）
审查文件: docs/review/I0-R2-codex.md（已结，不再新开审查）
本轮决议: R2-B1、R2-B2 按用户 2026-11-30 裁决采纳，R2-S1 采纳。见 DECISIONS「阶段 I0」R2 决议表。不改阈值、不加臂、不换数据年份。

改动位置（docs/STAGE_PLAN.md，行号为改后文件）:
- R2-B1：39 行（§I0-0 第 5 项要判断日志是"逐消息"还是"终态单条"，写入 value）；96–97 行（实时重建在 99% 门槛之外，还要求每次开始、清除、修订的可见时间都能追溯，做不到的标"实时不可估"，转固定延迟回放）。
- R2-B2：69–70 行。不可估优先：第 k + 1 级的通过场数加不可估场数 ≥ 2 就写"不可估"，臂仍按 k 定；只有 k = 0 且 B-dir 的通过场数加不可估场数 < 2 时，才记有效负结果。
- R2-S1：45 行写明回执"固定为以下 13 个"字段；DECISIONS 的 R1-B1 行已从 12 改为 13。
- 另：9 行标题改为定稿；139 行存档引用；142–145 行"下一步"。总长 145/150 行。
需要你做的:
1. 核对上面的改动与用户裁决一致。从主线 1557145 拉出 exp/I0（工作区改动随分支带过去），在 exp/I0 上把 STAGE_PLAN、DECISIONS、HANDOFF 放进同一提交并推送。主线不动，阶段结束后按规则 merge --no-ff 合回。
2. 派给反重力 I0-0：写明定稿提交号、STAGE_PLAN §I0-0（31–45 行）的 6 项和停止条件、15 分钟预算、回执 output/i0/inventory/receipt.json（13 个字段），以及"只读、不下载、测试和封存年份只列文件名"。
3. 回执取回后在 exp/I0 上提交，核对 13 个字段齐全，并在「Codex → Claude」写明各项的"可估 / 不可估"，交 Claude 写代码。
需要用户决定: 无

## Codex → Claude
<!-- I0-0 回执核验完成，交 Claude 写代码 -->
轮次: R2/2 已结 | 阶段: I0-0 回执交接 | 分支: exp/I0 | 提交号: 本节与回执同一提交，父提交 f2f796e。
审查结论: output/i0/inventory/receipt.json 覆盖 6 项，17 条记录均含方案列举的 13 个字段，无缺项、多余字段或重复键。3 条跨封存记录的 source 原文为「不可估（跨封存年）」。
已直接修复: 无。
运行信息: 反重力记录定稿 f2f796e、服务器 CPU 约 2.5 分钟。Codex 在本地核回执结构及第 6 项两个脚本、一份协议的 SHA-256，三者均匹配定稿。原始数据哈希比对采用服务器回执。
关键数字: 六项各有 2 / 3 / 4 / 3 / 4 / 1 条记录。以下 K、P、HoT 依次指 Kelmarsh、Penmanshiel、Hill of Towie。

1. GFS 原件｜开发期可估，跨封存周期不可估。B2、B1 年度文件数合计分别为 7,307、4,373。回执所列 12 个纯开发样本哈希匹配，含 u10/v10，网格覆盖 41 台机位。2023-12-31 的 06/12/18 三个周期跨年，仅列名。
2. 机位表｜三场可估。K/P/HoT 分别有 6/14/21 台有效机组，坐标、转子直径和轮毂高度齐全。P 有 15 行空行，机组编号跳过 03，按实际 ID 对齐。
3. SCADA 方向｜三场 V1/V2 可估，跨封存表不可估。K/P 有风向和机舱位置。HoT 的 wtc_NacelPos_mean、wtc_YawPos_mean 贯穿开发期，wtc_ActualWindDirection_mean 自 2022-04 起有记录。HoT 的方向参考为 turbine north，指北偏差可随时间变化。
4. x50 本场通道｜三场可估。通道 2、3 是机舱位置 Ndir_sin、Ndir_cos。三场清单均显示独立风向计和偏航误差未进入 x50。
5. 告警｜三场实时均不可估。三场均为「终态单条」，无接收、创建或修改时间，只能在纯开发文件上按 L=1 h 做固定延迟回放。回执记 P 有 1 条、HoT 有 3 条结束时间达到或超过开发截止，相关文件按方案跨年边界处理。HoT 跨年 ShutdownDuration 包不可估。
6. X5 目标有效位｜可估。沿 run_wjb.dev_only → load_dev / dev_caches → gfs_blocks → run_x5.gfs_block 重建同延迟输入。h=1..4 对应 block[:, 20:24]，即 x50[:, -1, 40:44]。

需要 Claude 做的: 按 docs/STAGE_PLAN.md 和本回执编写 scripts/i0_probe.py（A/B/C）、configs/i0_protocol.json、tests/test_i0.py、scripts/launch_i0.sh。更新 Claude 节列出待审 diff，再交 Codex 审代码。
需要用户决定: 无。
