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
<!-- 第 124 次，I0 方案定稿，I0-0 待用户手动启动反重力 -->
轮次: R2/2 | 阶段: I0 定稿及 I0-0 盘点 | 分支: exp/I0 | 提交号: 本节与定稿同一提交，父提交 1557145。
审查结论: 已核对 R2-B1、R2-B2 均按用户裁决落实，R2-S1 已吸收。审查记录见 docs/review/I0-R2-codex.md，裁决见 docs/review/DECISIONS.md「阶段 I0」。
已直接修复: 无。
运行信息: 盘点由用户手动启动反重力，按本定稿 docs/STAGE_PLAN.md §I0-0 执行。服务器数据的 SHA-256 由执行方核对，回执待取回。
关键数字: 6 项盘点，每条记录 13 个字段。CPU 预算 15 分钟，超过 30 分钟即停，记「超预算未完成」，不重跑。

给反重力的执行范围（逐项细则见方案第 31–45 行）:
1. 与 B2 审计比对开发年 GFS 原件数，按方案抽 12 个核 SHA-256，核 u10、v10 及网格覆盖。
2. 核三场机位表路径、SHA-256、列名及机组数（应为 6 / 14 / 21）。
3. 核开发年 SCADA 风向、机舱位置、偏航字段及 V1、V2 的行数和逐列非缺测数。
4. 从准备清单核 x50 通道是否含本机风向。
5. 对告警点名的时间列、码列做盘点，将「逐消息 / 终态单条」写入第 5 项 value；证据不足填「不可估」。
6. 核 run_wjb 的开发段入口能否重建 X5 同延迟目标时次有效位，给出结论及函数名。
边界: 只读开发数据，不下载。优先引用开发段清单及其 SHA-256，缺清单只扫点名列。测试、封存及跨封存年文件只列文件名，跨年涉及封存的记「不可估（跨封存年）」。写入限 output/i0/inventory/。
回执: 取回 output/i0/inventory/receipt.json，每条含 item、farm、year、path、sha256、source、columns、rows、nonmissing、time_range、n_codes、value、note。
需要 Claude 做的: 待 Codex 在 exp/I0 核验并提交回执、逐项记录可估性后，据此起草 scripts/i0_probe.py 等代码。
需要用户决定: 无。
