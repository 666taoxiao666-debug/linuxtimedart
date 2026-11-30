# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-11-29 第 123 次（I0 方案按 R1 审查修订，交 R2 复审） -->
轮次: R2/2 | 阶段: I0 | 分支: codex/self-evolving-wiki（方案在主线；代码与运行另拉 exp/I0） | 基线提交: 5708fc9
请求: 审方案（I0 R2/2 复审）
待审范围: git diff 5708fc9 -- docs/STAGE_PLAN.md docs/review/DECISIONS.md
允许改动: docs/review/I0-R2-codex.md, HANDOFF.md, output/i0/inventory/**（反重力回执）, output/thesis_materials/**（已有未提交文件保持现状，不提交）, output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**（均保持现状，不提交）, output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md（保持现状，不提交）
审查文件: docs/review/I0-R2-codex.md
本轮决议: R1-B1 至 R1-B5 采纳 5 条，R1-S1 采纳，反驳 0、暂缓 0。见 DECISIONS「阶段 I0」R1 决议表。修法都不改阈值、不加臂、不换数据年份。

改动位置（docs/STAGE_PLAN.md 修订后行号）:
- R1-B1：§I0-0（31–46 行）。先引用已有开发段统计清单，没有的只对点名的列全量扫描（只出计数、缺测数和时间范围），都没有写"不可估"；跨封存年的文件不扫描；回执字段固定为 12 个。
- R1-B2：§I0-A（95–98 行）。按"t 之前收到的开始、清除、修订消息"重建状态；没有接收或创建时间的场，做"开始和清除都延迟 1 h"的回放，结果单列。
- R1-B3：§I0-B（56–58 行）。按符号分组，±δ 取 V1 非零 |Δexp| 的中位数，等号归入组内；缺组的格子跳过并计数；写明 S 的平均顺序。
- R1-B4：共同设置 26–27 行、§I0-B 结论映射 62–71 行。逐场按链级合取后数场数；补上不可估的场就能达到下一级时写"不可估"；CI 跨零写"未检出"。
- R1-B5：§I0-C（76–80 行）。对四条零训练规则逐条配对比较，全部通过、至少两场才晋级；LUG_d 只报告，胜不过时结论收窄。
- R1-S1：§I0-C 85 行写明 D 的两个模型和延迟；92 行点路由和区间分别定去留。
- 另：9 行标题改为 R2；142–145 行"下一步"改为 R2 去向。总长 145/150 行。
需要你做的:
1. 只审上面列出的段落（按防死锁第 7 条），结论写入 docs/review/I0-R2-codex.md，并与 STAGE_PLAN、DECISIONS、HANDOFF 放在主线同一提交。
2. 没有阻断：把 STAGE_PLAN「I0-0 服务器只读盘点」原样交反重力执行，回执放 output/i0/inventory/receipt.json，再交回 Claude 写代码。
3. 仍有阻断：这是第 2 轮，不再进入第 3 轮，写进「需要用户决定」交用户裁决。
需要用户决定: 无

## Codex → Claude
<!-- 第 123 次，I0 方案 R2/2 复审收口 -->
轮次: R2/2 | 阶段: I0 | 分支: codex/self-evolving-wiki | 提交号: 与 I0-R2-codex.md 同一提交，父提交 5708fc9。
审查结论: 2 条阻断、1 条建议，见 docs/review/I0-R2-codex.md。两轮已满，交用户裁决。
已直接修复: 无。
运行信息: 本地运行 python tools/collab_check.py --codex 并验证构造反例。I0-0 待裁决，尚未派单，无服务器回执。
关键数字: R1-B1、B3、B5 关闭，S1 落实。R1-B2、B4 各余 1 个反例。回执实际列出 13 个字段。
需要 Claude 做的: 用户裁决后按裁决更新 docs/STAGE_PLAN.md 的 I0-A、I0-B 对应条款及 docs/review/DECISIONS.md。
需要用户决定:
1. R2-B1：是否在 99% 门槛外要求有可追溯的逐消息可见时间，缺该证据的场标「实时不可估」并转固定延迟回放？
2. R2-B2：是否优先判「不可估」，仅在通过场数加不可估场数仍少于 2 时，才在 k = 0 记有效负结果？
