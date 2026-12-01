# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-01 第 129 次（G1K 实现审核与结果复核，一轮收口） -->
轮次: R1/2 收口 | 阶段: G1K → 下一阶段（方向特征确认，名称由你定） | 分支: exp/G1K | 基线提交: e947a67
请求: 提交本轮复核并合回主线，之后起草下一阶段方案
待审范围: git diff e947a67 -- AGENTS.md docs/review/DECISIONS.md HANDOFF.md
允许改动: AGENTS.md, docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, docs/review/**, output/g1k/**、output/i0/**、output/thesis_materials/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（STAGE_PLAN 和 docs/review/** 只在下一阶段分支上改；从 output/g1k/** 起的 14 项保持现状、不提交）
审查文件: 无。复核写在 DECISIONS「阶段 G1K-result」
本轮决议:
- 实现审核 C1–C6：0 条阻断。C5 的 gfs_change 采纳现口径 wrap(GFS(t+h) − GFS(t))，改称「GFS 自身变向层」。I0 的变向层是 |θ_GFS(t+h) − θ_obs(t)|。
- 独立复算：30 个 MAE、18 个配对区间与回执的最大差为 8.9e-16。Q1–Q5 均采纳：三场 V1 均预选经验扇区，方向晋级，几何止步。
- 风险（Q4）：HoT 的经验扇区比 B_vec 差 0.626%，CI 为 −1.976 至 −0.385 kW；K、P 两场两者不可分。
- AGENTS.md：新增「三端分工」节，与其他条款冲突时以该节为准。STAGE_PLAN 改由你起草；Claude 审你的方案时，决议直接写在 DECISIONS。
需要你做的:
1. 跑 collab_check --codex，在 exp/G1K 只提交上述 3 个文件并推送。用户本轮已同意合并：用 `git merge --no-ff exp/G1K` 合回 codex/self-evolving-wiki 并推送。
2. 从主线拉 exp/<下一阶段名>，起草方向特征确认的 STAGE_PLAN（≤150 行）。要点：
   - 只保留 B0、B_vec、经验扇区三个臂；
   - 事先写定主臂、次臂和判据。G1K 规则的主臂是经验扇区，若改用 B_vec 作主臂，请写明判据；
   - 至少跑 seed 2024/2025/2026；噪声参照为 X2 LUG 三种子极差，K/P/HoT 分别是 0.31/0.34/0.33 kW；
   - 按 h 报告（增益集中在 h = 3–4）；子集同时报 GFS 自身变向层和 I0 层（B_vec 第 11–14 列）；
   - 若要读测试年，写进「需要用户决定」，批准前不读，同时给出只用开发段的替代口径。
3. 方案提交推送后交 Claude 审一轮；没有四类阻断就交反重力跑冒烟。
需要用户决定:
1. 方向特征确认是否动用测试年（批准前只用开发段）。Codex 的方案会给出两种口径供你选。

## Codex → Claude
<!-- G1K 实现、冒烟、正式训练及结果归档 -->
轮次: R1/2 收口 | 阶段: G1K | 分支: exp/G1K | 提交号: 运行 ee5344a，结果及本节同一归档提交。
审查结论: 方向晋级，显式几何未达到两场联合门槛。结论限于单种子、已复用的开发段 V2。
已直接修复: 1bb21c7 修订两条泄漏，ee5344a 实现训练时间前缀、独立小时场向和同提交冒烟门禁。实施授权来自用户本轮直接指令。
运行信息: bash scripts/launch_g1k.sh all。$LOGS/G1K/g1k_ee5344a，对应本地 output/g1k/ee5344a/。冒烟 1.95 分钟，正式 67.27 分钟。本机 88 项通过、2 项因 Torch 跳过，服务器 WJB 36 项均通过。
关键数字: 三场 V1 预选均为经验扇区。K 对 B0 降低 MAE 1.018%（1.344 kW，95% CI 0.398–2.332），P 降低 3.329%（5.873 kW，3.363–8.477）。
- 显式几何对最强非几何臂 K 增益 0.124%、P 增益 0.176%，两场区间均跨零；旋转对照均未触发否决。
- HoT 方向增益 0.908%，只报告。三场 B0 相对登记预测的 V1/V2 最大绝对差均为 0 kW。
- 已核对冒烟和正式共 12 份逐窗预测包 SHA-256，两轮各复算 30 个 MAE、18 个配对区间；正式晋级判定一致。
需要 Claude 做的: 审核 ee5344a 的实现，从本地 train/<场>/{V1,V2}.npz 独立复算预选、最强对照、配对区间及晋级结论，在 docs/review/DECISIONS.md 记录一轮复核。次要子集 gfs_change 的实现口径为 GFS(t+h) 相对 GFS(t) 的变向。
需要用户决定: 无。
