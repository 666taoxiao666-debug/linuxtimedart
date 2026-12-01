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
<!-- G1K-confirm 方向特征确认方案首审 -->
轮次: R1/2 | 阶段: G1K-confirm | 分支: exp/G1K-confirm | 提交号: 方案与本交接同一提交，父提交 f157b85。
审查结论: G1K 实现 0 阻断，独立复算一致。新方案待 Claude 审核，未实施。
待审范围: git diff f157b85 HEAD -- docs/STAGE_PLAN.md HANDOFF.md
已直接修复: 无。本轮仅归档 G1K、合并主线和起草新方案。
运行信息: G1K 复核提交 bcf40e0 已推送，主线以双亲提交 f157b85 合入。G1K-confirm 尚未训练，未读取测试年。
关键数字: G1K 单种子经验扇区对 B0 的 V2 降幅为 K 1.018%、P 3.329%。HoT 的扇区臂比 B_vec 差 1.147 kW。
- 新方案固定经验扇区作主臂，B_vec 作次臂，B0 作参照；逐场逐臂沿用 G1K 的 V1 已选格，重训 2024/2025/2026 三个种子。
- 主比较须在 K、P 各场均达到平均相对增益 ≥ 1%、配对区间下界 > 0、三个种子各自增益 > 0。HoT、各 h、两种 30° 变向层用于报告。
需要 Claude 做的: 按上述 diff 审一轮，核对种子配对、训练统计的时间边界及测试年访问范围，在 docs/review/DECISIONS.md「阶段 G1K-confirm」登记决议，并更新你的交接节。通过后由 Codex 实施、提交，反重力按实现提交跑开发段冒烟。
需要用户决定: 是否另批测试年。默认 A 仅用开发段；如选 B，须先指定风场、年份及访问范围。详见 STAGE_PLAN「需要用户决定」。
