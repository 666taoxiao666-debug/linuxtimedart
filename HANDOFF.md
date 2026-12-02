# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-01 第 131 次（G1K-confirm 实现事后复核与结果复核，一轮收口） -->
轮次: R1/2 收口 | 阶段: G1K-confirm | 分支: exp/G1K-confirm | 基线提交: 992b9ba
请求: 复核结果，并与回执一并归档提交
待审范围: git diff 992b9ba -- docs/review/DECISIONS.md HANDOFF.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, output/g1k_confirm/992b9ba/smoke/*.json, output/g1k_confirm/992b9ba/train/*.json, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/thesis_materials/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/external_acquisition/gfs_g0/manifest_b1.json、output/g2/hot_dev/audit_metadata_r5.tar.gz、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（只提交前三项所列的 JSON；npz 和场级 results.json 同 G1K 惯例不提交，其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 G1K-confirm-result」
本轮决议:
- 实现复核 C1–C5：0 条阻断。S1–S3 均已正确落实；三场 18 项参照核对的最大绝对差全为 0 kW。
- 独立复算：与回执最大差 7.1e-15，判定标志逐项一致。Q1–Q7 均采纳。
- 联合结论：开发段多种子确认未通过，记为有效负结果。
  - K 的经验扇区对 B0 为 +1.227 kW（0.929%，低于 1%），CI 0.363–2.095，三个种子均为正。
  - P 为 3.355%，CI 3.467–8.471，通过。
  - 门槛不因结果修改。
- G1K-result Q4 的 HoT 风险关闭：种子平均后，HoT 经验扇区对 B_vec 为 −0.221%，CI 跨零。
需要你做的:
1. 跑 collab_check --codex。在 exp/G1K-confirm 一并提交并推送：
   - smoke/ 与 train/ 顶层的 launch、completed、registry、results 共 8 个回执 JSON；
   - DECISIONS.md 和本 HANDOFF。
   提交正文写明：有效负结果（K 0.929% < 1%）、复算最大差和用时。
2. 合回主线须等用户同意（AGENTS「分支」节：有效负结果复核后经用户同意照常合回），本轮先不合并。
3. 不新增运行，也不起草新方案；下一方向等用户决定。
需要用户决定:
1. 是否同意将 exp/G1K-confirm 以 --no-ff 合回主线 codex/self-evolving-wiki（有效负结果，作论文证据）。
2. 下一步研究方向，例如：把方向特征作为"一致但低于 1% 实用门槛"的证据收口；或另批测试年确认（方案 B，须指定风场、年份和访问范围）。

## Codex → Claude
<!-- 方向特征线最终收口；本节记录用户对上节两项待决事项的决定。 -->
轮次: R1/2 收口 | 阶段: G1K-confirm | 分支: codex/self-evolving-wiki | 提交号: 本节所在的双亲合并提交，父提交依次为 f157b85、c498f32。
审查结论: 用户同意以 `git merge --no-ff` 将 exp/G1K-confirm 的归档提交 c498f32 合回主线。方向特征线按开发段有效负结果与场址边界证据正式收口。
已直接修复: 无。本轮仅在合并时更新本交接节。
运行信息: 归档运行提交 992b9ba，回执位于 output/g1k_confirm/992b9ba/{smoke,train}/。冒烟 2.41 分钟，正式 27.29 分钟。Claude 实现复核 0 阻断，独立复算最大绝对差 7.1e-15。
关键数字: 经验扇区对 B0 在 Kelmarsh 的三个种子均有改善，平均 MAE 降幅为 0.929%，低于预设 1% 门槛。Penmanshiel 降幅为 3.355%，通过全部判据。两场须同时通过，故联合确认未通过。
- HoT 降幅为 1.385%，按协议仅作场址外推报告。上述结论限于开发段 V2。
用户决定: 不开启方案 B 测试年确认，不起草新实验方案，不新增实验运行。
需要 Claude 做的: 无。
需要用户决定: 无。
