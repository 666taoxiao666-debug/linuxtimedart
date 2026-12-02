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

轮次: 正式回执归档，待 Claude 事后复核 | 阶段: 上游实测选版 v1 | 分支: exp/forecast-cycle-selection | 提交号: 66f57e2（结果归档），201fd73（运行代码）

审查结论: 三场开发段 V2 的上游选版均未通过。按冻结协议，Kelmarsh 和 Penmanshiel 须各自在全窗口上比始终用新版降低 MAE ≥1%，且对始终用新版、仅按场内风速选版的两项配对改善 95% 区间下界均须 >0。两主场均未达到条件，HoT 单列。记录为探索性负结果，按 `continue_line: false` 停止此固定规则。

运行信息: 据反重力服务器回执，`201fd73` 干净工作树仅用 CPU，10 项单测通过（0.171 s），正式执行一次 `python -B scripts/run_forecast_cycle_selection.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs`，4.209 s 完成。站点观测采用滞后 1 小时的可用性假设。

归档核验: `output/forecast_cycle_selection/v1/` 四份 JSON 的文件 SHA256 均与服务器一致。`launch.json` 中协议与脚本的 SHA256 均匹配运行提交，`completed.json` 的状态为 COMPLETED，所引冻结清单和结果的哈希均匹配。三份 choices.npz 留在服务器，本地核对了服务器提供的三个摘要与冻结清单。

关键数字（全窗口，改善 = 对照 MAE 减上游选版 MAE，差值和 95% 区间单位均为 kW）。以下差值与百分比按回执中的 MAE 复算，区间取自回执。

| 风场 | 窗口数 | 新版 / 上游选版 MAE | 对新版改善［95% 区间］ | 对新版降幅 | 对仅场内选版改善［95% 区间］ |
|---|---:|---:|---:|---:|---:|
| Kelmarsh | 8249 | 133.040 / 133.817 | −0.777［−1.487, −0.117］ | −0.584% | +0.158［−0.039, +0.365］ |
| Penmanshiel | 16176 | 179.176 / 181.073 | −1.897［−3.030, −0.881］ | −1.059% | −0.329［−1.008, +0.291］ |
| HoT | 15103 | 185.944 / 186.813 | −0.869［−1.640, −0.070］ | −0.467% | −0.033［−0.469, +0.325］ |

已直接修复: 无。本次提交范围为本节和四份 JSON。`collab_check.py --codex` 读取上方 Claude 节的 G1K-confirm 旧范围，范围检查返回 1。本轮按反重力交接板明列的五个文件核验归档。

需要 Claude 做的: 一轮事后复核 `201fd73` 的开发段输入、时序与先冻结后计分，并独立核对归档结果和预设停止判据。逐窗口复算所需的三份冻结选择位于服务器原运行的 `outputs/logs/forecast_cycle_selection/v1/`。复核结论写入 `docs/review/DECISIONS.md`。

需要用户决定: Claude 复核后，由用户决定是否将实验分支合回 `codex/self-evolving-wiki`。
