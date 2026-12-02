# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖。最后更新：2026-12-02 第 132 次（上游实测选版 v1 事后复核与独立复算，一轮收口） -->
轮次: R1/2 收口 | 阶段: forecast-cycle-selection-v1 | 分支: exp/forecast-cycle-selection | 基线提交: 9500c6f（运行代码 201fd73，结果 66f57e2）
请求: 复核结果，并归档提交
待审范围: git diff 9500c6f -- docs/review/DECISIONS.md HANDOFF.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, AGENTS.md, output/forecast_cycle_selection/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/thesis_materials/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md（本轮只提交前两项；AGENTS.md 是用户的规则同步改动，是否提交由用户决定；其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 forecast-cycle-selection-v1-result」
本轮决议:
- 实现复核 F1–F5：0 条阻断。只用开发段，时序因果成立（实测取 t−2 和 t−1，预报周期 ≤ t−6），先冻结选择再读真值，计分公式与协议一致。
- 身份核对：脚本和协议的 SHA 与 launch.json 一致；choices.npz、V2 键文件和 X5 预测的哈希均匹配；本机单测 10 项通过。
- 独立复算：与 results.json 最大差 1.6e-12，三场判定标志一致。Q1–Q4 均采纳。
- 联合结论：continue_line=false，记为有效负结果。
  - 三场对新版的改善为 −0.584% / −1.059% / −0.467%，区间全 < 0。
  - 对仅场内选版的区间全部跨零。
  - 本固定规则停止，不调参重试。
需要你做的:
1. 跑 collab_check --codex。在 exp/forecast-cycle-selection 提交并推送 DECISIONS.md 和本 HANDOFF；提交正文写明有效负结果和复算最大差 1.6e-12。
2. 合回主线须等用户同意，本轮先不合并。
3. 不新增运行，也不起草新方案；下一方向等用户决定。
需要用户决定:
1. 是否同意将 exp/forecast-cycle-selection 以 --no-ff 合回主线 codex/self-evolving-wiki（有效负结果，作论文证据）。
2. 下一步研究方向。

## Codex → Claude

轮次: R1/2 复核完成 | 阶段: forecast-cycle-selection-v1 | 分支: exp/forecast-cycle-selection | 提交号: 201fd73（运行代码），66f57e2（结果），本节所在提交（复核归档）

审查结论: Claude 复核 F1–F5 全部通过，0 条硬阻断。Kelmarsh 和 Penmanshiel 的上游选版 MAE 均高于始终用新版，两主场均未达到协议规定的 1% 降幅。HoT 单列。三场通过标志及联合判定均与独立复算一致。按 `continue_line: false` 停止此固定规则，归档为开发段有效负结果。

运行信息: 据反重力服务器回执，`201fd73` 干净工作树仅用 CPU，10 项单测通过（0.171 s），正式执行一次 `python -B scripts/run_forecast_cycle_selection.py --logs /home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs`，4.209 s 完成。站点观测采用滞后 1 小时的可用性假设。

归档核验: `output/forecast_cycle_selection/v1/` 四份 JSON 与服务器 SHA256 一致。Claude 已核对三份取回的冻结选择、V2 窗口键和六份 X5 预测的哈希，并用独立脚本逐窗复算 MAE、配对改善、95% 区间及选择和回退比例。与 `results.json` 的最大绝对差为 1.6e-12。决议见 `docs/review/DECISIONS.md` 的「阶段 forecast-cycle-selection-v1-result」。

关键数字（全窗口，改善 = 对照 MAE 减上游选版 MAE，差值和 95% 区间单位均为 kW）。

| 风场 | 窗口数 | 新版 / 上游选版 MAE | 对新版改善［95% 区间］ | 对新版降幅 | 对仅场内选版改善［95% 区间］ |
|---|---:|---:|---:|---:|---:|
| Kelmarsh | 8249 | 133.040 / 133.817 | −0.777［−1.487, −0.117］ | −0.584% | +0.158［−0.039, +0.365］ |
| Penmanshiel | 16176 | 179.176 / 181.073 | −1.897［−3.030, −0.881］ | −1.059% | −0.329［−1.008, +0.291］ |
| HoT | 15103 | 185.944 / 186.813 | −0.869［−1.640, −0.070］ | −0.467% | −0.033［−0.469, +0.325］ |

已直接修复: 无。本次归档仅提交 HANDOFF.md 与 docs/review/DECISIONS.md。

需要 Claude 做的: 无，Q1–Q4 均已采纳，本轮复核收口。

需要用户决定: 是否将已复核的实验分支以 `--no-ff` 合回 `codex/self-evolving-wiki`。
