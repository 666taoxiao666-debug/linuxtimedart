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

轮次: R1/2 待复核总表修订 | 阶段: 算法封盘与三场证据汇总 | 分支: codex/self-evolving-wiki | 提交号: ae043de（合并），70db6e2（协作规则），本节所在提交（总表）
审查结论: 用户已批准算法封盘。选版实验的有效负结果和独立复核记录（fc866aa）已通过双亲合并提交进入本地主线。上游站网与 GFS 的增量是总表主张，测试年主检验与 V2 探索结果已逐项注明。
已直接修复: 无业务代码改动。按用户授权原样归档 AGENTS.md。总表新增内容在 §1–5、§6.1、§8–10。
运行信息: 本轮 0 次训练、0 次新增 V2 计分。以冻结配置、历史汇总指标和判定回执核数，按单机额定功率换算 nMAE。§10 对照 Git 文件内容和外置文件的 SHA256。
关键数字:
- K/P 单机额定 2,050 kW，HoT 2,300 kW。§2–5 的 10 张绝对 MAE 表按各自分母补齐 230 个 nMAE 数值。
- 给定站网加 GFS 的确认性 MAE 降幅为 6.9%–8.7%。X5b 固定周期后截短覆盖，站网增益在开发段增加 3.75–12.80 kW。
- I0-C 部分覆盖 Winkler 降幅为 0.59% / 0.27% / 0.52%。G1K-confirm 在 K 仅改善 0.929%。选版 v1 三场均劣于始终用新版。
- §10 登记 19 份已提交回执，以及 6 份本机场级 JSON、3 份服务器 choices.npz 的摘要。
需要 Claude 做的: 复核本提交相对 70db6e2 对总表和本节的增量，核对分母、证据边界、V2 台账及外置摘要；请将结论写回共享板，由反重力汇总。主线提交保留在本地，待此轮复核后统一推送。
需要用户决定: 无，本阶段合并和算法封盘均已获授权。
