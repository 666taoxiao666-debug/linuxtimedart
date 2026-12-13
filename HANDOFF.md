# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 按用户 2026-12-09 续办指令由 Codex 对齐字段。历史允许范围保留供门禁核对。 -->
轮次: R1/2 | 阶段: elexon-market-voi-v1 | 分支: codex/self-evolving-wiki | 基线提交: cbe6998
请求: 按用户批准将七组 Elexon 结算证据并入主线，核对原件与阶段回归，更新总台账。
待审范围: git diff cbe6998 -- HANDOFF.md docs/review/DECISIONS.md output/thesis_materials/延迟失盖与决策价值_Step0至5证据收口_20261208.md
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py, configs/latency_voi_step4_protocol.json, scripts/run_latency_voi_step4.py, scripts/latency_voi_step4_lib.py, tests/test_latency_voi_step4.py, configs/latency_voi_step4b*.json, scripts/run_latency_voi_step4b*.py, scripts/latency_voi_step4b*.py, tests/test_latency_voi_step4b*.py, configs/latency_voi_step5*.json, scripts/run_latency_voi_step5*.py, scripts/latency_voi_step5*.py, tests/test_latency_voi_step5*.py, configs/latency_voi_step2c_protocol.json, scripts/run_latency_voi_step2c.py, scripts/latency_voi_step2c_lib.py, tests/test_latency_voi_step2c.py, configs/elexon_market_voi_v1_protocol.json, scripts/*elexon_market_voi*.py, tests/test_elexon_market_voi_v1.py, output/elexon_market_voi_v1/**
审查文件: 冻结方案见 docs/STAGE_PLAN.md，协议提交 533e37a。
本轮决议: 用户已批准合并，实验归档 6d28fd3。
需要你做的: 主线校验后同步远端。
需要用户决定: 无。

## Codex → Claude

轮次: R1/2 | 阶段: peer-power-v2 | 分支: exp/peer-power-v2 | 提交号: 运行 f493ab5，承接 57fa8e7
审查结论: 三场冒烟及 36 次正式拟合正常结束，开发段探索性改善，未达到两主场各降 1% 的联合门槛。已关闭并删除巡检。未合主线，等待用户通知。
已直接修复: 无技术故障。等维替换邻机小时特征为末十分钟功率、风速及上风侧差值，保留首轮和 B_vec。
运行信息: 服务器 TimeDARTFirst_peer_f493ab5 下 timedart Python -B -u scripts/run_peer_power_v2.py，数据根 /home/XT/nuist/pythoncode/TimeDARTFirst，--base 为该根下 outputs/logs/peer_power_v2/f493ab5_r1。耗时 10.02 分钟。
取回: output/peer_power_v2/f493ab5_r1/ 包含 JSON 回执及 verification.json。结果 SHA256 8f56fb0a82f10ff695c3c2bb75c57fa2edbf7e6d5930a7468824d10a9b0a3d62。
验证: Windows 20 项通过、3 项需 Linux。Linux 23 项全过。核对 36 模型及 6 数组 SHA，按保存预测复算 V1/V2，V2 双对照收益、区间、逐种子判定与回执一致。
关键数字: K/P/HoT 依次，V2 MAE 130.241/170.218/182.340 kW。较原风向版降 0.432%/0.396%/0.583%，9 个场×种子均为正。
配对收益区间 kW [0.125,1.044]/[−0.032,1.544]/[0.511,1.636]。HoT 仅描述。较首轮再降 0.316/0.640/1.711 kW。
第 1 小时相对风向版改善 0.921/2.468/2.216 kW，第 4 小时 P 恶化 0.960 kW。V2 重复使用，不是独立验证。
本轮范围: git diff 57fa8e7 -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v2.json scripts/run_peer_power_v2.py tests/test_peer_power_v2.py output/peer_power_v2
需要 Claude 做的: 如用户另行要求，复核时间戳、同批机组取数及分时效口径。
需要用户决定: collab_check 仍按上方旧结算任务判文件范围及分支不符。保留独立分支，合并前需对齐范围并复核。
