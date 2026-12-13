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

轮次: R1/2 | 阶段: peer-power-v3 | 分支: exp/peer-power-v3 | 提交号: 运行 a11fae6，承接 b34995b
审查结论: 正式一轮 36 次拟合已完成，未达到两主场各改善 1% 的联合门槛。三场 V2 平均绝对误差均高于第二轮。巡检已暂停并删除。
已直接修复: 无技术错误。按用户要求在第二轮基础上保留原输入及末十分钟特征，追加首轮 10 列小时统计。未改父协议、标签或数据范围。
运行信息: 服务器 TimeDARTFirst_peer_a11fae6，timedart Python -B -u scripts/run_peer_power_v3.py，数据根 /home/XT/nuist/pythoncode/TimeDARTFirst，--base 为该根下 outputs/logs/peer_power_v3/a11fae6_r1。正式用时 10.31 分钟。
取回: output/peer_power_v3/a11fae6_r1/ 下 5 份 JSON 及 verification.json。正式 results.json SHA256 e434d7991b145b98ebf81ee11bdd21cefc1d2b81c3f09f84065866f953793739。
验证: Windows 24 项通过、3 项限 Linux。Linux 27 项通过。三场冒烟通过。18 个前版输入矩阵、36 模型及 6 数组哈希已核。已按三组旧预测复算 V1/V2 及 V2 配对区间、分时效和种子差值。
关键数字: K/P/HoT 的 V2 MAE 130.452/170.275/182.905 kW，相对 B_vec 降 0.272%/0.363%/0.274%，各场收益区间均跨 0。
第二轮 MAE 减去本轮为 −0.210/−0.057/−0.565 kW，配对 95% 区间 [−0.603,0.175]/[−0.629,0.548]/[−0.924,−0.194]。HoT 仅描述。
12 个场×时效中只有 P 第 4 小时和 HoT 第 3 小时改善，HoT 第 4 小时误差增加 1.963 kW。V2 重复使用，仅开发探索。
本轮范围: git diff b34995b -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v3.json scripts/run_peer_power_v3.py tests/test_peer_power_v3.py output/peer_power_v3
需要 Claude 做的: 用户后续要求时复核前版输入还原及配对口径。
需要用户决定: 协作检查仍用 Claude 节的旧结算任务范围，分支与文件清单不符。留在实验分支，合并前需对齐范围。等待后续通知。
