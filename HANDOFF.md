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

轮次: R1/2 | 阶段: peer-power-v4 | 分支: exp/peer-power-v4 | 提交号: 运行 25f99f9，承接 92f91d0
审查结论: 一轮正式拟合 36 次完成。相对第二轮的增量未过预定检验，相对 B_vec 的两主场联合门槛也未过。巡检已暂停并删除。
已直接修复: 无技术故障。保留第二轮全部特征，按顺风投影及排除自身的邻机风速中位数估计传播时间，加重叠分钟、功率差和风速差三列。
运行信息: 服务器 TimeDARTFirst_peer_25f99f9，timedart Python -B -u scripts/run_peer_power_v4.py，数据根 /home/XT/nuist/pythoncode/TimeDARTFirst，--base 为该根下 outputs/logs/peer_power_v4/25f99f9_r1。正式用时 10.23 分钟。
取回: output/peer_power_v4/25f99f9_r1/ 下 5 份 JSON 回执和 verification.json。正式 results.json SHA256 35431215c587f6d5aab34f9836093ba147387611d3b9c61bcabd99fb80865be8。
验证: Windows 30 项通过，3 项限 Linux。Linux 33 项与三场冒烟通过。第二轮 9 份输入矩阵复原成功。核过 36 模型和 6 数组哈希，按两份参照复算 V1/V2、逐种子、时效和 V2 配对区间。
关键数字: K/P/HoT 开发段 V2 MAE 130.245/169.894/182.011 kW。相对 B_vec 改善 0.430%/0.586%/0.762%。
第二轮减第四轮 MAE 为 −0.003/+0.324/+0.329 kW，95% 配对区间 [−0.360,0.336]/[−0.204,0.880]/[−0.007,0.668]，三个场都是两个种子改善。
相对第二轮第一小时误差增加 0.217/0.231/0.260 kW，第四小时降低 0.239/1.282/0.496 kW。有效窗口的加权重叠中位数 0.96/1.27/2.16 分钟。
V2 反复使用，仅为开发探索，HoT 仅描述。实际到达时间未实测，不能从远时效收益判断物理传播机制成立。
本轮范围: git diff 92f91d0 -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v4.json scripts/run_peer_power_v4.py tests/test_peer_power_v4.py output/peer_power_v4
需要 Claude 做的: 如用户要求，复核传播近似、时间边界和增量口径。
需要用户决定: 旧交接清单仍指向结算任务，范围及分支不符。保留在实验分支，合并前需对齐范围。等待用户通知。
