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

轮次: R1/2 | 阶段: peer-power-v6 | 分支: exp/peer-power-v6 | 提交号: 运行 d2f0780，承接 7b8865a
审查结论: 用户指定正式一次，已完成并暂停、删除本轮巡检。动态较等权和固定的联合判据未过，显式传播优选与原 B_vec 联合门槛也未过。保留第五轮作开发参考。
已直接修复: 无。沿用冻结预测，无新树拟合。各场、种子、时效按历史功率段、分歧大小与方向校准，九组等成本组合一致处理。
运行信息: timedart Python -B -u scripts/run_peer_power_v6.py，服务器 TimeDARTFirst_peer_d2f0780，数据根 /home/XT/nuist/pythoncode/TimeDARTFirst，--base 为根下 outputs/logs/peer_power_v6/d2f0780_r1，正式约 9.1 秒，PID 1446559 已退出。
验证: 本地 45 项通过、3 项限 Linux，服务器 48 项全过。复核 24 个历史文件、9 张权重表、9 组预测、两次冻结 SHA、三场 27 项比较与配对区间。output/peer_power_v6/d2f0780_r1/ 仅回执与 verification.json。
正式 results.json SHA256 fecf62fb09dee938cc2e7e1775bccc1daa71217f6b92d9f3ec8374cef945ad4f。V1 最晚校准标签早于 V2 首报 386/2/1 小时，HoT 边界 7 行仅从校准排除，V2 全部 8249/16176/15103 行保留。父模型 HoT 早停末标签与首报同刻。
关键数字: K/P/HoT 开发段 MAE 129.547/169.418/181.498 kW，RMSE 199.745/265.307/311.208，R² 0.87689/0.83565/0.84651。相对 B_vec 降 0.963%/0.864%/1.042%。
较第五轮等权减少 0.045 [0.033,0.057] / 0.005 [−0.036,0.049] / 0.081 [0.049,0.115] kW。P 有一个种子为负。较固定权重减少 0.045/0.005/0.081 kW。
较动态双种子减少 −0.024/0.179/0.133 kW，较动态距离减少 0.060/−0.041/0.215 kW，K、P 区间都跨零。HoT 仅描述。
不触碰封存与测试年份。V1 参与父模型早停，V2 多轮复用，结论仅作探索。未合并、未写论文、未开启后续轮次。
本轮范围: git diff 7b8865a -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v6.json scripts/run_peer_power_v6.py tests/test_peer_power_v6.py output/peer_power_v6
需要 Claude 做的: 用户要求时复核 V1 校准边界及公平对照。
需要用户决定: 协作检查仍引用旧结算任务，范围不符、分支警告。单列本轮文件核对，保留实验分支，待合并前对齐。
