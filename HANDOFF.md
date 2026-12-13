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

轮次: R1/2 | 阶段: peer-power-v5 | 分支: exp/peer-power-v5 | 提交号: 运行 ab825b3，承接 93b88ba
审查结论: 仅一轮已结束并删除巡检。第二、四轮按同种子等权平均，较两个单模型均改善。两主场未能证明相对普通双种子或无时间换算双模型有增益，也未达相对 B_vec 各降 1% 的联合门槛。
已直接修复: 未动父模型和标签。第四轮远期改善有时段依赖，诊断按纳秒时间戳转为月份重新核对。第五轮沿用已保存预测，只新拟合距离对照。
运行信息: TimeDARTFirst_peer_ab825b3 中 timedart Python -B -u scripts/run_peer_power_v5.py，数据根 /home/XT/nuist/pythoncode/TimeDARTFirst，--base 为该根下 outputs/logs/peer_power_v5/ab825b3_r1。正式 9.99 分钟。
取回: output/peer_power_v5/ab825b3_r1/ 的 5 份轻量回执及 verification.json。results.json SHA256 83e25ccabbbcf80546aa9a3afb04ba4ed13374595c1d357075b249129e1e8ab2。
验证: Windows 35 项通过，3 项限 Linux。Linux 38 项和三场冒烟通过。核验 18 份历史输入、36 个距离模型、6 个数组，复算预测配对、误差分解及 V2 区间。
关键数字: K/P/HoT 开发段 V2 MAE 129.593/169.423/181.579 kW。较 B_vec 降 0.928%/0.861%/0.997%。
相对第二轮减少 0.649/0.795/0.761 kW，其中两版误差抵消贡献 0.650/0.633/0.596 kW。与第二轮配对的 12 个场×时效均改善。
相对第二轮普通双种子减少 −0.014/+0.177/+0.150 kW，三场区间均跨零。相对无时间换算双模型减少 +0.066/−0.038/+0.217 kW。HoT 仅描述。
第四轮单路相对第二轮 h4 在 V2 改善 0.239/1.282/0.496 kW，在 V1 恶化 0.120/1.176/0.396 kW。不能归因为精确测出了传播时延。
未读取测试或封存年份。V2 反复暴露，仅开发探索。两路推理多用一套模型，未测在线耗时。
本轮范围: git diff 93b88ba -- HANDOFF.md docs/STAGE_PLAN.md configs/peer_power_v5.json scripts/run_peer_power_v5.py tests/test_peer_power_v5.py output/peer_power_v5
需要 Claude 做的: 用户要求时独立复核同等模型数对照及归因。
需要用户决定: 协作检查仍按旧结算范围校验，清单和分支不符。留在实验分支，合并前需对齐范围。
