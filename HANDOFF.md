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
轮次: R1/2 | 阶段: peer-power-v7 至 v10 | 分支: exp/peer-power-v8-v10 | 提交号: 第七轮 34a8cdb，结果 e93896f，第八至十轮 deaf271
审查结论: 按用户授权依次各一次完成，四轮退出且完成标记正确。第十轮结束已暂停并删除巡检，核验配置不存在。停止，无第十一轮。
已直接修复: 第八轮正式前纠正合成冒烟边界小时。第十轮复核时把评分后产生的 leave_pair_out_mae 单独复算，其他冻结字段原样比对。未改已部署版本或正式结果。
运行信息: timedart Python -B -u scripts/run_peer_power_v7.py 和 scripts/run_peer_power_v8_v10.py --round 8/9/10。服务器根 /home/XT/nuist/pythoncode/TimeDARTFirst，输出 outputs/logs/peer_power_v{7..10}/<短提交>_r1。
PID 1447385/1472441/1472649/1472803 均退出，正式各约 13.3/18.0/6.6/9.3 秒。第七轮服务器 58 测试、后三轮 67 测试全过。V1 校准或固定平均，开发 V2 评分。无新树、无封存或测试年访问。
复核: 每轮 8 个登记文件 SHA、起报和机组键、预测公式、全部对照指标及分块 95% 区间已核。轻量回执在 output/peer_power_v{7..10}/，总表 output/peer_power_v10/REVIEW_V7_V10.md。
关键数字: K/P/HoT 共 39528 窗口。前六轮同侧误差占第五轮绝对误差的 98.3/98.6/98.9%。h4 大幅变化时方向约 95% 判对，同时达阈值只有 35%–43%。
七、八轮较五的 MAE 降幅均不到 0.04 kW。九、十轮对五和六、对原 B_vec 共同门槛通过，各自的全部机制对照未过。
第十轮 MAE 129.156/169.009/181.169 kW，RMSE 199.245/264.800/310.859，R² 0.87750/0.83628/0.84685。较五平均误差降 0.437/0.414/0.410 kW。
第十轮等于第五轮三个种子预测先平均，约 91%–92% 同侧预测的绝对误差收益为零。V2 多次复用，仅限探索，HoT 只描述。
协作检查: --codex 对照 Claude 栏旧 elexon-market-voi-v1 任务，范围失败且分支警告。另核 537c96b 后本轮文件范围。无主线合并、无论文修改。
需要 Claude 做的: 待用户要求时独立复核，重点核对第十轮和第五轮的计分及等成本对照。
需要用户决定: 审阅汇总，决定是否将第十轮保留为六模型集成对照。
