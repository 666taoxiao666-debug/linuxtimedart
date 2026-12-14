# 第四版　分别学习修正方向的收益与修正过量的代价

## 阶段名

exp/paired-gain-v4 从主线 c2ad81e 开始，沿用第三版训练提交 1946f0b 的哈希锁定清单及 14ad121 中的原程序。用户指定 Codex 独立设计、运行及复算。小样只验程序。

## 目标

V1 的 HoT 在预报减风且第二版正向修正时比 LUG 多错 2.37 kW，Kelmarsh 同类组合仍略有收益。区分方向错、过量和恰好无需修正。检验历史数据能否识别应该反向的情况，保留第三版按有效起报数收缩的机制。

## 假设与判定标准

- 主候选 split。先检查相对第二版 direct 的增量和相对第三版 joint 的增量。替换须在相同至少两场同时胜过 LUG、direct、solo、joint、同 B3 再拟合残差的 tree。每项均要求 V2 的 7 日块差值区间下界大于零。
- 反向机制须同两场同时胜过 veto 和 positive。分别检验对 signed3、shared、no_sign、no_weather、naive 的独立贡献，各须同一比较至少两场下界大于零。整套创新须同两场同时胜过全部对照。未过即停相应主张，分层不替代总体门槛。
- 主指标为对照 MAE 减候选 MAE，单位 kW。机组窗口等权，五档延迟和四时距等权。按起报同步抽取机组、延迟、时距。7 个连续 UTC 日循环块含空日，8 个有效起报循环块复核，2000 次，种子 2024，至少 1950 次有效。点态 95% 区间。
- V1 探查，V2 已多次用于开发。对 GFS 减风、稳定、增风、不可算四组，按第二版修正正负再拆分。另报上风向站变化、时距、原方向错误率、损失分解、反向及撤销样本、误改成本和获益。预测锁定后按同机同段可匹配的实测风速分层，仅作事后解释。
- 清单、开发键、标签成熟、旧预测复现或损失恒等式不一致时停止核查。参数固定，单次 V2 运行即收口。

## 实验配置表

| 内容 | 设置 |
| --- | --- |
| 数据 | 只读 Step 1 和第三版 B3/V1/V2 归档。原 LUG 为 B，第二版修正 c，真实残差 e=y−B。B1+B2 训练已锁定，使用 V1 前已成熟的 B3 拟合每场新权重。 |
| 双向风险 | 预测 B+w c。幅度 a 取 0 到 2 步长 0.125。对每个 a，方向收益 U=sign(e c) min(a abs(c),abs(e))，越界代价 C=max(a abs(c)−abs(e),0)。同向和反向的净收益分别为 U−C 与 −U−C。分别汇总每项除以组内 abs(c) 总量。 |
| 分层 | 全局先验 U=0.2a，C=0.1a²。每级本组占 n/(n+128)，n 为按起报汇总绝对校正量的有效数 (Σaᵢ)²/Σaᵢ²。零量回退。方向路径按 GFS 组×修正正负，再取与时距、上风向站、负荷分别交叉的三个子组曲线均值。代价路径按时距×绝对校正幅度档，再交叉负荷。最后在全部条件联合格上各自收缩再选最大净收益。同分优先保留接近 +1 的权重。 |
| 分档 | GFS 同周期目标减当前 ±1 m/s，上风向站三小时 ±1.5 m/s，上一小时功率占额定 10%、90%，绝对校正量占额定 0.5%、1.5%，左闭右开，气象缺值单列。 |
| 对照 | veto 把负权重置零，positive 只在非负权重内优化。signed3 按第三版原层级扩展至正负权重。shared 以方向路径同时收缩 U 和 C。no_sign 去第二版修正符号，no_weather 同时去 GFS 及站网分档。naive 改按行数收缩。 |

## 改动文件清单

HANDOFF.md、docs/STAGE_PLAN.md、scripts/paired_gain_v2.py、scripts/audit_paired_gain_v2.py、scripts/paired_gain_v3.py、scripts/audit_paired_gain_v3.py、tests/test_paired_gain_v2.py、tests/test_paired_gain_v3.py、scripts/run_paired_gain_v2.py、scripts/paired_gain_v4.py、scripts/run_paired_gain_v4.py、scripts/audit_paired_gain_v4.py、tests/test_paired_gain_v4.py、output/paired_gain_v4。

## 本阶段不做什么

限定逐机点预测开发，遵守原始标签、封存数据及冻结协议约束。

## 风险

- 风速变化与功率残差符号的关系可能因风场而异。分解先验可能过度倾向正修正。分组比较只报告探索性证据。
- 同机组后续可匹配的风速样本存在选择性，单列匹配比例。反向决策需要和直接回退 LUG 比较。

## 存档引用

exp/paired-gain-v3 的 output/paired_gain_v3/RESULTS.md 和两份 sha256.json。
