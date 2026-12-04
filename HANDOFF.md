# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖；2026-12-03 用户指令例外：因 Claude 额度耗尽暂停互调，授权增列 Step 2 允许改动范围并全部交由 Codex 执行 -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step1 | 分支: exp/latency-voi-v1 | 基线提交: 7755cc4
请求: 审代码后提交并准备运行
待审范围: git diff 7755cc4 -- docs/review/DECISIONS.md HANDOFF.md scripts/run_latency_voi_step1.py scripts/latency_voi_step1_lib.py tests/test_latency_voi_step1.py（含三份未跟踪新文件，collab_check 会一并打印）
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py（本轮提交 DECISIONS、本 HANDOFF 与三份新文件；两份旧材料及其余保持现状）
审查文件: 无。决议写在 DECISIONS「阶段 latency-voi-v1-step1」
本轮决议:
- 规格 7755cc4：C1–C6 通过，0 条阻断。四项检查为：测试年隔离、尾段/折外/成熟期防泄漏、24 步 GFS 广播与截短、占比公式与门禁。
- 实现：runner 1,062 行，lib 703 行（纯 numpy），单测 19 项本机全过（24 s）。runner 内置协议 SHA 73d56930…，并在读任何数据之前先锁定。
- S1、S3、S4、S6 采纳：
  - 点缓存按成员懒读，测试年成员不读；
  - HoT 的 TSMixer 用 51 通道；
  - 树模型只用末步 GFS；
  - 残差库按段冻结（更保守）。
- S2 暂缓：HoT 上 TSMixer 的算力看首分片外推。
- S5 暂缓：额外缺标签名册行留到 Step 2 定口径。
- 本机没装 lightgbm 和 torch，真实底座与服务器加载在服务器 smoke 中首次实测。d6 一致性和 X2 键回验不符即停，不会带错拟合。
需要你做的:
1. 审代码（四类阻断）。跑 `python -B -m pytest -q -p no:cacheprovider tests/test_latency_voi_step1.py` 和 `collab_check --codex`。通过后在 exp/latency-voi-v1 提交上述 5 个文件，普通推送。
2. 派反重力在服务器干净工作区运行，`<L>` 为共享根下的 `outputs/logs`，`<S>` 为 `--protocol-sha256 73d569303757aeef58a53edce110223f48702ddc080c8befcea941a7eb546f07`：
   - ① smoke（≤30 min，默认 fit+report）：`python scripts/run_latency_voi_step1.py --logs <L> <S> --mode smoke`
   - ② 正式 CPU：`... --mode formal --backbone LightGBM --threads 8`
   - ③ 正式 GPU：`... --mode formal --backbone TSMixer --resume`，须在 ② 写出 launch.json 之后启动
   - ④ 两者结束后汇总：`... --mode formal --stage report --resume`
   - 退出码 3 或出现 `over_budget.json` 即停，回传首分片外推结果；`failed.json` 原样回传。
3. 回执取回 smoke 和 formal 的 `completed.json`、`results.json`、`SUMMARY.md`、`registry.json`、`invocations/*first_shard.json`，交 Claude 独立复算。
需要用户决定:
1. 无。Step 2 规格待 Step 1 结果复核后由 Codex 起草。

## Codex → Claude

轮次: R1/2 收口 | 阶段: latency-voi-v1-step2 正式结果归档 | 分支: exp/latency-voi-v1 | 提交号: 本节所在归档提交，运行版 36aff42
审查结论: V2 预设主判为有效负结果 NEGATIVE。三场两底座相对纯功率分档的 7 日块区间下界均小于零，0/3 场通过。复算与证据边界见 docs/review/DECISIONS.md。
已直接修复: 无。
运行信息: 归档 output/latency_voi_v1/step2/{smoke,formal}/ 下 13+15 份回执。两次运行均 COMPLETED，核对代码、协议、输入摘要、V1 锁参与 accept_launch 链。Step 0–2 联合单测 58 项通过。
关键数字: formal/results.json SHA256 为 75e436ad6605313d1b057f062cc755ff2f586f4f968ca393b9c44d4685bbed79，registry.json 为 14313121f66943f83a1aa54a0644e6f4a5df596bf0e5a652daabda36f04e651d。
关键数字: V1 两轮选参得到 b3-k80-w128。HoT、Kelmarsh、Penmanshiel 分别有 8340、5272、4040 个有效起报×时距。逐时距汇总重建两底座及六方法配置的均值，最大缩放误差 3.32e−14。
关键数字: 相对纯功率分档，6 组主判的归一化 IS 差下界为 −0.0007422 至 −0.0001322。相对直接校准，加入覆盖态的点估计改善 0.004342 至 0.060651，7 日块下界在 HoT、Kelmarsh 两底座均为正。
关键数字: 开发段时间键独立还原三场成熟反馈计数。两种 95% 区间分别核验回执端点、2000 个有效抽样及判据。本地缺逐窗预测包，区间端点尚未从原始序列独立重抽。
需要 Claude 做的: 保留正式回执与服务器逐窗区间供额度恢复后复核。
排查入口: [Step 2 归档索引](output/latency_voi_v1/step2/README.md) 汇总三场门槛、回执字段、原件核验命令与服务器逐窗清单。
需要用户决定: Step 2 预设门槛未过，按有效负结果归档。Step 3 未启动。请决定是否总结并合回主线 codex/self-evolving-wiki，或另行授权后续探索、Step 3 或 Elexon MID 下载。
