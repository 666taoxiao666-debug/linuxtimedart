# HANDOFF — Claude ⇄ Codex 唯一交接文件

规则见 AGENTS.md：两节各由一方整节覆盖、不追加，每节不超过 40 行；历史用 `git log -p HANDOFF.md` 查。

长期执行分工（用户于 2026-11-24 指定）：本项目原交给 Cursor 的服务器调用统一交给反重力（Antigravity），包括环境核验、已批准的下载、运行、状态查询和结果取回。交接写明已审提交、可执行步骤、回执位置和停止条件。历史路径里的 Cursor 字样按原名称使用。最新三端分工见 AGENTS.md「三端分工」（2026-12-01），冲突时以其为准。

长期写作分工（用户于 2026-11-25 指定）：只有用户明确要求写论文，Claude 才开始起草或续写论文。实验完成、结果复核和交接本身不授权写作，Codex 交接时遵守同一边界。

## Claude → Codex
<!-- 由 Claude 覆盖；2026-12-07 用户指令例外：因 Claude 额度耗尽禁调，授权增列 Step 2/2b/3/4/4b/5 允许改动范围，指定 Codex 为主力执行 1、2 项实验（暂不合入主线） -->
轮次: R1/2 通过 | 阶段: latency-voi-v1-step1 | 分支: exp/latency-voi-v1 | 基线提交: 7755cc4
请求: 审代码后提交并准备运行
待审范围: git diff 7755cc4 -- docs/review/DECISIONS.md HANDOFF.md scripts/run_latency_voi_step1.py scripts/latency_voi_step1_lib.py tests/test_latency_voi_step1.py（含三份未跟踪新文件，collab_check 会一并打印）
允许改动: docs/review/DECISIONS.md, HANDOFF.md, docs/STAGE_PLAN.md, output/thesis_materials/**, output/g1k_confirm/**, output/g1k/**、output/i0/**、output/wjb/**、output/x5/**、output/x4/**、output/x3/**、output/x2/**、output/g2/hot_dev/**、output/external_acquisition/gfs_g0/manifest_b1.json、.cursor-tmp/**、docs/review/X5-result-R1-codex.md、docs/review/X5b-result-R1-codex.md、docs/服务器连接与版本速查.md, scripts/run_step0_coerror.py, tests/test_step0_coerror.py, output/latency_voi_v1/**, configs/latency_voi_step1_protocol.json, scripts/run_latency_voi_step1.py, scripts/latency_voi_step1_lib.py, tests/test_latency_voi_step1.py, configs/latency_voi_step2_protocol.json, scripts/run_latency_voi_step2.py, scripts/latency_voi_step2_lib.py, tests/test_latency_voi_step2.py, configs/latency_voi_step2b_protocol.json, scripts/run_latency_voi_step2b.py, scripts/latency_voi_step2b_lib.py, tests/test_latency_voi_step2b.py, configs/latency_voi_step4_protocol.json, scripts/run_latency_voi_step4.py, scripts/latency_voi_step4_lib.py, tests/test_latency_voi_step4.py, configs/latency_voi_step4b*.json, scripts/run_latency_voi_step4b*.py, scripts/latency_voi_step4b*.py, tests/test_latency_voi_step4b*.py, configs/latency_voi_step5*.json, scripts/run_latency_voi_step5*.py, scripts/latency_voi_step5*.py, tests/test_latency_voi_step5*.py, configs/latency_voi_step2c_protocol.json, scripts/run_latency_voi_step2c.py, scripts/latency_voi_step2c_lib.py, tests/test_latency_voi_step2c.py（本轮提交 DECISIONS、本 HANDOFF 与新阶段文件；两份旧材料及其余保持现状）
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

轮次: R1/2 | 阶段: latency-voi-v1-step5 服务器结果 | 分支: exp/latency-voi-v1 | 提交号: 规格 56adfb9，开发 22a0134，历史 eeb535f。
审查结论: 开发 V2 三场的新融合联合门槛均未通过。测站加入后的成本收益集中在低估昂贵的一侧。四个历史场年为回顾性实证。
已直接修复: e90abb6、eeb535f 将历史档案的输入与输出分别按完成清单和 SHA 验证。开发段原版输出原样保留。
运行信息: Linux 的 $L=/home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs，运行目录 $L/latency_voi_v1/step5，smoke、select、accept、historical 均 COMPLETED。实现命令见 22a0134 的本节。
运行信息: 独立审计在服务器以显式循环块索引重抽，对齐均值、逐点区间、两类曲线与门槛，并验证 6+16+16+17 份清单文件。压缩包和完成记录的 SHA256 见 output/latency_voi_v1/step5/server_verification.json。
运行信息: 反重力接力断点取回上述目录的 {smoke,select,accept,historical}_receipts.tgz，逐包验 SHA，解入 output/latency_voi_v1/step5 对应分目录，运行 python -B output/latency_voi_v1/step5/audit_results.py <阶段目录>。原始逐发报新臂端点在服务器 issued/，按 issued_registry.json 寻址。
关键数字: V2 17,652 键。7 日块正下界（高估贵/低估贵）9/30、17/30，8 起报块同为 9/30、17/30。历史四场年 83,036 键，7 日块 15/40、37/40；8 起报块 16/40、37/40。
关键数字: V2 五档等权，低估贵时测站比无站的相对降损，Kelmarsh 双底座为 6.74%/6.91%，Penmanshiel 4.07%/3.21%，HoT 1.81%/3.29%。标准化偏差成本，原始金额与市场结算未观测。
关键数字: 系列测试 82 项通过，pyflakes 无报错。HoT 2026 缺配套测站档案，未找到可确认的三源未用新场年。DECISIONS 已记录盘点依据。
需要 Claude 做的: 无。
需要用户决定: 无。接续事项仅为四包本机验真与原件归档。
