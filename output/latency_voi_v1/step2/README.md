# Step 2 正式结果与排查索引

**验收结论为有效负结果（NEGATIVE），0/3 座风场通过。** 在两种预测底座上，加入 GFS 覆盖态相对只用功率分档的评分改善均未达到预设门槛。运行版为 `36aff42`，协议版为 `f977150`，28 份原始回执归档于 `93065cf`。[正式结果](formal/results.json) · [冻结协议](../../../configs/latency_voi_step2_protocol.json) · [复算记录](../../../docs/review/DECISIONS.md#阶段-latency-voi-v1-step2)

## 从验收结论查到具体风场

下表为 7 日配对块 95% 区间的下界。差值取“纯功率分档 ACI 的归一化区间评分减去功率×覆盖态 ACI 的评分”，正值表示加入覆盖态后改善。验收要求同一组至少两场在两底座上均胜过两组对照，且覆盖率偏离 90% 的程度不增。[主判回执](formal/results.json)

| 风场 | 有效起报×时距 | LightGBM 下界 | TSMixer 下界 |
| --- | ---: | ---: | ---: |
| HoT | 8,340 | −0.0006999 | −0.0001322 |
| Kelmarsh | 5,272 | −0.0004990 | −0.0004513 |
| Penmanshiel | 4,040 | −0.0001717 | −0.0007422 |

同一回执里还有直接场级校准对照。加入覆盖态的方法相对该对照的六组评分点估计均改善，只有 HoT 和 Kelmarsh 的两种底座均得到正的 7 日块下界。

## 按问题找回执

| 排查问题 | 打开文件后看什么 |
| --- | --- |
| 运行是否正常完成？ | [冒烟完成回执](smoke/completed.json) 与 [正式完成回执](formal/completed.json) 的 `status` 均为 `COMPLETED`。正式回执的 `gate` 是科学验收结论。[运行身份](formal/launch.json) 给出提交、代码摘要及工作区状态。 |
| 为何选 3 档、收缩 80、记忆 128？ | [V1 候选及读数](formal/v1_candidates.json) 的 `rounds` 记录每轮触发原因，`metrics` 可重算选择。[选参封存记录](formal/selected.json) 与 [V2 启动回执](formal/accept_launch.json) 应指向同一份 [freeze.json](formal/freeze.json)。 |
| 如何复查某场的分数和区间？ | [results.json](formal/results.json) → `farms.<场名>`。按 `backbones / methods / modes / metrics` 四个标签数组解释 `mean`。例如 `days7.bounds[0][1][0][0]` 是 TSMixer 相对纯功率对照的评分差下界。第三个索引换成 1 即直接校准对照，换用 `issues8` 即 8 起报块敏感性结果。 |
| 某场为何少了起报或反馈？ | [名册审计](formal/roster_audit.json) 的 `by_horizon` 区分归档缺口、模板不足、真值缺失和已计分数。[反馈审计](formal/feedback_audit.json) 按风场与设定给出 h=1…4 已成熟反馈数。例如 Kelmarsh 每个时距各计分 1,318 次，到末次起报时可消费的反馈分别为 1,318、1,317、1,317、1,317 次。 |

## 核验原件与复算边界

回执分布为 `smoke/` 13 份、`formal/` 15 份。若怀疑工作区的换行或转存改变字节，可从仓库根目录运行下列命令，直接读取 Git 归档原件。两行输出应依次等于 [completed.json](formal/completed.json) 的 `results_sha256` 和 `registry_sha256`。

```shell
python -c "import hashlib,subprocess; print(hashlib.sha256(subprocess.check_output(['git','show','93065cf:output/latency_voi_v1/step2/formal/results.json'])).hexdigest())"
python -c "import hashlib,subprocess; print(hashlib.sha256(subprocess.check_output(['git','show','93065cf:output/latency_voi_v1/step2/formal/registry.json'])).hexdigest())"
```

本地已从 180 组设定的汇总重算均值，并用开发段起报键复原成熟反馈数。两种置信区间已核对回执端点及其验收判据。**从逐窗序列独立重抽端点仍需服务器原件。**

服务器目录为 `/home/XT/nuist/pythoncode/TimeDARTFirst/outputs/logs/latency_voi_v1/step2/formal/issued_intervals/V2/`。在 [formal/registry.json](formal/registry.json) 中按前缀 `issued_intervals/V2/` 可定位 363 项。每场一份 `requests.npz` 提供时间、名册、实发和共同计分所需字段，选中配置 `b3-k80-w128/` 下另有 180 份区间 NPZ 和 180 份同名 JSON 检查点（三场合计）。取回后按清单的相对路径逐文件核对 SHA256，再用冻结的 seed 2024 和 2,000 次抽样复算 7 日块、8 起报块端点。
