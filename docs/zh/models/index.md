# 模型

[English](../../models/index.md)

一个模型就是一个 `.basalt` 文件。服务器从文件里读出架构，并挑选 chat 格式、工具语法和思考开关。多个条目可以共用一个
地址（[路由](../configuration/models.md)）。这些模型支持什么：

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| 架构 id | `qwen4exp` | `qwen4exp` |
| Pack | 默认 `Qwen3.8-FN-NVFP4-DQ6_K`，[Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | `models/` 中的 `Qwen4-35B-A3B-UD-Q8_K_XL` |
| 层、专家 | 48 层（36 层 GDN，12 层 QSA）；每层 512 个专家，top-10 | 40 层，隐藏维度 2048；256 个专家，top 8 |
| 上下文 | 默认 8,192；用 `--max-context` 设置 | 配置 `qwen4-35b-a3b` 为 262144；否则为 8,192 |
| Drafting | pack 内的 MTP drafter，默认开启；`--spec` 默认 8 | 无 MTP drafter；serve 以 spec 0 运行 |
| Chat、工具、思考 | 支持；`<tool_call>` 工具 | 支持；`<tool_call>` 工具 |
| 推理力度 | `none`、`low`、`medium`、`high`、`max`（`high` = `max`）；数字会被拒绝 | 未设置时为 `xhigh`；`off` 关闭思考 |
| 图像 | `--vision dynamic`、GPU 编号或 `cpu` | 配置中未设置 |
| `--kv` | fp16（默认）、int8、q4_0、k8v4 | fp16（该配置未设置） |
| 卡 | 主卡加最多三张专家层卡 | 尚未测量 |
| 层拆分 | 支持，需要匹配的卡，启动时定价 | 尚未测量 |
| 并行槽位 | 支持；每个槽位都会 drafting | 尚未测量 |
| 有损标志 | `--relaxed-drafting`、`--route-prior`、`--route-tail-skip`（关闭） | 尚未测量 |
| 空闲睡眠与唤醒 | 支持（Linux） | 尚未测量 |
| `basalt-bench --quality` | 支持 | PPL 和 KLD 尚待测量 |
| 指南 | [指南](qwen38-flash-next.md) | [配置](../configuration/models.md) |
| 精度 | [精度](../precision/qwen38-flash-next.md) | [Ada](../precision/ada.md) |

`src/models/builtin.cpp` 里的 adapter 注册表就是引擎能运行的架构清单；模型自己的代码放在 `src/models/<model>` 下
（[新增模型](../adding-a-model.md)）。
