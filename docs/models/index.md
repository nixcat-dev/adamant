# Models

[简体中文](../zh/models/index.md)

A model is one `.basalt` file. The server reads the architecture from the file and picks the chat format, tool syntax and thinking
switch. Several entries can share one address ([router](../configuration/models.md)). What the models support:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4exp` |
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | `Qwen4-35B-A3B-UD-Q8_K_XL` in `models/` |
| Layers, experts | 48 (36 GDN, 12 QSA); 512 per layer, top-10 | 40 layers, hidden 2048; 256 experts, top 8 |
| Context | default 8,192; `--max-context` sets it | 262144 on profile `qwen4-35b-a3b`; otherwise 8,192 |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | no MTP drafter; serve runs spec 0 |
| Chat, tools, thinking | yes; `<tool_call>` tools | yes; `<tool_call>` tools |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | unset is `xhigh`; `off` disables thinking |
| Images | `--vision dynamic`, a GPU number or `cpu` | not set in the profile |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | fp16 (the profile does not set it) |
| Cards | main card plus up to three expert-tier cards | not measured |
| Layer split | yes, matched cards, priced at start | not measured |
| Parallel slots | yes; each slot drafts | not measured |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | not measured |
| Idle sleep, wake | yes (Linux) | not measured |
| `basalt-bench --quality` | yes | PPL and KLD pending |
| Guide | [guide](qwen38-flash-next.md) | [profile](../configuration/models.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | [Ada](../precision/ada.md) |

The adapter registry in `src/models/builtin.cpp` is the list of architectures the engine can run; a model's own code lives in
`src/models/<model>` ([adding a model](../adding-a-model.md)).
