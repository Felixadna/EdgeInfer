# M0 基线准备报告

2026-12-08 的环境为 Windows 11 x86-64。以下哈希与静态检查来自本地检出。

| 输入 | SHA-256 |
|---|---|
| `tmp/resnet/resnet18_batch1.param` | `4a17c0726393e771aadd403f815e1a0a49940f2981580ac5f30a10058ff6f817` |
| `tmp/resnet/resnet18_batch1.pnnx.bin` | `73e7b02e463ce277f7e8c716f1b475844c91218d8715e00a7cfc0678ec987f93` |
| `tmp/resnet/1.csv` | `60bb58ea5c2e8d4c13b36fed322b304958b6242ac7727b5c6d3e491ad8c782fd` |
| `tmp/resnet/resnet18_batch8.pnnx.param` | `206b5ce33fcd12cf6f248f071d12907831833751b15c1712194ce07b10df6953` |
| `tmp/resnet/resnet18_batch8.pnnx.bin` | `c2e4b720f27687aa1cb80a3e0ff40b99643d8697ad89a026eb20ffd487c92742` |

## 当前验证

- `python -B -m unittest discover -s scripts/tests -v` 通过 **5 项**。覆盖模型资源识别、固定输入生成、时延统计、阶段字段与异常数据。测试使用自建样例。
- `python -B scripts/run_baseline.py --preflight` 通过。所有五个模型与参考文件存在且为实际内容。主树与模型子模块均为固定版本。
- 在 Windows 调用采集程序返回退出码 1，提示需要 x86-64 Linux。输出目录未创建。
- 用逐行读取 PNNX 参数的静态脚本复算执行顺序，结果记录在 [上游审计](../docs/UPSTREAM_AUDIT.md)。
- Linux Release、GoogleTest、C++ 探针、真实时延、峰值 RSS 和算子性能尚待环境执行。运行命令见 [环境说明](../docs/GITHUB_PUBLISH_GUIDE.md)。
