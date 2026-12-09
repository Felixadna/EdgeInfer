# 第三方来源与许可证

- KuiperInfer 上游基线为 `64e9561b505431ce0720c800296e2c60e15bebae`，MIT。保留傅莘莘版权、根目录 [LICENSE.md](LICENSE.md) 和源文件中的声明。 [上游仓库](https://github.com/zjhellofss/KuiperInfer)
- 树中的 PNNX 解析器和权重容器文件带有 Tencent THL A29 Limited 版权及 BSD-3-Clause 声明。数学近似代码 `fmath.hpp` 带有 modified BSD 说明。 [PNNX 头文件](include/runtime/pnnx/ir.h) · [fmath 声明](include/utils/math/fmath.hpp)
- `tmp` 指向公开 model_zoo 的固定提交 `1e2dafaba60d183d4a5c946a40e3d4570cf01a21`。该快照的根目录只有简短 README，未见统一的模型许可证。公开可获得性与模型单独打包的权利须分别核对。基线报告提供相对路径和哈希。 [model_zoo](https://github.com/zjhellofss/model_zoo/tree/1e2dafaba60d183d4a5c946a40e3d4570cf01a21)
- `demos/kuiper_llama` 为独立上游子模块，视觉基线未初始化它。 [子模块来源](.gitmodules)
- Armadillo、OpenBLAS／LAPACK、OpenMP、glog、GoogleTest、Google Benchmark 和 OpenCV 由构建主机提供。后续分发二进制前按实际链接版本和分发形式核对并附上所需声明。 [环境说明](docs/GITHUB_PUBLISH_GUIDE.md)
