# EdgeInfer GitHub 发布与复现

## 从 GitHub 克隆后复现

GitHub 远程可用后，先检出经审计的目标分支。需要从其他已授权的 Git 源克隆时，将下面的地址替换为该 Git 源。在 Ubuntu 22.04 的原生 x86-64 或 ARM64 环境中执行。

~~~bash
git clone https://github.com/Felixadna/EdgeInfer.git
cd EdgeInfer
sudo apt-get install build-essential cmake git python3 time \
  libarmadillo-dev libopenblas-dev liblapack-dev libgoogle-glog-dev \
  libgtest-dev libbenchmark-dev libopencv-dev
bash scripts/fetch_models.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON \
  -DBUILD_DEMO=OFF -DBLA_VENDOR=OpenBLAS
cmake --build build --parallel 4
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 \
  build/test/test_kuiper --gtest_filter='test_output_storage.*:test_graph_optimization.*:test_int8_linear.*'
~~~

模型父仓中的 Gitlink 固定了公开上游的模型版本。获取脚本核对整个子模块提交与主要定时及精度模型的四个 SHA-256。GitHub 自动生成的 Source code ZIP/TAR 不含子模块，应使用 Git 克隆。离线包核验方法详见 [本地离线复现手册](REPRODUCTION_GUIDE.md)。

从源码根目录调用已存在的固定 PPM 生成器，生成与实验相同的 224×224 合成输入，再启动完整复测。将结果写到源码目录之外的独立目录。

~~~bash
root="$PWD"
lab=$(mktemp -d)
python3 -c 'import sys; from pathlib import Path; from scripts.run_baseline import write_input; write_input(Path(sys.argv[1]))' "$lab/input.ppm"
cpu=$(awk '/Cpus_allowed_list:/{split($2,a,/[-,]/); print a[1]}' /proc/self/status)
bash benchmarks/run_final_validation.sh "$root" "$lab/release" "$lab/input.ppm" "$cpu" 4
~~~

[脱敏计时数据、图表与验证口径](../reports/RELEASE_BENCHMARK.md)

## 本地标签与拟发布内容

原始技术验收标签为 v1.0.0，指向 a98229c。新 README、图表、复现入口与发布说明单独提交。仓库目标为 Felixadna/EdgeInfer，默认分支 main。只有待发布的提交范围通过审计后才推送。保留 upstream 远程，只对核实后的 Felixadna/EdgeInfer 设置 origin。

认证应通过 GitHub CLI 浏览器流程。先用 `gh auth status` 和 `gh api user --jq .login` 验证本人账号。在未收到公开确认前仓库为 Private。推送时指定经审计的分支及单个版本标签，随后检查远程分支提交与标签剥离后的 commit。以远程已存在的标签创建 Release，带 `--verify-tag`，使用 [Release 草稿说明](GITHUB_RELEASE_NOTES.md)。默认不附加本地离线包。

发布后独立克隆核对模型和源码，访问 GitHub README 核对图表、Mermaid、相对链接、许可证与 Release。最后在账号主页选择 **Customize your pins**，勾选 EdgeInfer、MedRAG-KG 和 FinAgent-MAS，保存后按该顺序拖动固定卡片。 [GitHub CLI 浏览器认证](https://cli.github.com/manual/gh_auth_login) · [GitHub Release CLI](https://cli.github.com/manual/gh_release_create) · [发布前审计](../reports/GITHUB_RELEASE_AUDIT.md)
