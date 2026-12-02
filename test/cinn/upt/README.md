# UPT 动态图 / CINN 真实数据训推测试

本目录使用 ShapeNetCar 真实数据和 UPT 原训练器，提供动态图与完整图 CINN 的独立进程测试。`../cases/upt.py` 是已有的合成数据通用测试，统计条件与本目录不同。

CINN 入口只在测试进程中把核心模型转换为 `paddle.jit.to_static(model, backend="CINN", full_graph=True)`；数据准备、设备搬运和 loss 在外层。原 `examples/UPT/main_train.py` 的默认行为不变。完整图不表示所有算子都由 CINN 生成内核，需结合编译日志确认。

## 1. 下载和环境

```bash
git clone https://github.com/PaddlePaddle/PaddleCFD.git
cd PaddleCFD
# PR 合入前获取包含优化和测试脚本的版本；已包含本目录时可跳过。
git fetch origin pull/146/head
git switch --detach FETCH_HEAD
export PADDLECFD_ROOT="$PWD"

# 使用已经安装 GPU Paddle 的 Python 3.10 环境。
python -c "import paddle; print(paddle.__version__); print(paddle.device.is_compiled_with_cuda())"
python -m pip install -r requirements.txt
python -m pip install 'wandb==0.17.9' psutil
python -m pip install -e . --no-deps
mkdir -p output/UPT
```

历史性能结果来自 Linux、Paddle GPU 3.0.0、单卡 A100-SXM4-80GB。AIStudio 使用 GPU 环境；更换 Paddle 版本、设备或输入尺寸后应重新测量。Paddle GPU 的安装与 CUDA 版本匹配，参见 Paddle 官方安装说明。UPT 的 Kappa 依赖使用仓库 `source/UPT` 中的 Paddle 实现，无需另装 PyTorch 版 KappaModules。

## 2. 准备数据

已经有 `PaddleCFD/preprocessed` 时可跳过下载和预处理；也可把现有预处理目录软链接到该位置。目录应包含 889 个样本，固定划分为 train=700、test=189。

```bash
cd "$PADDLECFD_ROOT"
mkdir -p datasets/shapenet_car
cd datasets/shapenet_car
wget -c http://www.nobuyuki-umetani.com/publication/mlcfd_data.zip
unzip -n mlcfd_data.zip
cd mlcfd_data/training_data
for i in 0 1 2 3 4 5 6 7 8; do
  tar -xzf "param${i}.tar.gz"
done
cd "$PADDLECFD_ROOT"
python examples/UPT/data/shapenetcar/preprocess.py \
  --src datasets/shapenet_car/mlcfd_data/training_data \
  --dst preprocessed --resolutions 32
```

预处理程序会跳过缺少压力文件的样本，完成时检查 `processed 889 samples`。需要的文件为每个样本下的 `mesh_points.th`、`pressure.th`、`sdf_res32.th`。数据路径由 `examples/UPT/static_config.yaml` 指向仓库根目录；若修改该配置，请同时保证推理脚本仍能读取仓库根目录下的 `preprocessed`。

## 3. 训练测试

在仓库根目录执行。默认同一 GPU 串行运行动态图和 CINN，各 500 次优化器 update：

```bash
python test/cinn/upt/train.py --device 0 \
  --output-dir output/UPT/cinn/train_pair
```

也可以分别运行，输出目录使用不同名称：

```bash
bash test/cinn/upt/train_dynamic.sh --device 0 \
  --output-dir output/UPT/cinn/train_dynamic
bash test/cinn/upt/train_cinn.sh --device 0 \
  --output-dir output/UPT/cinn/train_cinn
```

默认配置 `train.yaml`：完整 dim768/depth12/1024-token 模型，grid32、seed=0、AdamW、BF16、effective batch=32、microbatch=16（梯度累积2次）；50 epoch 学习率计划，在第500次 update 停止。每 step 指一次优化器 update。短测没有完成整个训练计划，不等同于最终收敛验收。

修改配置使用 `--hp /path/to/train.yaml`。显存不足时可在自己的 YAML 中降低 `vars.max_batch_size`，并在两种模式下保持一致；变更后的性能应单独记录。默认配置没有缩层，无需缩层 checkpoint。

快速确认流程可运行（不能用于性能结论）：

```bash
python test/cinn/upt/train.py --updates 3 --warmup-updates 1 \
  --loss-start 2 --loss-end 3 --output-dir output/UPT/cinn/train_smoke
```

输出目录必须尚不存在，以免覆盖已有日志。每种模式下包含：

- `console.log`：完整进程日志及 CINN 编译信息。
- `log.txt`：原训练器日志，逐 update loss。
- `per_update.csv`：每次 update 的 loss、耗时、吞吐。
- `primitive/`、`hp_resolved.yaml`：原始统计与实际配置。
- `initialization_signature.json`：编译前模型权重摘要。
- `result.json`：统计窗口及 stage 路径；checkpoint 保存在该 stage 的 `checkpoints/` 中。

配对模式会核对两端初始化签名相同、记录连续且 loss 有限，并检查 CINN 编译标记。默认稳定吞吐统计 update 51–500，排除前50次；平均 loss 统计 update 400–500，包含两端共101次。FPS 单位为 samples/s，使用有效 batch×update数/耗时总和；计时来自 CUDA 同步的原训练器，排除数据加载、评估和日志。结果另列含数据加载的吞吐、首次 update 及完整进程耗时。

## 4. 推理测试

两种模式必须使用同一个完整 stage 目录。可以使用上一步训练生成的 stage，也可从 UPT 模型空间下载已有权重：<https://aistudio.baidu.com/modelsdetail/45954/space>。保留以下结构，不要只提供某一个子模块文件：

```text
<run_dir>/
├── hp_resolved.yaml
└── checkpoints/
    └── <各子模块名> cp=best_model.loss.test.total model.th
```

完整配对测试，3轮独立进程、每轮预热50次、计时200次，并测量全部 test 样本：

```bash
python test/cinn/upt/infer.py \
  --run_dir output/UPT/stage1/<stage_id> \
  --checkpoint best_model.loss.test.total \
  --warmup 50 --repeat 200 --repeats 3 --full_split \
  --require_cinn_marker --output-dir output/UPT/cinn/infer_pair
```

仅运行某一种模式：

```bash
bash test/cinn/upt/infer_dynamic.sh --run_dir /path/to/stage \
  --warmup 50 --repeat 200 --output-dir output/UPT/cinn/infer_dynamic
bash test/cinn/upt/infer_cinn.sh --run_dir /path/to/stage \
  --warmup 50 --repeat 200 --require_cinn_marker \
  --output-dir output/UPT/cinn/infer_cinn
```

`--device 0` 指定物理 GPU。默认 CINN 模式为 `cinn_full`；`--compiled_mode cinn` 用于额外比较原 SOT 路径。模型 forward 前后同步 CUDA，输入已搬到 GPU；首调用（含编译）单独记录，不纳入预热后的延迟。多轮配对交替执行顺序，汇总各进程平均延迟的中位数。输出包括 `*.console.log`、逐进程 JSON、固定样本预测 `.npy` 及总 `result.json`；配对模式额外报告输出误差和 allclose 结果。

**精度说明：**训练为 BF16；推理输入/参数为 FP32，但原注意力内部会把 q/k/v 转为 BF16，因此不能把这组结果标为纯 FP32 全精度。allclose 不通过时保留实际结果；检查 CINN 编译标记不等同于通过精度验收。

## 5. 历史正式结果与上传目录

2026-11-26 同源码计算、A100、Paddle 3.0.0 的已有正式结果（脚本整理后应结合原始运行记录使用）：

| 指标 | 动态图 | 完整图 CINN | 性能提升 |
| --- | ---: | ---: | ---: |
| 推理延迟(ms) | 15.563052 | 12.289680 | 速度提升26.64%，延迟降低21.03% |
| 训练吞吐(samples/s)，51–500 update | 17.051748 | 19.687227 | 15.46% |
| 平均训练 loss，400–500 update | 0.1388098862 | 0.1472491213 | 相对差6.08%，不据此判定精度一致 |

训练为一组500-update串行对照；推理为每种模式3轮独立进程。两端总进程耗时分别约1039.67s和1046.26s，编译开销使 CINN 整次运行没有更快；上述提速指稳定阶段。历史训练配置名不同，数值配置相同；模型计算与提交版本一致，导入/格式整理另有校验记录。

按上传规范，将本说明放入 AIStudio 的 `script/readme.md`，训练器原始 `log.txt` 分别复制为 `scripts/train_log/dy.log`、`scripts/train_log/cinn.log`，推理日志/JSON/固定样本预测放到 `scripts/infer_log/`。建议一起上传逐 step CSV、resolved config、环境及源码校验文件，并注明日志日期，不能把历史500-step日志标成整理脚本后的新一次实测。

## 6. 整理入口后的实机复核（2026-12-02）

独立目录、同一A100/Paddle 3.0.0环境下，动态图与CINN训练各3个update完成，初始化签名相同、loss有限、原日志和CSV导出成功；该短测只验证运行流程。

推理按上述50次预热/200次计时/3轮独立进程完成，并逐轮测量全部189个test样本。各进程平均延迟的中位数：动态图15.372077ms、完整图CINN11.975032ms，速度提升28.37%，延迟降低22.10%；全部CINN进程发现编译标记。动态图各轮均值范围15.358118–34.537341ms，CINN为11.955405–12.005124ms；动态图一轮波动较大，原始轮次全部保留，不与11月26日数据混合统计。固定样本输出相对L2差约0.00032658，严格allclose仍未通过。

500-step训练统计仍使用11月26日正式配对日志，未把本次3-step短测作为训练性能或收敛结果。
