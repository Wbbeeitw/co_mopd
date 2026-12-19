# co_mopd

基于 [DN-MOPD](https://github.com/LiXin97/DN-MOPD) 的多教师在线蒸馏代码，包含 FSDP 训练、教师服务、评测和日志分析工具。

## 代码入口

| 模块 | 文件 |
|---|---|
| 训练参数 | [arguments.py](miles/miles/utils/arguments.py) · [run.py](experiments/u64/run.py) |
| 训练循环 | [actor.py](miles/miles/backends/fsdp_utils/actor.py) · [lr_scheduler.py](miles/miles/backends/fsdp_utils/lr_scheduler.py) |
| 损失计算 | [loss.py](miles/miles/backends/training_utils/loss.py) |
| 教师服务 | [services.py](experiments/u64/services.py) |
| 任务启动 | [launch.sh](experiments/u64/launch.sh) |
| 评测与分析 | [evaluate.py](experiments/u64/evaluate.py) · [report.py](experiments/u64/report.py) · [states.py](experiments/u64/states.py) |

## 本地配置

在 Linux 主机上按[安装说明](env/install.md) 创建训练和评测环境。首次使用时，在仓库根目录复制环境模板，按本机路径修改 `env.local`。

```bash
cp -n env.local.example env.local
```

在 [env.sh](experiments/u64/env.sh) 中核对模型路径，然后预览训练参数。

```bash
source experiments/u64/env.sh
python "$D/run.py" dry
```

`dry` 只打印参数，不启动训练或教师服务。正式运行前请检查 GPU 分配、端口和输出目录。数据准备与评测流程见 [data/README.md](data/README.md) 和 [eval/README.md](eval/README.md)。

## 许可

代码采用 [Apache-2.0](LICENSE) 许可。第三方声明见 [NOTICE](NOTICE)，数据许可见 [DATA_LICENSES.md](data/DATA_LICENSES.md)。
