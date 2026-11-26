# simt_dualclock_simple —— simt load/store 延迟标定（简化法，主方法）

单脚本 `measure_simt_lat.py`：simt kernel 内 clock64 ticks + 同会话
rounds 差分标频。与 078 双钟法同一标定方程（rate = Δticks / Δ真实µs），
不需要 LLVM AIV 插桩、audit、controls。

方法、原理、实测与坑：见 `../triton_loadstore标定方法_20261125.md` §2。

## 环境要求

**costmodel 标定硬性要求：必须使用 bishengir-install 下的
bishengir-compile 与 hivmc-a5**（63、37 均为 `~/bishengir-install/bin`；
37 容器用户为 c00946898，镜像自带完整安装）。
**顺序必须先 source 再 export**——set_env.sh 会把 cann 的 bin 前插到
PATH，先 export 会被覆盖：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=~/bishengir-install/bin:$PATH
export LD_LIBRARY_PATH=~/bishengir-install/lib:${LD_LIBRARY_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=<空闲卡>       # 37 仅可用 0~3

# python：37 容器自带 triton-ascend 3.2.2 直接用；
#         63 用 conda activate /data/miniconda3/envs/wj_autoscope
```

已在 37 卡 2 验证：全新 triton 缓存 + bishengir-install 工具链下
编译/补丁/标定/测量全链路绿（TTIR 补丁自动触发，rate=1649/1647）。

## 命令

```bash
python measure_simt_lat.py --grid 1  --bytes 32 65536
python measure_simt_lat.py --grid 56 --bytes 32 65536
# 输出 RESULTS_simt_lat_g<grid>.json：每 vec rate、ticks、time 数组
```

## 纪律（违反必错）

1. rate 是会话态（DVFS 漂移可达 ±15%）：标定与测量在同一程序内完成
   （脚本对 load、store 各自标定）；
2. **rate 不是参考值**：核频随时间/负载/卡/温度变，你的 rate 和任何文档、
   他人结果里的数值不同都不是异常。正确性看大轮数下 window/prof 收敛
   （R128 时 0.83~0.97）；结果离谱就再跑一次，复跑一致即该频态结果可用；
   取数连同会话 rate 一起记录；
3. 每个 case 编译后第一次 launch 冷启动，脚本已自动丢弃。
