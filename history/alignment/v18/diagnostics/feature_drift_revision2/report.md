# v18：动作实际读取表示的尺度与漂移诊断

两个新模型只读取C0和已锁定5000 checkpoint。同20验证窗口／10episode，所有原始memory误差160个标量精确重现；9600行含重复reader／区域，不能算9600个示范。旧两对照引用已完成的v17诊断，不重新运行。

| Model | Branch | Own clean relative MSE | Fixed C0 relative MSE | C0 cosine | RMS / C0 | Residual / H17 RMS |
|---|---|---:|---:|---:|---:|---:|
| native_official_aug | clean | 0.000000 | 0.007040 | 0.996611 | 0.995694 | 0.000692 |
| native_official_aug | official_optical | 0.077341 | 0.085081 | 0.957235 | 0.921050 | 0.000762 |
| native_official_aug | background | 0.258884 | 0.273789 | 0.858367 | 0.864380 | 0.000812 |
| native_official_memory | clean | 0.000000 | 0.025236 | 0.988297 | 1.019182 | 0.000616 |
| native_official_memory | official_optical | 0.057145 | 0.082166 | 0.959078 | 0.955502 | 0.000670 |
| native_official_memory | background | 0.194219 | 0.238441 | 0.880124 | 0.909079 | 0.000704 |
| native_theia_current | clean | 0.000000 | 0.063776 | 0.969570 | 0.994756 | 0.000636 |
| native_theia_current | official_optical | 0.032578 | 0.101406 | 0.949892 | 0.939347 | 0.000679 |
| native_theia_current | background | 0.124656 | 0.213154 | 0.892036 | 0.889082 | 0.000727 |
| native_memory_theia_current | clean | 0.000000 | 0.092613 | 0.958118 | 1.023638 | 0.000584 |
| native_memory_theia_current | official_optical | 0.024772 | 0.122664 | 0.941188 | 0.977028 | 0.000616 |
| native_memory_theia_current | background | 0.100806 | 0.223479 | 0.890533 | 0.935350 | 0.000653 |

当前／未来latent、external／wrist拆分保留在summary.json和共享measurements.csv；只用当前RGB及同初始Gaussian，未向actor输入真实未来。C0参考仅20窗口在RAM，不落盘hidden states。

漂移、尺度和MSE本身不能直接解释某个rollout成败，不自动视为collapse、BF16问题或代码错误。原生actor／动作／RNG／checkpoint未改变。

本次只读诊断GPU时间550秒，另保留此前失败诊断271秒。主17作业cohort仍保持原22883秒表。含两次诊断补充的整个v18合计23704秒，绝不覆盖原成本记录。
