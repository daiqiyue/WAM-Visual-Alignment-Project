# v24固定开发评测协议

计划：新v24模型40条（10 clean、30 OOD：light／background／sensor各10），复用v21 background augmentation与uniform Memory的80条已终审参考。全部是已暴露开发案例，与原任务、物理初始化、随机数规则、相机与原native 520步协议匹配。执行后物理状态会自然分歧，不声称整条轨迹同状态。

使用训练前固定的5,000 checkpoint，不根据新成绩挑选checkpoint或案例。每条trial重置counter、缓存、RNG，发出动作0之前检查两相机RGB、proprio、指令与物理状态canonical一致。真实step-limit失败保留，不为改成绩重跑。基础设施错误另存，不能与策略失败混合。

先锁source_plan、只读参考路由与哈希，再CPU资格核验，实际5,000完整恢复和CPU终审通过后绑定checkpoint，才启动四个独立H100 shard，每个10条。旧v21最终by_case.csv中的真实恢复路径为准，不根据mode名字拼接路径。额外v22／v23弱对照不参与本轮收益门槛，也不新跑。

相对两个控制分别记录全部案例的gain／loss、clean非退化、OOD净变化及跨任务方向。预先门槛只决定是否优先复制seed，不是显著性或全局目标完成证据。单seed、40个案例、10个task-init组，不能称完整LIBERO-Plus。反复使用开发集存在适应性选择，描述性任务区间不能当校准显著性。

v3 final已暴露；本轮不重跑、不用于选择。另140预留仍保持未运行。这里的脚本尚须source lock与CPU资格，文件存在不代表已完成或已提交rollout。
