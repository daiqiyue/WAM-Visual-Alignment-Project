# 接入时实际核对的原动作协议

发布配置diffusion_model_cfg保留dropout: 0.2、final_dropout: true；原动作训练路径将head设为train，而采样设为eval。因此训练FM与eval/no_grad FM并不是同一测量条件，不能仅因数值不同判定训练/推理实现错误。此处是源码事实与解释边界；未对v82两组loss差值做单独dropout因果消融。

原动作维度8（7个物理动作加padding）、horizon8、state16、采样4步；32是视觉memory token数。新完整头保留这些配置、时间bucket与采样精度。

历史v82已核验固定16组零更新采样字节一致；v83正在补真实policy end-to-end梯度与whole-policy step0恢复，不将空AdamW恢复称作非零训练恢复。
