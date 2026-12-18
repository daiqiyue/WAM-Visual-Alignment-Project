# 已训练CSA20k模型的开发评测入口

复用v65已完成且CPU核验的20k端点，不重新训练，不更换checkpoint。原先锁定140案例（20clean+40light+40background+40sensor），与已完成v56 uniform-attention20k严格匹配案例比较。普通Theia/无对齐只作其他系统参考。

[实际状态](STATUS.md) · [固定协议](evaluation_plan.json) · [真实部署资格](deployment_verified.json) · [作业](jobs.json)。模型训练仅clean LIBERO10，无增强；C0发布前见过libero_all。教师CSA/CLIP及Theia仅训练loss，推理不存在；不是完整SCLIP复现，不称完整或未见LIBERO-Plus。结果完成前成功率留空。
