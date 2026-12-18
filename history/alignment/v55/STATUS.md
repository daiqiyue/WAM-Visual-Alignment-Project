最新：三组512的GPU及各自独立CPU全部完成，真实曲线CPU7107889完成176秒并已AI查看。motion-KL训练只降约0.62%，验证几乎等于uniform；新位置语义收益尚无证据。四窗口动作heldout均比C0高约12%，不能当全数据训练结论。下一步准备新v56两条件完整20k，执行CPU门禁/实际前缀复现尚未完成，主训练目前not run。[全部512证据](qualification512_findings.md)。

---

三组16的GPU和独立CPU全部完成；CPU实际checkpoint差确认动作/reader和videoLoRA都变化，16验证未见优势。两组512已RUNNING，第三组等待实际Slurm资源，主训练和新闭环尚未准入。

[16步完整报告](qualification16_findings.md) · [只读缓存接口范围](cache_interface/README.md)。

---

最新：point与uniform两个16更新条件GPU及各自独立CPU均已COMPLETED；motion16 GPU7106848仍RUNNING，已完成真实GPU转移、初始验证阶段，尚不算16训练完成。三组512当前not run，须全部16的CPU恢复通过。

---

最新：CPU预检7106806 COMPLETED116秒；point_control16 GPU7106844/独立CPU7106845均COMPLETED，完整340参数/optimizer/RNG/下一更新/无教师原生采样通过，前16条精确复现原对照。uniform16 GPU7106846已实际10更新且新loss梯度断言通过，motion16 GPU7106848已RUNNING。尚未三组全部完成，512尚未执行；不把状态计为主训练或闭环收益。共享最近358.642GB，条件含资格预测398.512GB/400GB。

---

planned finitequalification; CPUpreflight7106806 andcontroller7106807 submitted; GPU16/512 not completed; main/rollouts not admitted.
