# 最新：七类各一个官方代表性环境兼容检查已通过

[实际七例、来源与费用](environment_compatibility_findings.md)。六例通过结果复用，最后布局例按原BDDL列全三个自定义物体依赖后通过，未更换案例/初始状态。两次选择性恢复新增约13.08MB；全程0策略rollout/0成功率，不代表2519变体全就绪。初次Magick路径、辅助检查断言、缺资产等错误均保留。

以下保留静态核对和准备阶段的历史。

---

# LIBERO-Plus Long 覆盖范围：已完成静态核对及布局状态恢复

这是评测范围/资产准备的证据，不是新的策略评测。训练仍只使用clean LIBERO-10；没有启动新的大规模rollout，也没有修改旧结果。

固定官方源码commit：`4976dc30028e805ff8094b55501d532c48fec182`。分类表与注册表的2519个Long条目、id与suite_index逐项一致，全部唯一映射到当前10个基础任务。

| 官方类别 | Long变体数 | v34/v35已评测的不同变体 |
|---|---:|---:|
| Background Textures | 289 | 20 |
| Camera Viewpoints | 419 | 0 |
| Language Instructions | 383 | 0 |
| Light Conditions | 274 | 20 |
| Objects Layout | 312 | 0 |
| Robot Initial States | 393 | 0 |
| Sensor Noise | 449 | 20 |

这里的“变体”不是rollout次数。v34/v35每个模型的3视觉类开发评测为10任务×3类×2变体×2初始行=120个OOD trial，另20个clean；七模型980条旧记录已经复用核对，不重新运行。其他四类在这份开发清单中未评测，不能写成成功率0。该列不代表所有历史阶段的完整曝光审计。

官方Long有2519个变体，覆盖7类；它本身仍只是LIBERO-Plus中与LIBERO-10对应的Long suite，不是整个四suite benchmark。当前已报告的成功率是有限的、已暴露的视觉开发子集。这个库存也不是新的“未见final”清单；未来正式测试必须另行处理历史曝光和参数锁定。

## 已恢复的布局初始状态

官方`Benchmark.get_task_init_states`对`_add_`/`_level`使用`init_files/libero_newobj/libero_10/<variant>.pruned_init`并reshape成单状态。当前原视觉runner使用基础任务状态，不能不加核验就扩展到物体布局。

最初312个布局文件缺失。CPU作业7090180 COMPLETED0:0（356分配秒），从固定commit的Git对象恢复了全部312文件，共816424字节，逐个Git blob哈希、SHA256、数值有限性验证。原始向量长度45至188，经官方规则均为1×N；这类状态不能套用开发集的第7/8行。实际文件在共享assets，源码路径只加入新目录软链接，旧代码/结果未改写。重新扫描后2519条目的必要BDDL和官方状态文件均存在。

`Robot Initial States`名字里的`_initstate_1`代表官方wrapper选择机器人配置（例如Panda1），不等于trial元数据里的`init_state_id=1`。后者是初始状态数组的行号。后续必须保持这两个概念独立。

更正获取来源：仓库是partial/promisor clone，`git cat-file`没有禁用lazy fetch，且恢复期间有新promisor pack。原恢复JSON中的`network_downloads:0`不能作为零网络获取的证据，已由独立更正记录撤销。未显式重下载模型或完整assets archive；实际网络次数/字节unavailable。已验证文件内容和共享存放不受该更正影响。

## 更新：代表性环境检查正在完成

[真实运行及失败分类](STATUS.md)。两类环境已通过；其余五类修复依赖/辅助检查后重试。模型未加载，无控制成功率。

## 最初静态检查时尚未验证（保留历史）

尚未运行这七类的环境渲染/状态兼容smoke；场景mesh/texture等传递依赖也未全部核对。文件存在不代表可运行，更不代表策略成功。物体布局应尊重变体自己的物理状态，不能用clean↔视觉扰动同状态诊断的假设去否定布局变化；同一case在不同策略间的起点/RNG配对仍须保留。语言类应读取对应BDDL语言，不能将文件后缀当指令。

下一项范围检查是预先固定每类一个案例的环境构造、状态维度、观察和reset检查；不加载策略、不产生控制成功率，先定位缺失依赖再扩正式清单。当前未执行，不据此称全Long已就绪。

[分类与范围CSV](category_coverage.csv) · [完整2519条目库存](long_variants_inventory.csv) · [静态源哈希与审计](audit.json) · [312文件与哈希](layout_state_recovery.json) · [有效获取来源更正](asset_provenance_current.json)
