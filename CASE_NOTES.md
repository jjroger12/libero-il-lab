# LIBERO ACT 复现结案笔记 (2026-12-09)

## 结论
- checkpoint `Harrysunshine/libero-act-sim-goal` 无罪; 正确配方下 task8 成功率 9/10
- 14 次失败 eval 全部由两个自造错误导致:
  1. `--env.fps=10` — 把数据集帧率误当控制频率; 应为默认 20 (实测每步 eef 位移差 2 倍)
  2. 注入图像 mean/std — 训练时 VISUAL 归一化实际未生效, 注入造成分布偏移
     (离线矩阵: 真实示范帧上 norm=False 误差 0.059 vs norm=True 0.161)

## 正确配方
`./eval_task.sh 8 10` — 不设 fps、不动 processor、默认相机映射、256 分辨率

## 决定性实验
- 2x2 析因 {fps10, fps20} x {原装, 注入}: 0/3, 0/5, 0/5 → 4/5 → 终局 9/10
- 离线模仿矩阵 (训练集帧): norm=False 明显更优 → 网络吃原始 [0,1] 图像

## 教训
1. 作者 usage 代码逐字 diff, 优先于对权重的一切怀疑
2. 配置声明 (normalization_mapping) != 运行事实 (序列化产物); 以权重在真实数据上的行为为准
3. 一次只动一个变量; 两个"修复"叠加让 12 轮实验归因全部失效

## 遗留疑点 (无害)
- train_config 写 fps:30 而 README 配方不设 fps (实测 20 正确)
- train_config 声明 VISUAL:MEAN_STD 但 processor 无图像 stats — 待自训验证
## 2026-12-10 结案 (probe33/34)
- 作者 checkpoint = task 8 专家 ("put the bowl on the plate", 49 集, task_ids=[8]); 其 10/10 是 task 8 的成绩
- probe32 "作者 @ task1 0/50" = 跨任务评估单任务专家的预期行为; McNemar 对比作废
- 规格 diff: 输入/输出/归一化映射全一致 (3x256x256x2, state 8, action 7, MEAN_STD x3)
- 作者 @ task8, 我方协议: 4/5 = 80% [37.6,96.4] — 与自述 10/10 不可区分; 协议公平性实证
- 自训 @ task1: 34/50 = 68% [54.2,79.2]; 种子级确定性两轮验证; 半程 950 版 7/10
- 配方复刻逐字成立 (真值差 6 处全惰性); 样本对齐: 243200 = 950x256 = 1900x128
- 悬案终稿: README 证实作者训练用了图像 stats; 发布 preprocessor 缺图像键是版本代差序列化
- 项目重框: 配方迁移 (task1, 48 集) 达 68%; 与作者 task8 的 80% 为不同任务, 不可直接对比
- 吞吐备注: 作者 update_s 0.263 @ b256 (2 workers); 我方 1.14 @ b128 (workers=0);
  若重训, 加 __main__ 卫兵恢复 workers>0
## 2026-12-10 终审结案 (probe35)
- 管线等价实证: 自训管线 + 作者 49 集数据 -> task8 43/50 (86%, CI95 [73.8,93.0])
  vs 作者发布物 38/50 (76%, [62.6,85.7]); McNemar 精确 p=0.332 -> 统计等价
- 不一致对: 作者成自训败 6 | 作者败自训成 11 | 双成 32 | 双败 1 (seed 未指名)
- 三层保真合龙: 配方(6 惰性差) + 产物(234 键同构) + 行为(p=0.332) -> 复刻完全成立
- task1 的 68% 追溯正名: 同管线 task8 86% -> 差异源于任务难度, 非管线缺陷
- 确定性三连验证通过 (逐集级); save_freq=475 四 checkpoint 落地; 双锁判据 2 战 2 胜
- 项目终稿: 读->复现->造->评->对撞 五链全闭合, 零未决项
## 2026-12-10 吞吐升级结案 (probe36/36b/36c)
- workers=0 根因终稿: lerobot 钉死 dataloader_multiprocessing_context=spawn;
  子进程重导入 run_train.py, 模块级 parse_args (第34行) 解析继承的改写 argv (第52行) -> exit(2) -> 3秒0步
- E1(仅ulimit)/E2(仅包调用) 同签名死亡, 毒签名各2处 -> 模块级毒源 triple-confirm; fd/shm 假说死刑
- 修复: 头部后全部代码进 main() + __main__ 卫兵; 顶层审计 [FunctionDef, If]; 毒签名残留 0
- 吞吐: 1900步 872秒 (14.5分钟) vs w0 36.1分钟 -> 2.48x; 长跑1900步无崩溃
- 等价: w2 45/50 (90%) vs w0 43/50 (86%), McNemar p=0.625 -> 统计等价, w2 路线定型
- 教训: __main__ 卫兵最终形态 = 保护所有模块级可执行代码; grep 分诊锚定主异常; ulimit 从来不是药
## 2026-12-10 失败分区 (probe37/37b)
- 平台期坐实: 950=66% vs 1900=68%, McNemar p=1.000 统计等价
- 16 失败种子: 硬初始状态(双败) 13 | 训练不足型 4 (1005,1018,1044,1049) | 回退 3 (1011,1019,1037)
- 确定性: 950 前10集 7/10 复现 (第5验); 1900 兜底重评 34/50 复现 (聚合级第6验)
- eval 视频上限 = 10/运行 (两个 50 集目录各只有 10 个 mp4) -> 长条图需抬上限重评
- 续训假设死刑 (净收益 +1 集); 改进主攻: eval 旋钮 + 硬种子数据干预
## 2026-12-10 视频线教训 (probe37c/37d)
- bot_eval.py 不在 lab 目录, 是 site-packages 模块; patch 脚本 CWD 假设 -> FileNotFoundError, 门禁干净早退, 正典无损
- 旧 eval 目录 10 mp4 中 ffprobe 仅 1 个可读 -> 视频 finalize/写入存疑
- 路径 A: --seed 基址平移 + n=10 每十年窗一跑; 门禁 = 逐集成败与原 50 集切片全等 + per_episode 种子头吻合
## 2026-12-10 视频 cap patch 定点 (probe37g)
- 赋值点唯一活线: lerobot_eval.py:886 `max_episodes_rendered = 0 if cfg.eval.recording else 10`
- 37f 正则漏检原因: 要求 `= 10` 紧邻等号, 真身是条件表达式 (10 在行尾); 教训: grep 赋值点须覆盖"右值表达式尾字面量"形态
- 无 CLI 逃生门: recording 分支算 0 (更糟); patch = 备份 -> 886 行 else 10->50 -> 用完还原
## 2026-12-10 前台运行教训 (probe37g)
- probe37g §2 eval 裸奔前台, 终端断开即被 SIGHUP 杀死且还原不保证执行
- 铁律: >1 分钟运行一律 setsid nohup + 状态文件轮询; 长任务 wrapper 自己负责还原源码 (显式 cp + trap 双保险)
## 2026-12-10 视频线闭卷 (probe37g2)
- 886 行 patch 生效: videos=50×2; 门禁: 34/50 & 33/50 逐集全等 (第7/8验, 50集列表级, 录像开启)
- 时长指纹: 16/16 与 17/17 完美对齐; 40 张新图 + 5 旧 = 45; 硬种子覆盖 2/13 -> 13/13
- 补丁协议定型: 备份 -> 886 else 10->50 -> setsid nohup wrapper (显式还原+trap) -> 门禁 -> 还原
## 2026-12-10 人眼判决 (视频线终章, probe37g2 45 图)
- 13 硬种子末帧: 12 碗没离桌/没动 (抓取级空洞, 92%), 1 放到灶台旁边 (放置级近失)
- 同种子 950/1900 失败模式基本一致 -> 初始状态难度的视觉终审 (与 p=1.000, 13双败分区三方互证)
- 机理: 950->1900 增益全落在放置阶段 (fix 种子 950 时已拿起但放错); 抓取级空洞纹丝不动
- 机会 sizing: 救回一半"拿不起" = 34->40/50 (80%)
## 2026-12-10 旋钮章节闭卷 (probe38/39)
- n_action_steps=50: 34/50, p=1.000, 恢复1019(回退种子)/破坏1033, 硬种子零复活 -> 抓取空洞对控制节律免疫
- double 构造性不存在 (chunk_size=100=n_action_steps); 设计自伤: 扫点前先读 config
- 解码断点: Task 无 init_states 属性; init pkl 不在 site-packages (待 get_libero_path / 包装层 grep)
- 自伤修复: parse 前存在性守卫
## 2026-12-10 旋钮终局 (probe39) — 结论大修
- n_action_steps=10 (协议B): task1 1900 -> 50/50 (Wilson 92.9-100), McNemar p~3e-5
  恢复 = 全部 16 基线失败 (13 硬全活), 破坏 = 0
- 大修: "12/13 从未拿起碗" = 开环执行伪象 (100步盲执行), 非感知/数据空洞
  撤回: 抓取级空洞 / 硬初始状态 / 数据干预靶点 (接触表搁置)
  撤回: probe38 "旋钮判死" (只测内点 n=50, 边界点 n=10 翻盘) — 教训: 判死前扫到边界
  待定: 950 vs 1900 平台期含义 (950@n10 重判)
- 解码: init_states_file = *.pruned_init (非 pkl); 正解 API = suite.get_task_init_states(id)
## 2026-12-10 协议B 交叉验证 (probe40/40b)
- 合法性: 变体 config 仅差 n_action_steps, 权重哈希一致 (5e4c57a68af08bc2)
- 曲线: n100=34, n50=34, n25=46, n10=50 (1900); 950@n10 = 48/50 (vs 协议A 33)
- 平台期新形态: 协议B 下 48 vs 50 (配对显著性待判) — 训练量结论跨协议稳健
- 解码: suite.get_task_init_states(1) -> (50, 79) 通线
- 自伤: 粘贴丢 PYEOF 终止符 -> §2/§3 连锁未跑 (纯解析层, 无实害); author/task8 路径解析改 glob/find
## 2026-12-10 probe40b 判决
- 平台期跨协议落章: 配对@n10 p=0.500 (48 vs 50); 标签bug自首: mcn 输出 "950独赢" 实为1900独赢[1013,1046]
- 硬核心=∅: n25残余[1010,1017,1029,1040] ∩ 950@n10残余[1013,1046] = 空; 16失败全可救, 分类学退役
- 曲线定稿: n100=34 | n50=34 | n25=46 | n10=50; 1900@n10 逐集Pareto改进(恢复16破坏0)
- task8@n10: 49/50 vs 43/50, p=0.0703 暂定; provenance待审 (变体出自b128_w2)
- author: outputs/ 全清单无, 待全盘追捕
## 2026-12-10 probe41/42: provenance 落案 + author 定位
- task8 43/50 基线出自 b128 (日志明文); probe40b p=0.0703 = 跨跑污染, 作废
- 跑内干净配对: w2@A 45 -> w2@n10 49, p=0.2188 (恢复5 破坏1[1013]); b128 跑内待 probe42
- 跑间噪声首次实测: b128 vs w2 config 全同, 协议A 43 vs 45 -> ±2集/跑; n=50 下 |Δ|<=2 默认噪声
- author = HF hub 缓存: Harrysunshine/libero-act-sim-goal snapshot (7层深, find maxdepth6 差一层; HF 命名无 author 字样; 日志 grep pretrained_path 命中)
- 追 ckpt 定序: 日志 grep pretrained_path > 签名 find (不限深, 含.cache) > 名字猜测
## 2026-12-10 probe44_diag: author 之谜定案
- Harrysunshine/libero-act-sim-goal = 课程单任务 demo (task8 "碗->盘子"), 100% = task8 10/10 自报
- 历史所有 "author" 评估 (task1 双协议 + 网格 task2/3/4) 全部 off-task -> 0/50 是预期, 非管线 bug
- 证据: config 全同 (仅3个null键伪差异); CASE_NOTES line4 早期即有 task8 9/10 记录
- 处置: author 标签作废, 对比表删除 author 行; 我方结果不受影响
## 2026-12-10 probe45/46: demo 参考行落锚
- course-demo-task8 @协议A task8: 39/50 (78.0%, Wilson 64.8-87.2) -> 管线无罪行为实证
- README 100% = 10/10 小样本 (Wilson 72.2-100 覆盖 78%), 与 line4 9/10、本轮 39/50 三份互洽
- 参考: ours task8-A 43(b128)/45(w2) vs demo 39 (配对待 probe46)
## 2026-12-10 probe46/47: demo 线合卷
- README 10/10 不可精确复现 (我方前10集 7/10, P(>=7|0.78)≈0.84 寻常; 口径不同) — 不指虚报, 结案
- ours vs demo @task8-A: 43 vs 39 p=0.4545, 45 vs 39 p=0.1796 — 点估+4/+6 不显著; 失效集互补; 1024 三策略齐败(唯一)
- demo@n10 = 46/50 (+7, p=0.0654, 恢复9破坏2) -> 协议B 五连正 (+16/+15/+4/+4/+7)
- 措辞收窄: "聚合不伤害, 逐集伤害上界2/50"; 1013 = checkpoint层反噬状态(我方双跑一致)
## 2026-12-10 probe48/49: 入口考古
- probe48: train_task.sh 不存在, wrapper 守卫零损耗止损; 三重粘贴事故 (cwd=fail_strips, 换行丢失, 剪贴板三代混贴) -> §0/§2/§3 未跑
- 反事故改版: 首行独立 cd, 砍 subshell/exec-tee, 交付=scrollback txt, history grep 负向过滤
- 本轮: train_config.json 考古 + 判决快照重跑
## 2026-12-10 probe48/49: 入口考古
- probe48: train_task.sh 不存在, wrapper 守卫零损耗止损; 三重粘贴事故 (cwd=fail_strips, 换行丢失, 剪贴板三代混贴) -> §0/§2/§3 未跑
- 反事故改版: 首行独立 cd, 砍 subshell/exec-tee, 交付=scrollback txt, history grep 负向过滤
- 本轮: train_config.json 考古 + 判决快照重跑
## 2026-12-10 probe50/51: 训练链贯通 + 补训立项
- train_with_retry.sh = task8 专用重试壳 (守卫TID==8, 任务靠/tmp/target_task.json); 真核 = run_train.py --steps 1900 --batch_size 128 --save_freq --output_dir
- STEPS=243200/128=1900=1epoch; save_freq475 -> 950/1900双ckpt来历; OOM减半重试
- train_config.json 在 checkpoints/<step>/pretrained_model/; history 考古合卷(只剩自家行)
- eval_task_seed.sh=probe37d(第4参种子基址, 主表默认1000); GPU空闲 470/16303MiB
- probe51: 8任务补训队列(直调核+grep守卫+幂等, save_freq950省盘) -> 10任务网格判决
## 2026-12-10 probe52/53: schema 定案 + episodes 重建
- target_task.json = {env_task_id, episodes} 恰两键; probe51 KeyError 根因闭合
- 配方 argv 全表入手; seed=1000 硬编码 (源码收据, 核级非确定性定案); author_imgstats.txt 保持缺席
- episodes 化石: task1=48集 task8=49集(w2 逐字同); 索引交错 379..806 -> 必须按 task 字符串分组
- probe53: meta 定位+分组+锚定验证 -> 8 份 JSON -> 门控点火队列
## 2026-12-10 probe53/54: v3 布局 + imgstats 险情
- probe53: glob 漏 episodes/chunk-000 层 -> concat 崩 -> 门控拒点火 (零GPU); 前条 probe53 note 为预写, 以本条为准
- author_imgstats.txt 在场 (probe52 '缺席' 系推断, 更正); run_train 以文件存在切换 use_imagenet_stats -> 点火前已移走, 训后断言 false
- v3 实锤: meta/episodes/chunk-000/file-000.parquet; .no_exist 标记 episodes.jsonl; 双缓存同 snapshot a1aaacb7
- 1900 步 ≈ 243200 样本 = 全数据 1 epoch ≈ 单任务子集 ~10 epochs (措辞修正; 预算惯例不变)
## 2026-12-10 probe54/55: 三连拒 + tasks 映射探测
- probe54: imgstats 已移走(备份); chunk-000 修复生效 1693 行读出; KeyError 'tasks' -> 门控三连拒 (零GPU)
- episodes 表前8列=纯元数据 (我 [:8] 切片自首); tasks 映射三候选: 表第9+列 task_index / meta tasks 表 / data 文件
- probe55: 自适应探测 -> 分组 -> 锚定(48/49集) -> suite -> 8份JSON -> 门控点火
## 2026-12-10 probe55/56: 四连拒 + 分组盖章 + 部分数据揭穿
- probe55: 候选③(data task_index)接手成功; 双锚精确 (idx17=48=task1, idx10=49=task8) -> 分组方法盖章
- 12 组 = GOAL 块 idx10..19 (十连号) + 边界单例 idx7(ep378)/idx20(ep807) 邻套件混入, 排除
- 崩于 suite.index('idx17'): 组键为合成标签 vs 任务串; 本地无 tasks 表 (probe53 find 盲区自首)
- 套件内乱序: 位1->块内第8, 位8->第1 (非正序非倒序) -> 8 位映射不可外推, 待桥
- 本地 data 52 文件/344 集 ≈20% 帧: 8 新任务组集为下界! 全量 data parquet (无图) 下载是点火硬前提
- probe56: hub 在线 tasks 表 / builder grep / 排序假设(双锚为裁判) + 全量重分组 -> 权威映射+锚定全绿才点火
## 2026-12-10 probe56/57: 全量落袋 + 退化 tasks 表 + 五连拒
- probe56: 全量 377 文件/1693 集/40 组(=4套件x10); GOAL idx10-19 全量 {10:49..19:43} 合计428; 双锚全量精确(idx17=48, idx10=49); 8 残缺组=8 待训任务, 已补全
- 自首1: suite 路径硬编码 /benchmark/ (probe55 glob 本可定位) -> goal_suite.json 缺 -> 映射段崩 -> 五连拒 零GPU
- 自首2: hub meta/tasks.parquet 存在(probe53 翻案)但退化: 仅 task_index 无串 -> 非名字桥
- 1900x128=243200 ≈ 子集 ~31 epochs (修正 ~10; 预算惯例不变); HF egress 限速 -> probe58 预取+OFFLINE
- probe57: suite glob 修复 + 排序假设(双锚裁判) + 每组一帧视觉桥 + 视频覆盖率; 不设点火段
## 2026-12-10 probe57/58: 任意序坐实 + 视频长杆 + 桥帧重启
- probe57: suite 十串+bddl 1:1 落袋(goal_suite.json); 排序假设全灭(canonical/reversed/sorted; bddl_name 归一化 bug 自首且等价 sorted) -> 任意序(转换器目录序)不可外推
- builder 不在机器(lab=自家消费者; lerobot 命中=无关策略; repo 根=README+.gitattributes); 名字桥只剩人眼
- 视觉桥: decord+torchvision video 双缺; 本地仅 9 个 mp4(缓存被清) -> 8 任务视频需重拉 ~148 文件/1.5-4.5GB, 限速 4-12h = 新长杆
- §4 崩于硬编码 wrist 名 -> probe58 动态 features; env_task_id 约定读 train_config env.task_ids 定案
- probe58: env 渲染辅助 + 桥帧(pyav->imageio->cv2->ffmpeg) + 后台预取(6线程幂等); 预取不依赖名字桥, 与标注并行; 点火改'一夜下载+清晨'
## 2026-12-10 probe59/60: 首帧 bug + 双证据钉死
- probe59: 渲染 10/10 健康(agentview_image); 数据侧 first_frame 取文件第0帧 -> 十桥帧全同(全在 file-010) -> minMSE=6047x10, 锚校验 False -> 机器门按设计拒签
- 拼图十面板全同帧 = bug 视觉证据; 500MB/文件≈48集; hist 微差=head(8) 跨文件混合比
- 点火段粘贴事故: if 块压平, wrapper 照发, per-task JSON 守卫兜住 8 skip (第八次零损耗); 教训: 点火逻辑进 python heredoc
- probe60: from_timestamp seek / length 偏移双路修帧 + 桌面裁剪 NCC+直方图 + 10x10 矩阵 + 三门 + match_sheet 单文件人眼兜底
## 2026-12-10 probe60/61: 初始场景任务不变 + 终帧桥 + 训练/映射解耦
- probe60: from_timestamp seek 修复生效 50/50; 距离矩阵退化(1150-1173, 边际1.00) -> 三门拒签(正确)
- match_sheet 定案: GOAL 十任务共享同一初始场景/物体集 -> 初始帧无任务信号; 渲染相机 180° 反向 -> 机器桥结构性死亡
- web: lerobot-libero fork(已归档)无转换器, builder 赋序不可考; docs task_ids 示例 [0] 提示可能 0 基 -> base 由双锚终帧标注自洽定
- 解耦: BC 训练与 env_task_id 无关 -> probe61 占位 id=0 立即开训 outputs/train_g{11..19}_b128; eval 严格等 targets/idx2t.json (probe62)
- eval_task.sh 的 $1 决定 bddl; train_config 里的 0 仅为占位记录, 真 id 以 idx2t.json 为准
## 2026-12-10 probe60/61: 初始场景任务不变 + 终帧桥 + 训练/映射解耦
- probe60: from_timestamp seek 修复生效 50/50; 距离矩阵退化(1150-1173, 边际1.00) -> 三门拒签(正确)
- match_sheet 定案: GOAL 十任务共享同一初始场景/物体集 -> 初始帧无任务信号; 渲染相机 180° 反向 -> 机器桥结构性死亡
- web: lerobot-libero fork(已归档)无转换器, builder 赋序不可考; docs task_ids 示例 [0] 提示可能 0 基 -> base 由双锚终帧标注自洽定
- 解耦: BC 训练与 env_task_id 无关 -> probe61 占位 id=0 立即开训 outputs/train_g{11..19}_b128; eval 严格等 targets/idx2t.json (probe62)
- eval_task.sh 的 $1 决定 bddl; train_config 里的 0 仅为占位记录, 真 id 以 idx2t.json 为准
## 2026-12-11 probe61/62: 终帧标注 + 训练解耦点火 + 分诊定映射
- probe61: 终帧/中帧 20/20; env.task_ids [1]/[8] 1基; 8 场训练 OFFLINE 起跑 (占位 id=0 畅通 -> 训练/映射解耦实锤)
- 终帧认读: idx17=中层抽屉(锚1) idx10=碗上炉面(锚8) idx16=炉面红光(开火) idx15=瓶上柜顶 idx19=顶屉拉出 idx14=碗上盘 idx11=瓶入木架 idx13=蓝包入碗 {12,18}=碗上柜顶/顶屉+碗 洗牌对
- 修订: pos8 = bowl on stove (非 turn on stove); 前轮签名表排序作废 (锚+像素推翻记忆排序)
- probe62: goal_suite.json 关键词解析 + 双锚强制 + n=10 分诊 + 16 场 n=50 + 判决; 分诊不过的组待补认
## 2026-12-11 probe62/63: 编号体系揭穿 + 映射 8/10 钉死 + 训练全败尸检
- probe62: 十串打印(位02=碗上炉,位08=开火炉); 关键词解析 9/10 与像素一致; 硬断言 idx10->8 是 lab编号/套件位混淆 -> 正确拒签
- 86% 历史铁证: lab task8 = 碗上炉(idx10) != 套件位08; lab 编号自定义, 定义在 eval_task.sh
- 训练 8/8 无 ckpt: 占位 id=0 头号嫌疑(probe61 '畅通'撤回); idx16 解析死于空格vs下划线(自首)
- 映射: 7钉死+idx16(位08)+三组{12,18,14}争{05,06,09}->分诊; probe63: 尸检->cat eval_task.sh->编号翻译->真编号重训->分诊->全量eval
## 2026-12-11 probe64/65: 三伤一金 + 自省重修
- probe64: 源码扫描假阴性(硬编码 site-packages 路径, probe56 同类); env 自省 12 连'构造失败 None' = 闸门错拴在 lerobot.envs.libero(不存在), factory 从未被用; §2 括号编译死
- 真金: LiberoEnvConfig sig 确认 task_ids list[int] 直通 id 空间 + 双相机 'agentview_image,robot0_eye_in_hand_image'(=数据集 image/image2) + task 默认 libero_10
- probe65: 动态路径+文件数自检扫描 + LiberoEnvConfig(task='libero_goal',task_ids=[k]) 构造收割 bddl -> env_id_table + 锚验 -> OFFLINE=0 重训 -> 三组8格分诊 -> 16 行 + 判决(括号已修)
## 2026-12-11 probe64/65: 三伤一金 + 自省重修
- probe64: 源码扫描假阴性(硬编码 site-packages 路径, probe56 同类); env 自省 12 连'构造失败 None' = 闸门错拴在 lerobot.envs.libero(不存在), factory 从未被用; §2 括号编译死
- 真金: LiberoEnvConfig sig 确认 task_ids list[int] 直通 id 空间 + 双相机 'agentview_image,robot0_eye_in_hand_image'(=数据集 image/image2) + task 默认 libero_10
- probe65: 动态路径+文件数自检扫描 + LiberoEnvConfig(task='libero_goal',task_ids=[k]) 构造收割 bddl -> env_id_table + 锚验 -> OFFLINE=0 重训 -> 三组8格分诊 -> 16 行 + 判决(括号已修)
## 2026-12-11 probe65/66: id 空间 [0,9] + editable 真身 + 收割重修
- probe65: 动态路径命中 ~/lerobot/src/lerobot (editable, probe64 空扫描病根); 扫描自检兑现; factory 构造 12 连执行
- 硬事实: task_id 10 out of range [0,9] -> id 空间 0 基, '1基'叙事撤回; 锚 env1=位01中屉 env8=位02碗上炉 维持(任意置换, 排序四假设全灭)
- 收割十连空: 只认 str/只走 __dict__/键名太窄 (Path 与属性链不可见); 机制行 factory.py:145-149/248 descriptor.tasks
- probe66: inspect.getsource 读 _suite/make_task_env/make_env_config + 全递归收割(PathLike+属性链+get_wrapper_attr+结构倾印) -> env_id_table+锚验 -> OFFLINE=0 重训 -> 8格分诊 -> 16 行 + 判决
## 2026-12-12 probe66/67: make_env 真相 + LIBERO 自序 + 置换实锤
- probe66: 源码读成 make_env 建全套/返回 dict (65 空收+66 标签失真统一解释); harvest 十名=LIBERO 自序, goal_suite.json 同序确认, 认帧 10/10 对上
- 标签 vs 锚非一致矛盾 (无平移可同时安放 env1=中屉/env8=碗上炉) -> CLI id↔套件位真置换, 已钉 位01->id1 位02->id8
- probe67: make_task_env 逐 id 实测(reset 物化+direct 属性优先) -> env_id_table+锚验 -> OFFLINE=0 重训 -> 8格分诊 -> 16 行 + 判决
## 2026-12-12 probe67/68: 锚标错案 + 恒等表落章
- probe67: make_task_env 20行测量与 probe66 互证 -> env id k = 套件第k+1位 (0基恒等); _env_factory 证明无映射层
- 大反转: a1(50/50@CLI1)=idx10(碗上炉) a8(47/50@CLI8)=idx14(碗上盘) idx17=env0; 'idx17->task1,idx10->task8' 错标十五轮; probe66 '真置换'为幻影; probe62 解析本对
- probe68: 集合验尸+交叉验证 -> 恒等表 -> 8群重训(idx10/14 免训) -> 2x2分诊{12,18}x{4,5} -> 16行 + 判决
## 2026-12-12 probe68/69: 集合验尸定谳 + 双空间真相 + C 空间谍报
- probe68 §0: a1≡idx17 (48/48, ep392..805) a8≡idx10 (49/49, ep379..806) — probe52 原锚复活; probe67 大反转三条全撤; 免训=idx17/idx10
- 双空间: F 空间 (make_env/make_task_env) k->goal_suite[k] 对角线 (测量有效, 非生产通道); C 空间 (CLI eval) 真置换: CLI1->位01中屉 CLI8->位02碗上炉; probe66 '真置换'复活
- probe69: monkeypatch 谍报实际 CLI main -> cli_id_table + 锚验 -> 8 群重训 -> {12,18} 2x2 -> 16 行 + 判决; 本段更正上两轮 note 的错误叙事
## 2026-12-12 probe69/70: 入口解析之死 + 谍报重装
- probe69: next(import行) 抓到 import sys -> re.search None -> 两段同死(line4/line6); head -3 已给入口 lerobot.scripts.lerobot_eval:main; bash {} 粘贴压平(无害); 门禁绿零GPU; 判决 fallback {1:1,8:2} 正2/负0
- probe70: 逐行正则入口解析 + which/head 全进 python + 谍报三绑定(F->EP->再import M)+_is_spy 防双包 + 150s SIGALRM 保险丝 + argv 六变量替换/截断| -> C 空间表 -> 8 群重训 -> 2x2 -> 16 行 + 判决
## 2026-12-12 probe70/71: 猜名之罪 + 变量表读原件 + cfg 诊断谍报
- probe70: 三修复全落地(入口正则/控制流入python/绑定三✓); argv 替换表猜名($CK/$2/$3 vs 真名 $N/$CKPT/$OUT) -> tyro 拒签 x11, spy 零发; 门禁绿零GPU; 判决 fallback 正2/负0
- §0 真金: lerobot_eval.py L81 顶层导入 + L838 envs=make_env( -> CLI 与 F 空间同一函数对象; 差异必在 tyro 解析产物 (cfg repr 待拍)
- probe71: 变量表从 eval_task.sh 正则读取 + spy 存全量(拆 [:6] 截断雷) + cfg 诊断 + 首发未截获即中止 + 180s 保险丝 -> C 表 -> 8 群重训 -> 2x2 -> 16 行 + 判决
## 2026-12-12 probe70/71: 猜名之罪 + 变量表读原件 + cfg 诊断谍报
- probe70: 三修复全落地(入口正则/控制流入python/绑定三✓); argv 替换表猜名($CK/$2/$3 vs 真名 $N/$CKPT/$OUT) -> tyro 拒签 x11, spy 零发; 门禁绿零GPU; 判决 fallback 正2/负0
- §0 真金: lerobot_eval.py L81 顶层导入 + L838 envs=make_env( -> CLI 与 F 空间同一函数对象; 差异必在 tyro 解析产物 (cfg repr 待拍)
- probe71: 变量表从 eval_task.sh 正则读取 + spy 存全量(拆 [:6] 截断雷) + cfg 诊断 + 首发未截获即中止 + 180s 保险丝 -> C 表 -> 8 群重训 -> 2x2 -> 16 行 + 判决
## 2026-12-12 probe71/72: 恒等落章 + 认帧降级 + meta 终审
- probe71: 谍报十发全中(生产路径实测): CLI k = 位 k+1 恒等, C==F, 双射; 变量表读原件+argv 零残留+全量收割三修复兑现; 双空间/真置换叙事死亡 — probe66 '置换'从未被测量, 是认帧推理
- 矛盾终解: 集合恒等+行为(50/50,47/50)+恒等 => idx17 演示=碗上炉(CLI1) idx10 演示=碗上盘(CLI8); probe61 认帧降级(200px 误读或 end_sheet 列标错位), 帧派生 CAND/solid 全表作废; 置换真身=数据集 task_index 序
- probe72: _cli_spy.json(门禁前落盘)重建 cli_id_table -> 数据集 meta(每组 task_index 单值+双锚复现) -> 终版 idx2t(免分诊) -> 8 群重训 -> 16 行 + 判决(标签修正 CLI1=位02 CLI8=位09)
## 2026-12-12 probe72/73: v3 meta 布局 + 首行之罪 + parquet 终读
- probe72: cli_id_table.json 崩溃前落盘(恒等十行, 永久); meta 条目 ['episodes','info.json','tasks.parquet'] = v3 parquet 格式, 我的 jsonl 解析链是 v2 遗物; info.json 取首行 '{' -> JSONDecodeError (first-X 家族第六案)
- probe73: 先 schema 后解析 (tasks.parquet + episodes 分块 parquet, 双保险 task_index/任务串) -> 十行置换全文 -> 双锚(a1->位02 a8->位09) -> 终版 idx2t 免分诊 -> 8 群重训 -> 16 行 + 判决
## 2026-12-12 probe73/74: index 里的任务串 + 装饰性 schema + 40=4套件
- probe73: C 表盘上验证(恒等十行); §2 标签首次全对(CLI01=位02 CLI08=位09, 正2/负0); tasks.parquet 列['task_index'] 40行 — v3 正典 index=任务串, 解析器拿 r['task'] -> KeyError; '先schema后解析'只落一半 (家族第七案: 装饰性 schema)
- 40 行真金: lerobot/libero = 整个 LIBERO (4 套件 x 10), 十组是 goal 子集 (字符串待确认)
- probe74: schema 驱动分支 (列在用列/不在用 index) + episodes 双路 + 双锚(a1->位02 a8->位09) + 双射 -> 终版 idx2t 免分诊 -> 8 群重训 -> 16 行 + 判决
## 2026-12-12 probe74/75: 四十串全文 + episodes stats-only + data 终读
- probe74: tasks.parquet index 兜底生效 -> 40 任务全文: [0..9] libero-10 [10..19] goal [20..29] object [30..39] spatial (lerobot/libero=整个 LIBERO); episodes parquet v3 = stats-only (无 tasks/task_index) -> ep2str 空 -> 40 行未对齐 -> 锚验正确停; _groups.json 有 40 组
- 预测映射 (行为锚预检): idx17=碗上炉=CLI1(a1) idx10=碗上盘=CLI8(a8); 12->顶屉碗(位04) 18->碗上柜顶(位05) — {12,18} 分诊被 meta 溶解
- probe75: data parquet (episode_index+task_index) 终读 -> 组标签=task_index 盖章 -> 双锚 -> 终版 idx2t 免分诊 -> 8 群重训 -> 16 行 + 判决

## 2026-12-12 三条铁律入宪 (probe72-75 meta saga 尸检立法)
- 铁律一【先打印后写码】: 触碰任何新文件的正式代码之前, 先跑独立纯读脚本打印 schema + 两行样本 (打印 5 秒, 猜错一整个 probe)
- 铁律二【侦查与点火分离】: 纯读段永远单独跑、先回贴确认; 写盘/训练等重活后置到确认后的下一个 probe
- 铁律三【卡>2即全量打印】: 同一问题连续两个 probe 未解, 停写新逻辑, 一个脚本把本地全部相关证据一次上屏
- 判例映射: probe72(v2 jsonl链)/73(r['task'] vs index)/74(episodes stats-only) 违铁律一 (schema 都印了但代码写在上屏之前 — 打印必须是独立更早的一次运行); probe66-68 错误级联 违铁律二; probe69-71谍报三连、probe72-75 meta四连 违铁律三 (两次各实证省一 probe)
## 2026-12-12 probe76/77: 合规首航全绿 + 首次全验证点火
- probe76: 三 schema+六样本 (tasks: task_index+__index_level_0__ 物理索引列=任务串 — 'task'列从未存在, probe73 死因机制级讣告; episodes: 14列 stats/索引, 算术自洽 214x0.1=21.4, 双相机; data: 7列 task_index int64 每帧绑定); 准入台账 10+29+1=40 (子串区只关 idx3); 每任务集数 goal 合计 428, 锚组互证 17:48 10:49 (组≡任务第四腿); 零写入前后对照 True; DRY-RUN ✅
- probe77: 落盘 idx2t (19->0 17->1 14->2 12->3 18->4 15->5 13->6 16->7 10->8 11->9) + 8 群点火 (锚组免训) + 16 行双协议 + 判决 — campaign 首次全验证点火
## 2026-12-12 probe75/76: 权威表全文 + 第11行拦停 + 精确准入终章
- probe75: data parquet 终读 -> 十个 goal 组全部精确匹配 (19->0 17->1 14->2 12->3 18->4 15->5 13->6 16->7 10->8 11->9); 锚验 True (a1=idx17=位02=CLI1, a8=idx10=位09=CLI8); probe74 预测 100% 兑现; {12,18} 分诊被 data 溶解
- 双射 False 真因: idx3 (LIBERO-10 'turn on the stove and put the moka pot on it') 经 ⚠子串 兜底混入第 11 行, 与 idx16 撞位08/CLI7 -> 双射门正确拦停; tag 未被准入消费 (家族第八案: 诊断必须驱动控制流)
- probe76: 精确准入 + goal 段双保险 -> 双门重过 -> idx2t 十行 + TRAIN_GO -> 8 群重训 -> 16 行 + 判决 (三线验证后的首次点火)
