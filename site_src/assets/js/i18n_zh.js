window.I18N_ZH = {
"exact": {
"Sources": "数据来源",
"Method": "方法",
"Verifier": "验证器",
"Gallery": "视频库",
"Rejected": "被拒",
"Ghost arm": "幽灵手臂",
"Design choices": "设计选择",
"Dataset": "数据集",
"A recorded trajectory fixes <b>what the robot does</b>, not what the scene looks like. ManyWorlds re-renders existing simulated and real demonstrations into new visual worlds with a <b>frozen general video model</b> and reuses the recorded actions unchanged. But plausible is not usable: a re-rendering can move the camera, alter the motion, draw robot parts that do not exist or leave the edit undone while every frame looks real. A <b>Verifier</b> checks each one against its source and releases it only if it is <b>action compatible and the edit is done</b>. In an independent human audit, verification lowers the action-incompatible rate from 23.9% to 3.3%.": "一条录制的轨迹确定了<b>机器人做了什么</b>，却不决定场景长什么样。ManyWorlds 用<b>冻结的通用视频模型</b>把已有的仿真与真机示教重渲染到新的视觉世界中，录制的动作原样复用。但看起来真实不等于可用：重渲染可能移动相机、改变动作、画出不存在的机器人部件，或者没完成要求的编辑，而每一帧看上去都很真实。<b>Verifier</b> 把每个结果与其源视频比对，只有<b>与源动作兼容且完成了编辑</b>的才会发布。在独立的人工审核中，验证把动作不兼容率从 23.9% 降到 3.3%。",
"<b>CVPR 2027</b>submission · under review": "<b>CVPR 2027</b>投稿 · 审稿中",
"Anonymous authors · affiliations withheld for review": "匿名作者 · 审稿期间隐去单位",
"Simulated": "仿真",
"Real": "真机",
"Rejected renders of the first strength drawn per family get up to two new seeds; the rate counts the final decision per request.": "每个类别首个抽到的强度被拒时最多换两个新种子重试；发布率按每个请求的最终决定计算。",
"Eight gated checks, each validated before it is trusted": "八项门控检查，每项在被信任前都经过验证",
"Gated checks": "门控检查",
"camera, robot motion, object, edit, ghost parts, temporal stability, start state, robot visibility": "相机、机器人运动、物体、编辑、幽灵部件、时序稳定性、起始状态、机器人可见性",
"<b>Start-state judge</b> · Qwen3.8-27B — flags renders that start with the task partly done; can reject": "<b>起始状态评判</b> · Qwen3.8-27B —— 标出一开始任务就已部分完成的渲染；可以拒绝样本",
"<span class=\"ic\">⏮</span>Start state": "<span class=\"ic\">⏮</span>起始状态",
"Start state<span class=\"vb judge\">judge</span>": "起始状态<span class=\"vb judge\">judge</span>",
"Model labels (whole-video usability)": "模型标注（整段视频可用性）",
"Endpoint comparison, not a causal effect: AnchorDream also reads four views and the end-effector path. Against its base: PCK +0.61 [0.58, 0.65] but Q_fid −0.81 [−0.86, −0.77]. A frozen general model gains comparable preservation (PCK +0.53, mask IoU +0.51) while keeping the edit (Q_fid −0.01).": "这是终点比较而非因果效应：AnchorDream 还读取四个视角和末端执行器轨迹。相对其基座：PCK +0.61 [0.58, 0.65]，但 Q_fid −0.81 [−0.86, −0.77]。冻结的通用模型获得了相当的保持度（PCK +0.53，掩码 IoU +0.51），同时保留了编辑（Q_fid −0.01）。",
"Start state": "起始状态",
"Start %": "起始 %",
"Qwen3.8-27B sees the first and last source frames and the first generated frames and gives the probability that the render already shows the task partly or fully done while the source start does not.": "Qwen3.8-27B 查看源视频的首帧与末帧以及生成视频的首帧，给出渲染在源视频起点尚未完成任务时就已显示任务部分或全部完成的概率。",
"p_leak &lt; 0.3 (bar set on the development audit, 12 of 12 leave-one-collection-out folds)": "p_leak &lt; 0.3（阈值在开发审计上确定，12 个留一数据集折全部选中）",
"renders that start with the object already at its goal (goal-state leakage)": "一开始物体就已在目标位置的渲染（目标状态泄漏）",
"<b>Ghost judge</b> · Qwen3.8-27B — flags arm or gripper parts the render adds or loses; can reject": "<b>幽灵部件评判</b> · Qwen3.8-27B —— 检查渲染是否多画或少画了手臂、夹爪部件；可以拒绝样本",
"Ghost<span class=\"vb judge\">judge</span>": "幽灵部件<span class=\"vb judge\">judge</span>",
"Temporal": "时序",
"Visibility": "可见性",
"Ghost": "幽灵部件",
"Robot motion, closely followed by temporal stability: re-textured surfaces swim from frame to frame, so the background warp bar is halved for this family.": "机器人运动，其次是时序稳定性：重贴材质的表面会逐帧“游动”，因此该类别的背景扭曲阈值减半。",
"Robot motion. A repainted robot is outside the domain on which the motion check was validated; under the release rule its reject stands anyway. Repaints also add arm parts: the ghost check fires in 23% of rejects.": "机器人运动。重新上色的机器人不在运动检查的验证适用域内；在发布规则下其拒绝仍然有效。重新上色还会多画手臂部件：23% 的被拒样本触发了幽灵部件检查。",
"<span class=\"ic\">◌</span>Ghost parts": "<span class=\"ic\">◌</span>幽灵部件",
"Qwen3.8-27B sees source and render side by side and is asked whether the render adds or loses an arm or gripper part.": "Qwen3.8-27B 并排查看源视频与渲染结果，判断渲染是否多出或缺少手臂、夹爪部件。",
"p &lt; 0.2 on sources with an arm out of view · &lt; 0.5 elsewhere": "有手臂不在画面内的源：p &lt; 0.2 · 其他：&lt; 0.5",
"extra arms drawn at the image border, missing grippers": "画面边缘多画出的手臂、缺失的夹爪",
"<span class=\"ic\">≋</span>Temporal stability": "<span class=\"ic\">≋</span>时序稳定性",
"Optical flow warps each frame onto the next; mean warp error inside the robot mask and, relative to the source, in the background.": "用光流把每一帧扭曲到下一帧；分别计算机器人掩码内的平均扭曲误差，以及相对源视频的背景扭曲误差。",
"robot warp ≤ 20 · background warp ≤ 0.086 above source (material ≤ 0.043)": "机器人扭曲 ≤ 20 · 背景扭曲比源视频高 ≤ 0.086（材质类别 ≤ 0.043）",
"flicker, jitter and swimming textures": "闪烁、抖动和游动的纹理",
"Mean luma of the render. Dark renders pass when luma ≥ 8 and the robot region still spans ≥ 25 grey levels, so night scenes keep a readable robot.": "渲染结果的平均亮度。暗渲染在亮度 ≥ 8 且机器人区域灰度跨度 ≥ 25 时通过，使夜景中的机器人仍然清晰可辨。",
"luma ≥ 15, or luma ≥ 8 with robot range ≥ 25": "亮度 ≥ 15，或亮度 ≥ 8 且机器人灰度跨度 ≥ 25",
"of released pairs judged unusable on fresh test 2 (Claude Opus 5.5: 15.8%, GPT-5.6: 19.8%); 5–7% carry an invalid action label by model-judge assessment; the independent human audit is reported below": "的发布样本在全新测试 2 上被判为不可用（Claude Opus 5.5：15.8%，GPT-5.6：19.8%）；按模型评判，5–7% 的动作标签失效；独立人工审计见下文",
"The rule was built in two rounds, each tested once on 300 fresh units disjoint by source trajectory from every earlier label. The pre-start-state rule was chosen on a 400-unit development audit and tested on fresh test 1, where the main residual failure was goal-state leakage (the render starts with the object at its goal). The start-state check was added, its bar set on the development audit, and the frozen full screening was tested on fresh test 2 under a pre-registered adoption rule, which it met. Both fresh samples cover accepted and rejected units in strata of known size, so every rule, including no screening, is estimated over all scored units. Claude Opus 5.5 judges all 300 units, GPT-5.6 a stratified 100. The audits sample the 30,914 requests of the first strength drawn per family (the ones with seed retries), so their estimates and coverage refer to this frame; an audit sample over the whole dataset is planned at release.": "规则分两轮构建，每轮都只在 300 个全新单元上测试一次，这些单元按源轨迹与之前所有标注不相交。加起始状态检查之前的规则在 400 个单元的开发审计上选出，并在全新测试 1 上测试；其主要残余失败是目标状态泄漏（渲染一开始物体就已在目标位置）。随后加入起始状态检查，在开发审计上确定阈值，并在全新测试 2 上按预先登记的采纳规则测试冻结的完整筛查，结果满足该规则。两个全新样本都按已知规模的分层覆盖了通过与被拒单元，因此每条规则（包括不筛查）都可在全部已评分单元上估计。Claude Opus 5.5 判定全部 300 个单元，GPT-5.6 判定分层抽取的 100 个。审计样本取自每个类别首个抽到强度的 30,914 个请求（即有种子重试的那些），因此其估计与覆盖率都指这一抽样框；全数据集的审计样本计划在发布时完成。",
"Judge agreement": "评判一致性",
"Coverage %": "覆盖率 %",
"Unusable, Opus %": "不可用，Opus %",
"Unusable, GPT %": "不可用，GPT %",
"Action-invalid, Opus %": "动作失效，Opus %",
"Action-invalid, GPT %": "动作失效，GPT %",
"Weighted % of released pairs with 95% sampling intervals; the Opus–GPT gap is judge disagreement, which the intervals do not cover. Paired full screening − no screening: action-invalid −18.0 points [−22.3, −13.3] (Opus), −7.6 [−15.8, −0.2] (GPT). Pre-registered full screening − pre-start-state: −3.2 [−3.9, −2.5] (Opus), −2.6 [−3.9, −1.3] (GPT), for 6% of the release. On the 99 units both judged, pairs both judges flag and pairs either flags bound the rates: 6.4–33.8% unusable, 2.7–16.4% action-invalid; the judges agree on 70 (κ = 0.38). No-screening rates are optimistic (17–19% of their weight is scored on a retry). Action-invalid covers action/state and camera (observation) mismatches; the rest is appearance or edit mismatch. Labels for this held-out audit come from model judges; the independent human audit is reported above.": "发布样本中的加权百分比，附 95% 抽样区间；Opus 与 GPT 之间的差距是评判者分歧，区间并不覆盖它。配对差 完整筛查 − 不筛查：动作失效 −18.0 个百分点 [−22.3, −13.3]（Opus），−7.6 [−15.8, −0.2]（GPT）。预先登记的 完整筛查 − 加起始状态检查之前：−3.2 [−3.9, −2.5]（Opus），−2.6 [−3.9, −1.3]（GPT），代价是 6% 的发布量。在两位评判者都判定的 99 个单元上，两者都标记与任一标记给出比例的上下界：不可用 6.4–33.8%，动作失效 2.7–16.4%；两者在 70 个单元上一致（κ = 0.38）。不筛查的比例偏乐观（其 17–19% 的权重按重试结果评分）。动作失效包括动作/状态不一致和相机（观测）不一致；其余为外观或编辑不一致。这一留出审计的标签来自模型评判者；独立人工审计见上文。",
"Released / requested per family under the release rule, over all 129,272 requests (six families at up to three strengths, plus 11,689 compositional requests of which 6,396 are released; object: 16,650 requests because sources without a named object get none). The gate is the same for every strength, but release rates differ by strength (scene: 72% mild, 34% strong). Real sources release 66%, simulated 55%; RoboTwin 51%, where 68% of rejects fail the motion check. Scene edits most often re-frame the view or redraw the robot.": "发布规则 下每个类别的发布数 / 请求数，覆盖全部 129,272 个请求（六个类别，每类最多三个强度；物体类别为 16,650 个请求，因为没有可命名物体的源不生成该类请求）。所有强度使用同一把关规则，但发布率随强度不同（场景：轻度 72%，强 34%）。真机源发布 66%，仿真 55%；RoboTwin 为 51%，其被拒样本中 68% 未通过运动检查。",
"Rejection reasons under the release rule: % of rejected units (final decision after seed retries) failing each check; a unit can fail several. View: camera check; Temporal: robot or background warp error; Ghost: VLM sees an extra or missing arm part; Start: the render starts with the task partly done; Visibility: render too dark to see the robot. 447 further units have no score and are not released.": "发布规则 下的拒绝原因：被拒单元（种子重试后的最终决定）中未通过各项检查的比例；一个单元可同时未通过多项。视角：相机检查；时序：机器人或背景扭曲误差；幽灵部件：VLM 看到多出或缺少的手臂部件；起始：渲染一开始任务就已部分完成；可见性：渲染过暗看不清机器人。另有 447 个单元没有评分，不予发布。",
"<b>Robot-visibility rule</b>": "<b>机器人可见性规则</b>",
"ManyWorlds-81K": "ManyWorlds-81K",
"Every panel replays the <b>same recorded actions</b>; ✓ / ✗: the Verifier releases / rejects the world.": "每个画面都回放<b>同一段录制动作</b>；✓ / ✗：Verifier 发布 / 拒绝该世界。",
"world families × strengths": "种世界类别 × 强度",
"released pairs per GPU-hour, incl. verification": "每 GPU 小时发布的样本（含验证）",
"robot-data training": "机器人数据训练",
"<span class=\"dot\" style=\"background:var(--f-scene)\"></span>The opportunity": "<span class=\"dot\" style=\"background:var(--f-scene)\"></span>机会",
"Robot policies need visual and embodiment diversity, but every teleoperated trajectory is recorded in one scene under one appearance. The same actions remain correct labels in many worlds that differ in background, lighting, materials, distractors, robot look and object appearance.": "机器人策略需要视觉与具身多样性，但每条遥操作轨迹只在一个场景、一种外观下录制。同样的动作在背景、光照、材质、干扰物、机器人外观和物体外观不同的许多世界里仍然是正确标签。",
"<span class=\"dot\" style=\"background:var(--bad)\"></span>The catch": "<span class=\"dot\" style=\"background:var(--bad)\"></span>难点",
"Frozen video models preserve the robot and perform the edit in most cases, but fail often enough — swapped robots, drifting arms, floating objects, re-framed views, edits that never happen — that no generator can be trusted blindly. Similarity to the source rewards copies; holistic VLM judges are at chance; and the generator whose videos look the most real passes the fewest checks.": "冻结的视频模型多数时候能保住机器人并完成编辑，但失败足够频繁——换了机器人、手臂漂移、物体悬浮、视角改变、编辑根本没发生——以至于没有哪个生成器可以盲目信任。与源视频的相似度会奖励原样复制；整体式 VLM 评判接近随机。",
"<span class=\"dot\" style=\"background:var(--ok)\"></span>What we do": "<span class=\"dot\" style=\"background:var(--ok)\"></span>我们的做法",
"ManyWorlds checks every render against its source with a <b>Verifier</b> whose bars are set on <b>known-answer reference videos</b> and tested once on fresh held-out samples. In an independent human audit, verification lowers the action-incompatible rate from <b>23.9% to 3.3%</b> and overall unusability from 21.3% to 7.2%. It releases 80,894 verified pairs from 6,414 demonstrations over 25 embodiments.": "ManyWorlds 用 <b>Verifier</b> 把每个渲染与其源视频比对；各项阈值先在<b>答案已知的参考视频</b>上确定，再在全新的留出样本上只测试一次。在独立的人工审核中，验证把动作不兼容率从 <b>23.9% 降到 3.3%</b>，整体不可用率从 21.3% 降到 7.2%。它从 25 种本体的 6,414 条示教中发布了 80,894 对已验证样本。",
"Every source trajectory we re-render, by collection and embodiment. Simulated sources carry exact robot and object geometry from the simulator; real sources use calibrated camera poses where the collection provides them and automatic annotation otherwise. Up to 300 trajectories per embodiment, disjoint by episode from the benchmark sources.": "按数据集与具身列出我们重渲染的全部源轨迹。仿真源带有来自仿真器的精确机器人与物体几何；真机源在数据集提供标定时使用标定相机位姿，否则使用自动标注。每种具身最多 300 条轨迹，且与基准使用的源轨迹按 episode 不相交。",
"Franka Panda 7-DoF arm on an Omron mobile base with torso lift": "Franka Panda 7 自由度机械臂，Omron 移动底盘，带躯干升降",
"simulator": "仿真器",
"AgileX ALOHA: two 6-DoF arms with parallel grippers": "AgileX ALOHA：两条 6 自由度机械臂，平行夹爪",
"Two ARX-X5 6-DoF arms with parallel grippers": "两条 ARX-X5 6 自由度机械臂，平行夹爪",
"Two Franka Panda 7-DoF arms with parallel grippers": "两条 Franka Panda 7 自由度机械臂，平行夹爪",
"Two AgileX Piper 6-DoF arms with parallel grippers": "两条 AgileX Piper 6 自由度机械臂，平行夹爪",
"Two UR5 6-DoF arms with WSG grippers": "两条 UR5 6 自由度机械臂，WSG 夹爪",
"Franka Panda 7-DoF arm with Robotiq 2F-85 gripper": "Franka Panda 7 自由度机械臂，Robotiq 2F-85 夹爪",
"calibrated": "已标定",
"Wheeled base with two 7-DoF arms and parallel grippers": "轮式底盘，两条 7 自由度机械臂，平行夹爪",
"auto-annotated": "自动标注",
"Wheeled humanoid with two 7-DoF arms and parallel grippers": "轮式人形，两条 7 自由度机械臂，平行夹爪",
"Wheeled robot with torso and two 6-DoF arms": "轮式机器人，带躯干和两条 6 自由度机械臂",
"Flexiv Rizon 7-DoF arm, two gripper configurations": "Flexiv Rizon 7 自由度机械臂，两种夹爪配置",
"UR5 6-DoF arm with parallel gripper": "UR5 6 自由度机械臂，平行夹爪",
"KUKA LBR iiwa 14 7-DoF arm with Robotiq 2F-85": "KUKA LBR iiwa 14 7 自由度机械臂，Robotiq 2F-85 夹爪",
"Trossen WidowX 250 6-DoF arm with parallel gripper": "Trossen WidowX 250 6 自由度机械臂，平行夹爪",
"Everyday Robots 7-DoF mobile manipulator": "Everyday Robots 7 自由度移动操作机器人",
"ARX5 6-DoF arm with parallel gripper": "ARX5 6 自由度机械臂，平行夹爪",
"ALOHA bimanual 6-DoF arms with parallel grippers": "ALOHA 双臂 6 自由度机械臂，平行夹爪",
"Dual 7-DoF arms with lift and parallel grippers": "双 7 自由度机械臂，带升降和平行夹爪",
"Dual 6-DoF arms with 12-DoF dexterous hands": "双 6 自由度机械臂，12 自由度灵巧手",
"A training-free pipeline with a verifier at its core": "以验证器为核心、无需训练的流水线",
"Six families × three strengths (mild, moderate, strong) that change <i>different things</i>, plus compositions of two or three families (11,689 requests, 6,396 released). Each request states the edit, what must stay (camera, motion, timing, contacts) and the yes/no question the edit makes true, and describes only robot structure visible in the source camera. Appearance requests come from 180 audited library texts; Qwen3.8-27B rewrites a hash-selected 30% for the visible scene. Width-changing object swaps are filtered.": "六个类别 × 三个强度（轻度、中度、强），各强度改变的是<i>不同的东西</i>，另有两到三个类别的组合（11,689 个请求，发布 6,396 个）。每个请求写明编辑内容、必须保持的部分（相机、动作、时序、接触）以及编辑完成后应答“是”的是非问题，并且只描述源相机里看得见的机器人结构。外观类请求来自 180 条经审核的库文本；按哈希选出的 30% 由 Qwen3.8-27B 根据可见场景改写。会改变物体宽度的替换被过滤掉。",
"Six world families, three strengths each": "六个世界类别，每类三个强度",
"The strengths change different things, not only the same thing by different amounts. Edits that would change the valid action (e.g. a grasped object of another width) are excluded.": "各强度改变的是不同的东西，而不只是同一件东西的不同程度。会改变有效动作的编辑（例如换成另一宽度的被抓物体）被排除。",
"Family": "类别",
"Mild": "轻度",
"Moderate": "中度",
"Strong": "强",
"walls and backdrop repainted (e.g. forest-green matte paint)": "重刷墙面与背景（如森林绿哑光漆）",
"different room around the same work surface (red-brick farmhouse, home library)": "同一工作台周围换成另一个房间（红砖农舍、家庭书房）",
"different environment (industrial workshop, garden patio, restaurant kitchen)": "换成不同环境（工业车间、花园露台、餐厅后厨）",
"slight warm, cool or pink tint, brightness almost unchanged": "轻微暖色、冷色或粉色调，亮度几乎不变",
"hard directional light (low sun, window blinds, side spotlight)": "硬朗的方向光（低角度阳光、百叶窗、侧面聚光灯）",
"dim night scene lit by a single lamp": "昏暗夜景，仅一盏灯照明",
"work surface only (light oak, green marble)": "仅工作台面（浅色橡木、绿色大理石）",
"work surface and cabinet fronts or table sides": "工作台面及柜门或桌侧",
"every static surface": "所有静态表面",
"one small object far from the robot and the task path": "一个远离机器人和任务路径的小物体",
"three everyday objects at the far edges of the work surface": "工作台远端边缘的三个日常物品",
"many objects on the free work surface and in the background": "空闲台面和背景中的大量物体",
"new matte color of the outer shells": "外壳换成新的哑光颜色",
"new paint finish (gloss, two-tone, stripes)": "新的涂装（亮面、双色、条纹）",
"new material (wood, copper, gold), geometry fixed": "新材质（木、铜、金），几何不变",
"new color, ≥ 60° in hue from the source": "新颜色，色相与源相差 ≥ 60°",
"new material (steel, oak, glazed porcelain)": "新材质（钢、橡木、釉瓷）",
"different category, size ratio within 0.8–1.25": "不同类别，尺寸比在 0.8–1.25 之间",
"Preservation requires the geometry of the camera, robot and object to match the source; transformation requires a change inside the region the family should edit. A copy of the source satisfies the first and fails the second, so <b>no similarity score can verify a sample</b>. Every check is measured on geometry and accepted only after it gives the right answer on reference videos whose answer is known.": "“保持”要求相机、机器人和物体的几何与源一致；“变换”要求在该类别应编辑的区域内确实发生了变化。源视频的原样复制满足前者却不满足后者，因此<b>任何相似度分数都无法单独验证样本</b>。每项检查都在几何上度量，并且只有在答案已知的参考视频上给出正确答案后才被采用。",
"<span class=\"ic\">◎</span>Camera": "<span class=\"ic\">◎</span>相机",
"SIFT matches on 12 frame pairs → similarity transform (RANSAC) → mean corner displacement; affine ECC on gradient images when an edit re-textures most of the frame.": "在 12 对帧上做 SIFT 匹配 → 相似变换（RANSAC）→ 平均角点位移；当编辑重绘了大部分画面时，改用梯度图上的仿射 ECC。",
"corner error ≤ 0.10 D (ECC fallback ≤ 0.03)": "角点误差 ≤ 0.10 D（ECC 回退 ≤ 0.03）",
"re-framed, zoomed or rotated views": "重新构图、缩放或旋转的视角",
"<span class=\"ic\">⌖</span>Robot motion": "<span class=\"ic\">⌖</span>机器人运动",
"CoWTracker tracks the same query points at the robot keypoints through both the source and the render; the two tracks are compared, which cancels tracker errors shared by both. Outside the validated domain (few tracks, multi-finger hands, robot-appearance edits) a motion-only rejection also needs a side-by-side VLM to judge the motions different.": "CoWTracker 在源视频和渲染视频中跟踪机器人关键点上的同一组查询点，并比较两条轨迹，从而抵消两者共有的跟踪误差。在已验证的域之外（跟踪点少、多指灵巧手、机器人外观编辑），仅因运动检查而拒绝的样本还需要并排对比的 VLM 判定两者运动不同。",
"symmetric PCK₀.₀₃ ≥ 0.67 (a reject stands outside the validated domain too)": "对称 PCK₀.₀₃ ≥ 0.67",
"arms that drift, lag, bend wrongly or turn into another robot": "手臂漂移、滞后、弯折错误或变成另一台机器人",
"<span class=\"ic\">◆</span>Manipulated object": "<span class=\"ic\">◆</span>被操作物体",
"SAM 2.1 prompted with the source object mask in the first generated frame, propagated; centroid path compared with the source.": "以源物体掩码在第一帧生成画面上提示 SAM 2.1 并向后传播；将质心路径与源比较。",
"object error ≤ 0.30": "物体误差 ≤ 0.30",
"objects that float, stay behind, or move at the wrong time": "物体悬浮、留在原地或在错误时刻移动",
"<span class=\"ic\">✎</span>Edit": "<span class=\"ic\">✎</span>编辑",
"Qwen3-VL-32B sees source and generated frames side by side and answers the request's yes/no question.": "Qwen3-VL-32B 并排查看源帧与生成帧，回答该请求的是非问题。",
"p_yes ≥ 0.93 (object) · ≥ 0.5 (other families)": "p_yes ≥ 0.93（物体）· ≥ 0.5（其他类别）",
"copies of the source and edits on the wrong target": "源视频的原样复制，以及编辑到错误目标",
"<span class=\"ic\">☀</span>Exposure": "<span class=\"ic\">☀</span>曝光",
"renders too dark to see the robot": "暗到看不清机器人的渲染",
"Ref. AUROC: 156 edited positives vs. the broken reference replays each check targets. *Replays keep the camera fixed, so the camera check is tested on photometric vs. geometric perturbations of 40 real sources. Model-label AUROC: usable / unusable labels on 120 generated videos from one model-based annotator (Claude Opus 5.5) shown source and generated frames side by side, scores and decisions hidden; the independent human audit is reported below. D: image diagonal. Temporal: Ref. AUROC on robot jitter / frame flicker replays.": "参考 AUROC：156 个编辑正样本对比各检查针对的损坏参考回放。*回放保持相机固定，因此相机检查用 40 个真机源的光度扰动与几何扰动来测试。模型标签 AUROC：一个基于模型的标注者（Claude Opus 5.5）在 120 个生成视频上给出的可用 / 不可用标签，标注时并排显示源帧和生成帧，隐藏分数和决定；独立人工审核见下文。D：图像对角线长度。时序：在机器人抖动 / 画面闪烁回放上的参考 AUROC。",
"Known-answer reference videos": "答案已知的参考视频",
"Calibration trajectories are re-rendered by kinematic replay so each video differs from its counterpart only in the intended factor: <b>edited positives</b> (simulator-side edits of every family and strength — correct label by construction), <b>broken negatives</b> (end-effector offsets of 1–8 cm, arm time warps, gripper timing shifts, objects removed, displaced, left behind, swapped, sliding or scaled, warped backgrounds) and <b>unedited controls</b>. A check is accepted if it separates positives from its targeted negatives, degrades with perturbation size, and stays stable across families.": "标定轨迹通过运动学回放重渲染，使每个视频与其对照只在目标因素上不同：<b>编辑正样本</b>（仿真器端对每个类别和强度的编辑——标签按构造正确）、<b>损坏负样本</b>（末端偏移 1–8 cm、手臂时间扭曲、夹爪时机偏移、物体被移除/移位/留下/替换/滑动/缩放、背景扭曲）以及<b>未编辑对照</b>。一项检查被采用的条件是：能把正样本与其针对的负样本分开、随扰动增大而变差、且在各类别间稳定。",
"of model-labeled usable videos kept by the historical rule": "模型标注为可用的视频中被历史规则保留的比例",
"model-labeled unusable videos accepted (8 / 29 without the camera check)": "模型标注为不可用却被接受的视频（去掉相机检查时为 8 / 29）",
"What prior metrics miss": "已有指标漏掉了什么",
"Ref. AUROC — ranks every unedited copy above every correct edit": "参考 AUROC——把每个未编辑的复制排在每个正确编辑之上",
"Visual AUROC — chance": "视觉 AUROC——接近随机",
"Ref. AUROC": "参考 AUROC",
"Measured blind spots (stated, not hidden)": "实测盲区（明确列出，不做隐藏）",
"End-effector offsets of 4 cm or less (only 10% rejected by the motion check).": "4 cm 及以下的末端偏移（运动检查只拒绝 10%）。",
"Extra or early-entering arms: the motion check scores only points visible in the source.": "多出的或提前入画的手臂：运动检查只对源视频中可见的点打分。",
"Gripper transitions shifted in time (AUROC ≤ 0.65 for every check, including dedicated gripper readers).": "夹爪开合时机偏移（所有检查的 AUROC ≤ 0.65，包括专门的夹爪读取器）。",
"Agreement drops to 0.62 on other generators, whose failures the checks were not calibrated for — so the dataset is rendered only with the calibrated generator.": "在其他生成器上一致率降到 0.62，检查并未针对它们的失败模式标定——因此数据集只用已标定的生成器渲染。",
"Reported with every sample, not gated": "随每个样本报告，不参与把关",
"Robot-mask IoU": "机器人掩码 IoU",
"Contact F1 vs. source": "与源相比的接触 F1",
"Object shape &amp; rest stability": "物体形状与静置稳定性",
"Background drift": "背景漂移",
"Real-vs-sim style score p_real (DINOv3 probe)": "真实-仿真风格分数 p_real（DINOv3 探针）",
"Release statistics": "发布统计",
"released": "已发布",
"Release rate by family <span class=\"tag plain\">all strengths, final decision</span>": "各类别发布率 <span class=\"tag plain\">全部强度，最终决定</span>",
"View %": "视角 %",
"Edit %": "编辑 %",
"Object %": "物体 %",
"All": "全部",
"Video gallery": "视频库",
"Released samples across embodiments and families": "跨具身与类别的已发布样本",
"Left: the source (frame-aligned). Right: the re-rendered world released with the <b>same recorded actions</b>. All samples are from the production run (H3-turbo, source-video track) and passed every Verifier check. Picked for variety from 80,894 released units.": "左：源视频（逐帧对齐）。右：以<b>同一段录制动作</b>发布的重渲染世界。所有样本均来自生产运行（H3-turbo，源视频轨道），并通过了发布规则 的每一项检查。从 80,894 个已发布单元中按多样性挑选。",
"Source": "源",
"Collection": "数据集",
"<i style=\"background:#a78bfa\"></i>Simulated": "<i style=\"background:#a78bfa\"></i>仿真",
"<i style=\"background:#34d399\"></i>Real": "<i style=\"background:#34d399\"></i>真机",
"Re-rendered · ✓ released": "重渲染 · ✓ 已发布",
"Re-rendered · ✗ rejected": "重渲染 · ✗ 被拒",
"sim": "仿真",
"real": "真机",
"What the verifier rejects": "验证器拒绝了什么",
"Failures are frequent, varied, and often subtle": "失败频繁、多样，而且常常很隐蔽",
"Among the 47,931 units the Verifier rejected, 47% let the robot motion drift, 31% change the camera view, 25% flicker or jitter, 21% miss the requested edit, 10% start with the task partly done, 7% add or lose an arm part and 1% move the manipulated object off its path. These are real rejected renders from the same run.": "在发布规则 拒绝的 47,931 个单元中，47% 机器人运动漂移，31% 改变了相机视角，25% 闪烁或抖动，21% 没有完成要求的编辑，10% 一开始任务就已部分完成，7% 多画或少画了手臂部件，1% 让被操作物体偏离路径。以下都是同一次运行中真实被拒的渲染。",
"Finding · the prompt must match what the camera sees": "发现 · 提示词必须与相机看到的一致",
"Describing an arm the camera never sees makes the generator draw it": "描述一条相机看不到的手臂，生成器就会把它画出来",
"RoboTwin head cameras see only one arm of a two-arm robot in <b>981 of 1,500</b> sources. With both arms in the robot description, H3 adds the missing arm — often a smeared ghost at the image border that follows no recorded action. Such renders are wrong labels, yet they <b>pass every preservation check</b>, because keypoint checks score only points visible in the source. ManyWorlds derives the description from per-arm keypoint visibility; with the same seed and edit the ghost disappears.": "在 <b>1,500 个中的 981 个</b> RoboTwin 源里，头部相机只能看到双臂机器人的一条手臂。若机器人描述中写了两条手臂，H3 会补画缺失的那条——通常是画面边缘一个模糊的幽灵手臂，不跟随任何录制动作。这类渲染是错误标签，却<b>能通过所有保持性检查</b>，因为关键点检查只对源视频中可见的点打分。ManyWorlds 根据每条手臂的关键点可见性生成描述；在相同种子和编辑下，幽灵手臂消失。",
"Figure from the paper. Top: source; middle: both arms described; bottom: visible arm only (same seed and edit).": "论文中的图。上：源视频；中：描述两条手臂；下：只描述可见手臂（相同种子与编辑）。",
"Robot description · old": "机器人描述 · 旧",
"Robot description · visibility-aware": "机器人描述 · 按可见性",
"Both arms described": "描述两条手臂",
"Visible arm only": "只描述可见手臂",
"Source (sim)": "源（仿真）",
"Robot-only rendering": "仅机器人渲染",
"Preservation": "保持",
"Transf.": "变换",
"Real-vs-sim style (not gated)": "真实-仿真风格（不把关）",
"Model": "模型",
"Class": "类型",
"Cov.": "覆盖",
"Mask IoU↑": "掩码 IoU↑",
"Contact F1↑": "接触 F1↑",
"Pres.↑": "保持↑",
"Pass↑": "通过↑",
"Source-video track (200 units)": "源视频轨道（200 个单元）",
"Action track (robot-only rendering, 99 units)": "动作轨道（仅机器人渲染，99 个单元）",
"Unedited source": "未编辑的源",
"No tested generator leads on preservation, editing and real-footage style": "没有一个受测生成器能在保持、编辑和真实画面风格上同时领先",
"Cosmos-Transfer2.5 preserves best (0.85 pass vs. 0.67 for H3; −0.18, CI [−0.26, −0.10]) partly by not editing; with the edit check H3 has the highest pass rate (0.63 vs. 0.43; +0.21, CI [0.14, 0.28]); RoboTransfer scores highest on the real-vs-sim style score but loses the robot (mask IoU 0.06).": "Cosmos-Transfer2.5 保持得最好（通过率 0.85，H3 为 0.67；−0.18，CI [−0.26, −0.10]），部分原因是它不做编辑；加上编辑检查后 H3 最可用（0.63 对 0.43；+0.21，CI [0.14, 0.28]）；RoboTransfer 看起来最真实，但丢失了机器人（掩码 IoU 0.06）。",
"A robot-finetuned system follows the motion better but rarely edits": "机器人微调系统更能跟住运动，但很少完成编辑（端点比较，非因果）",
"The action track is not usable yet": "动作轨道目前还不可用",
"Without source frames the generator invents the scene: H3 and Cosmos-Predict2 fail the camera check on 97 and 83 of 99 units; on the dataset pilot only 2% of H3 action-track outputs pass, vs. 62% in the source-video track.": "没有源帧时生成器会自己编造场景：H3 和 Cosmos-Predict2 在 99 个单元中分别有 97 和 83 个未通过相机检查；在数据集试点上，H3 动作轨道输出只有 2% 通过，而源视频轨道为 62%。",
"Distillation keeps quality at 6.8× the speed": "蒸馏在 6.8 倍速度下保持质量",
"4-step H3-turbo vs. the 40-step official model: usable +4.7 points (CI [−1.6, +12.5], 64 units), keypoint failures 23% → 16%; released pairs per GPU-hour 1.1 → 8.0 on the same units.": "4 步 H3-turbo 对比 40 步官方模型：可用率 +4.7 个百分点（CI [−1.6, +12.5]，64 个单元），关键点失败率 23% → 16%；同一批单元上每 GPU 小时发布数 1.1 → 8.5。",
"Orderings are robust to thresholds": "排序对阈值稳健",
"Cosmos-Transfer2.5 leads without the edit check and H3 with it for every PCK bar from 0.50 to 0.75, object bar from 0.2 to 0.4, and edit bar from 0.3 to 0.9.": "在 PCK 阈值 0.50–0.75、物体阈值 0.2–0.4、编辑阈值 0.3–0.9 的所有取值下，不加编辑检查时 Cosmos-Transfer2.5 领先，加上后 H3 领先。",
"Action track": "动作轨道",
"Mask IoU": "掩码 IoU",
"Pres.": "保持",
"Pass": "通过",
"H3 (frozen)": "H3（冻结）",
"Δ robot FT": "Δ 机器人微调",
"Δ general model": "Δ 通用模型",
"Shared-floor comparison on the 118 RoboCasa units all three action-track models render (98 sources). Both gains are paired differences from the base model, which cannot read the robot rendering.": "在三个动作轨道模型都能渲染的 118 个 RoboCasa 单元（98 个源）上的同底对比。两项增益都是相对基座模型的配对差值，基座模型无法读取机器人渲染。",
"Throughput: official vs. turbo": "吞吐：官方版 vs. turbo",
"s / unit": "秒 / 单元",
"Units / GPU-h": "单元 / GPU 小时",
"Released / GPU-h": "发布 / GPU 小时",
"H3 official (40 steps)": "H3 官方（40 步）",
"H3 turbo (4 steps)": "H3 turbo（4 步）",
"H3 turbo (production)": "H3 turbo（生产）",
"Throughput on one GPU, including verification. Top rows: the same 72 units (48 simulated, 24 real) rendered by both models with the same seed and prompt; 51 s render + 59 s verification per unit for turbo (pass there: gate without the edit and brightness checks, 64 units with both renders scored). Production row: FlashAttention-4, full gate, measured over every render attempt of the 129,272 requests; s / unit and units / GPU-h per attempt, pass is the final release rate. Production accounting: 141,525 attempts (12,253 seed retries and re-renders), 4,508.6 measured GPU-hours (2,349.9 rendering with source preparation, 2,158.7 verification); 80,894 / 4,508.6 = 17.9 released pairs per GPU-hour.": "单张 GPU 上的吞吐，含验证。上两行：两个模型用相同种子和提示词渲染的同一批 72 个单元（48 个仿真、24 个真机）；turbo 每单元渲染 51 秒 + 验证 59 秒（此处“可用”指不含编辑与亮度检查的 gate，两模型均有评分的 64 个单元）。生产行：FlashAttention-4、完整 gate，按 129,272 个请求的每次渲染尝试实测；秒 / 单元与单元 / GPU 小时按尝试计，“可用”为最终发布率。生产核算：141,525 次尝试（12,253 次种子重试与重渲染），实测 4,508.6 GPU 小时（渲染含源数据准备 2,349.9，验证 2,158.7）；80,894 / 4,508.6 = 每 GPU 小时 17.9 条发布样本。",
"Each was found by inspecting renders that passed or failed, not by tuning a score. Failures are stochastic (PCK of two generations of the same clip correlates at only 0.23), so ManyWorlds re-renders rather than restricts; a preservation-only gate rewards doing nothing, so every family is gated on the edit.": "每一项都是通过检查通过或失败的渲染发现的，而不是靠调分数。失败是随机的（同一片段两次生成的 PCK 相关性只有 0.23），因此 ManyWorlds 选择重渲染而不是收紧限制；只看保持性的 gate 会奖励什么都不做，因此每个类别都对编辑把关。",
"Choice": "选择",
"Naive default and its failure": "朴素默认做法及其失败",
"Effect": "效果",
"<b>Describe visible arms only</b>": "<b>只描述可见手臂</b>",
"All arms described: the unseen arm is drawn": "描述所有手臂：看不见的手臂被画出来",
"981 / 1,500 RoboTwin sources affected; same seed: ghost arm 4/5 → 1/5; accepted by the historical rule: 2.8% (model labels); gated in the extended checks": "981 / 1,500 个 RoboTwin 源受影响；同一种子下幽灵手臂从 4/5 降到 1/5；历史规则接受的视频中占 2.8%（模型标注）；在扩展检查中开始门控",
"<b>Resample the seed</b>": "<b>重新采样种子</b>",
"Trim long clips: failures are not length-driven": "裁短长片段：失败并非由长度导致",
"Trim 16 → 22 / 41; two seeds 30 / 41; PCK corr. 0.23 across seeds": "裁短 16 → 22 / 41；两个种子 30 / 41；不同种子间 PCK 相关性 0.23",
"<b>Gate the edit</b>": "<b>对编辑把关</b>",
"Preservation only: copies of the source pass": "只看保持：源视频的复制也能通过",
"13 / 18 mild lighting edits unchanged; pilot 253 → 230 / 304": "18 个轻度光照编辑中 13 个没有变化；试点 253 → 230 / 304",
"<b>Tracker-ceiling PCK</b>": "<b>以跟踪器上限归一的 PCK</b>",
"Fixed PCK: rejects sources the tracker cannot follow": "固定 PCK：会拒绝跟踪器本身跟不住的源",
"Pilot 63.5 → 69.4%; flipped units usable (6 / 6)": "试点 63.5 → 69.4%；翻转的单元均可用（6 / 6）",
"<b>Realism prompt</b>": "<b>真实感提示词</b>",
"“Change only X”: keeps the CG look": "“只改 X”：保留了 CG 质感",
"Realism +0.06, fidelity unchanged (48 units)": "真实感 +0.06，保真度不变（48 个单元）",
"<b>Gate-only verifier</b>": "<b>只跑把关项的验证器</b>",
"Full report metrics at release time": "发布时计算全部报告指标",
"1.7× faster, 48 / 48 decisions identical": "快 1.7 倍，48 / 48 个决定完全一致",
"Format: LeRobot v2.1": "格式：LeRobot v2.1",
"One dataset per action space, one episode per pair, plus a converter to robomimic-style HDF5. Each generated frame maps to its source frame; the episode stores the recorded actions and states at that frame with the original timestamp (for state-only sources — RoboTwin, ARX5, RH20T — the action is the next state).": "每个动作空间一个数据集，每对样本一个 episode，并附带转换到 robomimic 风格 HDF5 的工具。每个生成帧对应其源帧；episode 在该帧存储录制的动作与状态及原始时间戳（对只有状态的源——RoboTwin、ARX5、RH20T——动作取下一时刻的状态）。",
"Compared with existing data": "与已有数据对比",
"Traj.": "轨迹",
"Emb.": "具身",
"Sim / Real": "仿真 / 真机",
"Visual var.": "视觉变化",
"per sample": "逐样本",
"1 / traj.": "1 / 轨迹",
"S / R": "仿真 / 真机",
"R": "真机",
"Comparison with robot video-action datasets (rows with complete entries in the paper's table). Visual var.: distinct appearances per recorded trajectory (ManyWorlds: released pairs per trajectory with a release, up to 26 requested). Verified: every sample passes automatic checks against the recorded action; held-out precision is reported, and model judges call 16–20% of released pairs unusable.": "与机器人视频–动作数据集的对比（论文表中条目完整的行）。视觉变化：每条录制轨迹对应的不同外观数（ManyWorlds：有发布的每条轨迹的发布样本数，最多请求 26 个）。已验证：每个样本都通过了与录制动作比对的自动检查；报告了留出精度，模型评判者认为 16–20% 的发布样本不可用。",
"Check coverage and release tiers": "检查覆盖率与发布分层",
"Not every check applies to every pair. All checks are scored on 78.5% of released pairs; the other 21.5% skip a check whose source annotation failed (mostly the object check) or score motion with the fallback check. Strict pairs (25.9%) also lie inside the motion check's validated domain; on the fresh tests they are judged unusable less often than all-check non-strict pairs.": "并非每项检查都适用于每个样本对。78.5% 的发布样本对全部检查都有评分；其余 21.5% 跳过了源标注失败的检查（主要是物体检查）或用后备检查评估运动。严格分层（25.9%）还要求落在运动检查的验证适用域内；在全新测试上，它们被判为不可用的比例低于全部检查但非严格的样本对。",
"Released": "已发布",
"All checks %": "全部检查 %",
"Strict %": "严格分层 %",
"Citation": "引用",
"Copy": "复制",
"Families": "类别流程",
"Six families, one pipeline": "六个类别，一条流水线",
"Every family runs through the same generator and the same gated checks of the release rule. What differs is what the request changes, what must stay, where the request comes from, and which check rejects most often.": "每个类别都经过同一个生成器和发布规则 的同样门控检查。不同之处在于请求改变什么、什么必须保持、请求从哪里来，以及哪项检查最常拒绝。",
"video, actions, robot and object geometry": "视频、动作、机器人与物体几何",
"Request": "请求",
"family, strength, edit text, yes/no question": "类别、强度、编辑文本、是/否问题",
"source-video track, frozen": "源视频轨道，冻结模型",
"Release": "发布",
"render + the recorded actions": "渲染结果 + 录制动作",
"<b>Planner</b> · Qwen3.8-27B — adapts a library request to the first frame, or proposes an object swap; never rejects": "<b>规划器</b> · Qwen3.8-27B —— 把库中的请求适配到首帧，或提出物体替换；从不拒绝样本",
"<b>Edit judge</b> · Qwen3-VL-32B — answers the yes/no question on source and render side by side; can reject": "<b>编辑评判</b> · Qwen3-VL-32B —— 并排查看源视频与渲染结果，回答是/否问题；可以拒绝样本",
"Library or adapted<span class=\"vb plan\">plan</span>": "库或适配<span class=\"vb plan\">plan</span>",
"Tables or swap planner<span class=\"vb plan\">plan</span>": "查表或替换规划<span class=\"vb plan\">plan</span>",
"Camera": "相机",
"Robot motion": "机器人运动",
"Edit": "编辑",
"Edit<span class=\"vb judge\">judge</span>": "编辑<span class=\"vb judge\">judge</span>",
"What changes": "改变什么",
"What must stay": "什么必须保持",
"Where the request comes from": "请求从哪里来",
"Which check bites": "哪项检查起作用",
"The walls and backdrop, the room around the work surface, or the whole environment.": "墙面与背景、工作台周围的房间，或整个环境。",
"<b>a</b> walls and backdrop repainted (e.g. forest-green matte paint)": "<b>a</b> 重新粉刷墙面与背景（如森林绿哑光漆）",
"<b>b</b> different room around the same work surface (red-brick farmhouse, home library)": "<b>b</b> 同一工作台周围换成另一个房间（红砖农舍、家庭书房）",
"<b>c</b> different environment (industrial workshop, garden patio, restaurant kitchen)": "<b>c</b> 换成另一个环境（工业车间、花园露台、餐厅厨房）",
"The work surface keeps its position and shape; robot, manipulated object, contacts and camera stay as recorded.": "工作台保持位置与形状；机器人、被操作物体、接触和相机都与录制一致。",
"A library entry, or one the planner adapts to the first frame (28% of scene units).": "库中条目，或由规划器适配到首帧的条目（28% 的场景单元）。",
"Camera. The generator often redraws the background from a slightly different viewpoint, usually with the robot motion check failing too. Large repaints leave fewer than half of the SIFT matches, so the camera check falls back to ECC on gradient images (32% of scene renders).": "相机。生成器常从略微不同的视角重画背景，通常机器人运动检查也同时失败。大面积重绘后 SIFT 匹配不足一半，相机检查改用梯度图上的 ECC（32% 的场景渲染）。",
"The light: a warm or cool tint, a hard directional light, or a night scene lit by one lamp.": "光照：暖色或冷色调、强方向光，或由一盏灯照亮的夜景。",
"<b>a</b> slight warm, cool or pink tint, brightness almost unchanged": "<b>a</b> 轻微的暖、冷或粉色调，亮度几乎不变",
"<b>b</b> hard directional light (low sun, window blinds, side spotlight)": "<b>b</b> 强方向光（低角度阳光、百叶窗、侧面聚光灯）",
"<b>c</b> dim night scene lit by a single lamp": "<b>c</b> 由一盏灯照亮的昏暗夜景",
"Geometry, materials and every pose; the robot and the objects it handles stay visible.": "几何、材质与所有位姿；机器人及其操作的物体保持可见。",
"A library entry, or one the planner adapts to the first frame (27% of lighting units).": "库中条目，或由规划器适配到首帧的条目（27% 的光照单元）。",
"Edit. Mild tints often come out unchanged: most rejected mild renders fail the edit check. Dark renders pass only if the robot stays readable.": "编辑。轻微色调常常渲染不出变化：被拒的轻度渲染大多未通过编辑检查。暗渲染只有在机器人仍然清晰可辨时才能通过。",
"Surface materials: the work surface, then also cabinet fronts or table sides, then every static surface.": "表面材质：先是工作台，再加上柜门或桌侧，最后是所有静态表面。",
"<b>a</b> work surface only (light oak, green marble)": "<b>a</b> 仅工作台（浅色橡木、绿色大理石）",
"<b>b</b> work surface and cabinet fronts or table sides": "<b>b</b> 工作台以及柜门或桌侧",
"<b>c</b> every static surface": "<b>c</b> 所有静态表面",
"Objects the robot handles keep their look; no surface moves.": "机器人操作的物体保持原样；任何表面都不移动。",
"A library entry, or one the planner adapts to the first frame (23% of material units).": "库中条目，或由规划器适配到首帧的条目（23% 的材质单元）。",
"Added still items: one small item far from the task, three at the edges of the work surface, or many around the task.": "添加静止物品：远离任务的一个小物品、工作台边缘的三个物品，或任务周围的许多物品。",
"<b>a</b> one small object far from the robot and the task path": "<b>a</b> 远离机器人和任务路径的一个小物体",
"<b>b</b> three everyday objects at the far edges of the work surface": "<b>b</b> 工作台远端边缘的三个日常物品",
"<b>c</b> many objects on the free work surface and in the background": "<b>c</b> 空闲工作台和背景中的许多物体",
"The task area, the manipulated object and its path stay clear; added items never touch the robot and never move.": "任务区域、被操作物体及其路径保持空旷；添加的物品从不接触机器人，也从不移动。",
"A library entry, or one the planner adapts to the first frame (25% of distractor units).": "库中条目，或由规划器适配到首帧的条目（25% 的干扰物单元）。",
"Robot motion. Renders with added items are rejected by the robot motion check far more often than by the object check (2% of rejects), although an added item could in principle be mistaken for the manipulated object.": "机器人运动。添加物品的渲染被机器人运动检查拒绝的频率远高于物体检查（占拒绝的 3%），尽管添加的物品原则上可能被误认为被操作物体。",
"The robot's look: shell color, a paint scheme, or a different material (wood, copper, gold).": "机器人外观：外壳颜色、涂装方案，或另一种材质（木、铜、金）。",
"<b>a</b> new matte color of the outer shells": "<b>a</b> 外壳换成新的哑光颜色",
"<b>b</b> new paint finish (gloss, two-tone, stripes)": "<b>b</b> 新的涂装（亮面、双色、条纹）",
"<b>c</b> new material (wood, copper, gold), geometry fixed": "<b>c</b> 新材质（木、铜、金），几何不变",
"Shape, joints, gripper and motion.": "形状、关节、夹爪与运动。",
"A library entry, or one the planner adapts to the first frame (29% of robot-appearance units).": "库中条目，或由规划器适配到首帧的条目（29% 的机器人外观单元）。",
"The manipulated object: a new color, a new material, or a different object of the same size and grasp.": "被操作物体：新颜色、新材质，或尺寸与抓取方式相同的另一物体。",
"<b>a</b> new color, ≥ 60° in hue from the source": "<b>a</b> 新颜色，色相与源相差 ≥ 60°",
"<b>b</b> new material (steel, oak, glazed porcelain)": "<b>b</b> 新材质（钢、橡木、釉面瓷）",
"<b>c</b> different category, size ratio within 0.8–1.25": "<b>c</b> 不同类别，尺寸比在 0.8–1.25 之内",
"Size, grasp and position in every frame; nothing else in the scene changes.": "每一帧的尺寸、抓取与位置；场景中其他一切不变。",
"Color and material from fixed tables; swaps from the planner (23% of object units), kept only if they pass the synonymy, blocklist, grasp-type and size checks.": "颜色与材质来自固定表；替换来自规划器（23% 的物体单元），且只有通过同义词、黑名单、抓取类型和尺寸检查才保留。",
"Edit. Small object edits need p_yes ≥ 0.93 instead of 0.5. For a swap the object check tracks the new object from its own mask in the render, compared with the source path up to a constant offset.": "编辑。小物体编辑要求 p_yes ≥ 0.93，而不是 0.5。对替换，物体检查用渲染中新物体自身的掩码跟踪它，并与源路径在去除常数偏移后比较。",
"Share of rejected renders of the family that fail each check (a render can fail several). The release rule on all 129,272 requests.": "该类别被拒渲染中未通过各项检查的比例（一个渲染可同时未通过多项）。发布规则，覆盖全部 129,272 个请求。",
"Ablations": "消融实验",
"What each component of the pipeline contributes": "流水线中每个组件的作用",
"Each ablation asks one question about a pipeline component and answers it on production units, known-answer reference videos, or the 120 model-labeled videos (Claude Opus 5.5). Production numbers come from a historical snapshot (basic checks with motion rescue), so they describe those checks, not the released rule.": "每项消融针对流水线的一个组件提出一个问题，并在生产单元、答案已知的参考视频或 120 个模型标注视频（Claude Opus 5.5）上回答。生产数字来自一份历史快照（基础检查 + 运动补救），因此描述的是这些检查，而不是最终发布规则。",
"Verifier checks, one at a time": "逐项考察验证器检查",
"Question": "问题",
"Setup": "设置",
"Result": "结果",
"Takeaway": "结论",
"Does each gated check catch failures the others miss?": "每项门控检查是否能发现其他检查漏掉的失败？",
"Without the motion check, gross motion errors (8 cm offsets, 0.3 time warps) are rejected at 9% instead of 60%, and 12.4 points more units are released. Without the camera check, 8 instead of 2 of 29 unusable videos pass. The edit check removes 5.3 points of production units: copies and missing edits. The object check (0.3 points) and the exposure floor (0.2) are nearly inactive.": "去掉运动检查后，严重运动错误（8 cm 偏移、0.3 时间扭曲）的拒绝率从 60% 降到 9%，发布的单元多出 12.4 个百分点。去掉相机检查后，29 个不可用视频中被接受的从 2 个增加到 8 个。编辑检查剔除 5.3 个百分点的生产单元：复制与缺失的编辑。物体检查（0.3 个百分点）和曝光下限（0.2）在生产中几乎不起作用。",
"Each check covers failures no other check sees. The checks add coverage of reference errors and copies, not agreement with the labels: the camera check alone agrees with the annotator on 90% of videos, the full rule on 83%.": "每项检查都覆盖其他检查看不到的失败。这些检查增加的是对参考错误和复制的覆盖，而不是与标注的一致性：仅用相机检查时与标注者一致的比例为 90%，完整规则为 83%。",
"Rule": "规则",
"Release %": "发布率 %",
"Gross motion rej. %": "严重运动错误拒绝 %",
"Object neg. rej. %": "物体负样本拒绝 %",
"Label agree %": "与标注一致 %",
"Unusable acc.": "不可用被接受",
"Full rule": "完整规则",
"− camera": "− 相机",
"− motion": "− 运动",
"− object": "− 物体",
"− edit": "− 编辑",
"− exposure": "− 曝光",
"− motion rescue": "− 运动复核",
"Only camera": "仅相机",
"Threshold sensitivity": "阈值敏感性",
"How much do the release bars matter?": "发布阈值有多重要？",
"Move each bar with the others fixed and track reference rejection, usable videos kept, unusable videos rejected, and production release.": "固定其他阈值，逐一移动每个阈值，跟踪参考视频的拒绝率、保留的可用视频、拒绝的不可用视频以及生产发布率。",
"The motion bar sits where gross-error rejection still rises (36%, 60%, 78% at 0.50, 0.67, 0.80) and before release falls steeply (77.0%, 71.1%, 62.9%). An object bar of 0.10 instead of 0.30 doubles object-negative rejection (6.9% → 13.1%) for 1.2 points of release. Edit scores are bimodal: release is flat for bars from 0.3 to 0.9. A camera bar of 0.02 rejects all 320 synthetic geometric perturbations and 0.10 none, but 0.10 keeps 80% instead of 75% of usable videos.": "运动阈值位于严重错误拒绝率仍在上升之处（阈值 0.50、0.67、0.80 时分别为 36%、60%、78%），且在发布率急剧下降之前（77.0%、71.1%、62.9%）。物体阈值从 0.30 改为 0.10 会使物体负样本的拒绝率翻倍（6.9% → 13.1%），代价是发布率下降 1.2 个百分点。编辑分数呈双峰分布：阈值在 0.3 到 0.9 之间时发布率不变。相机阈值 0.02 会拒绝全部 320 个合成几何扰动，0.10 一个也不拒绝，但 0.10 保留 80% 而非 75% 的可用视频。",
"The camera and object bars are loose by design and catch only failures visible to the eye; the motion bar is where release is traded for safety.": "相机与物体阈值有意放宽，只捕捉肉眼可见的失败；运动阈值才是在发布率与安全性之间做取舍的地方。",
"<b>Threshold sensitivity.</b> Each release bar is moved with the others fixed (vertical line: released bar). Reference positives pass and negatives rejected, usable kept and unusable rejected on the 120 model labels (Claude Opus 5.5), and production release.": "<b>阈值敏感性。</b>固定其他阈值，逐一移动每个发布阈值（竖线：实际采用的阈值）。曲线为参考正样本通过率与负样本拒绝率、120 个标注视频上可用视频的保留率与不可用视频的拒绝率，以及生产发布率。",
"Request source: library vs. VLM-adapted": "请求来源：请求库 vs. VLM 改写",
"Do requests adapted to the first frame by a VLM cost usability?": "由 VLM 按首帧改写的请求会损失可用性吗？",
"30% of the appearance units are routed to the planner by hash rank, which is quasi-random; 12% of those fall back to the library text after the deterministic re-check. Routed units are compared with library units (intent-to-treat).": "30% 的外观类单元按哈希排序（准随机）分配给规划器；其中 12% 在确定性复查后回退为请求库文本。比较分配给规划器的单元与请求库单元（意向性分析）。",
"The edit check passes 1.8 points less often (CI −2.4 to −1.1), mostly for lighting (76.1% vs. 81.9%), where adapted requests name specific light sources. Release is unchanged: −0.9 points (CI −2.1 to +0.3). The object-swap planner's proposal is rejected for 41% of sources, which are skipped.": "编辑检查的通过率低 1.8 个百分点（CI −2.4 至 −1.1），主要来自光照（76.1% vs. 81.9%），改写后的光照请求会点名具体光源。发布率不变：−0.9 个百分点（CI −2.1 至 +0.3）。物体替换规划器对 41% 的源给出的提议被拒绝，这些源被跳过。",
"Requests (5 appearance families)": "请求（5 个外观类别）",
"Units": "单元数",
"Edit pass %, seed 0": "编辑通过率 %（种子 0）",
"Released %": "发布率 %",
"Library": "请求库",
"VLM-adapted": "VLM 改写",
"Routed to the VLM (intent-to-treat)": "分配给 VLM（意向性分析）",
"Difference, intent-to-treat": "差值（意向性分析）",
"Edit judge: Qwen3-VL-32B vs. Qwen3.8-27B": "编辑评判：Qwen3-VL-32B vs. Qwen3.8-27B",
"Is a stronger general VLM a better edit judge?": "更强的通用 VLM 是更好的编辑评判者吗？",
"Replace Qwen3-VL-32B by Qwen3.8-27B (thinking off) with the same six side-by-side frame pairs, prompt and p_yes readout. Re-scoring 600 production units with Qwen3-VL-32B reproduces all 600 decisions.": "用 Qwen3.8-27B（关闭思考）替换 Qwen3-VL-32B，使用相同的六对并排帧、提示词和 p_yes 读出。用 Qwen3-VL-32B 重新评分 600 个生产单元，600 个决定全部复现。",
"Qwen3.8-27B separates the edit labels worse (AUROC 0.83 vs. 0.93 on 36 object units; the intervals overlap). At the frozen bars it flips 7.5% of seed-0 release decisions (141 of 151 toward rejection), mostly object edits that rarely reach the 0.93 bar, and lowers seed-0 acceptance from 66.3% to 59.8%.": "Qwen3.8-27B 对编辑标注的区分更差（36 个物体单元上 AUROC 0.83 vs. 0.93；置信区间重叠）。在冻结的阈值下，它会翻转 7.5% 的种子 0 发布决定（151 个中 141 个变为拒绝），主要是很少达到 0.93 阈值的物体编辑，并使种子 0 的接受率从 66.3% 降到 59.8%。",
"The edit judge stays Qwen3-VL-32B; switching would need new edit labels and re-scoring every attempt. Qwen3.8-27B keeps the planning roles, whose outputs pass deterministic checks.": "编辑评判保持 Qwen3-VL-32B；换模型需要新的编辑标注并重新给每次尝试打分。Qwen3.8-27B 继续承担规划角色，其输出会经过确定性检查。",
"Set": "评测集",
"Decisions agree": "决定一致",
"Object pilot (edit visibly applied)": "物体试点（编辑是否可见）",
"Other generators": "其他生成器",
"Production sample, seed 0": "生产样本（种子 0）",
"Frame pairs shown to the edit judge": "编辑评判看到的帧对数",
"How many side-by-side frame pairs does the edit judge need?": "编辑评判需要多少对并排帧？",
"6 (used)": "6（采用）",
"Reference-set size and threshold uncertainty": "参考集规模与阈值不确定性",
"How uncertain is the motion bar, given small calibration pools?": "校准样本池较小时，运动阈值有多不确定？",
"Re-freeze the bar with the same rule on random subsets of one calibration pool, or on bootstrap resamples of all pools (500 draws each).": "用相同规则在单个校准池的随机子集上，或在所有池的自助重采样上重新确定阈值（各 500 次）。",
"The edited positives never bind: all 118 pass at 0.67, so halving them leaves the bar unchanged. The bar is set by the 90% pass constraint on the 75 usable labeled videos; its 95% range (0.48–0.72) corresponds to 69–77% production release.": "编辑正样本从不起约束作用：118 个全部在 0.67 处通过，因此减半不改变阈值。阈值由 75 个可用标注视频上 90% 通过的约束决定；其 95% 区间（0.48–0.72）对应 69–77% 的生产发布率。",
"This range is the threshold uncertainty of the release rate; more labeled generated videos, not more replays, would narrow it.": "这个区间就是发布率的阈值不确定性；要缩小它，需要更多视觉标注，而不是更多回放视频。",
"Resampled pool": "重采样的样本池",
"Motion bar, median [95%]": "运动阈值，中位数 [95%]",
"Release over the range %": "区间内发布率 %",
"Edited positives, 50%": "编辑正样本，50%",
"Usable labeled videos, 50%": "可用标注视频，50%",
"Usable labeled videos, 75%": "可用标注视频，75%",
"All pools, bootstrap": "所有样本池，自助法",
"Seed retries": "种子重试",
"How many seeds are worth rendering?": "渲染几个种子才值得？",
"A new seed is rendered only for units not yet released, on the 25,225 non-risky production units.": "只对尚未发布的单元渲染新种子，基于 25,225 个非高风险生产单元。",
"The first retry adds 5.0 points. Retried units are released at a third of the seed-0 rate (24% vs. 68%), so failures concentrate on hard sources; a second retry releases 4 of 40 units.": "第一次重试增加 5.0 个百分点。重试单元的发布率只有种子 0 的三分之一（24% vs. 68%），说明失败集中在困难的源上；第二次重试在 40 个单元中只发布 4 个。",
"One retry pays off; a third seed does not.": "一次重试是值得的；第三个种子不值得。",
"Seed 0": "种子 0",
"+ one retry": "+ 一次重试",
"+ second retry": "+ 第二次重试",
"Motion %": "运动 %",
"Temporal %": "时序 %",
"Ghost %": "幽灵部件 %",
"Visibility %": "可见性 %",
"Policy check": "策略验证",
"Source datasets, simulated and real": "源数据集：仿真与真机",
"embodiments, simulated and real": "种本体，涵盖仿真与真机",
"<b>ManyWorlds</b>robot learning · video generation · data": "<b>ManyWorlds</b>机器人学习 · 视频生成 · 数据",
"Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering": "用质量感知的生成式重渲染扩展机器人视频–动作数据",
"Author list to be announced": "作者名单即将公布",
"human-judged action-incompatible rate, unverified → verified": "人工判定的动作不兼容率，未验证 → 已验证",
"verified video–action pairs": "已验证的视频–动作对",
"source demonstrations": "源示教",
"Per-sample verification, not a better-looking generator, lets generated robot data scale": "让生成的机器人数据得以规模化的是逐样本验证，而不是看起来更好的生成器",
"Four modules shared by every source, family and generator: an <b>Evidence Extractor</b>, a <b>Proposer</b>, a frozen <b>Generator</b> and a <b>Verifier</b>. Robot-specific information enters only through the Proposer and the Verifier, so the Generator can be exchanged. No generator is trained on robot data; adding an embodiment needs only a source adapter.": "所有数据源、编辑类别和生成器共用四个模块：<b>Evidence Extractor</b>、<b>Proposer</b>、冻结的 <b>Generator</b> 和 <b>Verifier</b>。与机器人相关的信息只经由 Proposer 和 Verifier 进入，因此 Generator 可以替换。没有任何生成器在机器人数据上训练；接入新本体只需一个数据源适配器。",
"<b>ManyWorlds releases a re-rendering only if every applicable check against its source passes.</b> One real Google Robot demonstration. (a) The Evidence Extractor segments the robot and object and tracks keypoints in the source video; this evidence conditions the Proposer and is the Verifier's reference. (b) The Proposer writes edit requests (one example per family) that keep camera, motion, timing and contacts. (c) The frozen Generator renders a candidate from the source video and the request; the recorded actions bypass generation unchanged. (d) The Verifier compares each candidate with its source using the preservation checks and the edit check. Four candidates pass all eight checks (blue: source gripper path); the scene render moved the camera and the lighting render changed nothing visible. A rejected candidate gets bounded new-seed retries and is otherwise discarded; missing evidence never counts as a pass. <span class=\"muted\">(Paper Fig. 2.)</span>": "<b>只有对照源视频的每项适用检查都通过，ManyWorlds 才发布一个重渲染。</b>一条真实的 Google Robot 示教。(a) Evidence Extractor 在源视频中分割机器人和物体并跟踪关键点；这些证据为 Proposer 提供条件，也是 Verifier 的参照。(b) Proposer 写出保持相机、动作、时序和接触不变的编辑请求（每个类别一个例子）。(c) 冻结的 Generator 根据源视频和请求渲染候选；录制动作绕过生成、原样保留。(d) Verifier 用保持性检查和编辑检查把每个候选与源视频比较。四个候选通过了全部八项检查（蓝线：源视频中的夹爪轨迹）；场景渲染移动了相机，光照渲染没有可见变化。被拒候选可在有限次数内换种子重试，否则丢弃；缺失的证据从不算作通过。<span class=\"muted\">（论文图 2。）</span>",
"Runs once per demonstration and keeps the RGB video, recorded actions, frame indices and robot/object state. Calibrated recordings and simulators supply projections; otherwise SAM 3.1 segments the robot and the manipulated object (SAM 2.1 propagation as fallback) and CoWTracker tracks robot keypoints. Every signal carries its visibility, so real and simulated sources share one release interface.": "每条示教只运行一次，保留 RGB 视频、录制动作、帧索引以及机器人/物体状态。有标定的录制和仿真器直接提供投影；否则由 SAM 3.1 分割机器人和被操作物体（SAM 2.1 传播作为后备），CoWTracker 跟踪机器人关键点。每个信号都带有可见性信息，因此真机与仿真数据源共用同一个发布接口。",
"A frozen, four-step distilled <b>MiniMax-H3-turbo</b> reads the source RGB video and the edit text; the recorded actions bypass generation and remain the labels. No robot-specific fine-tuning. The Verifier chose this backbone, its source-video input and its step count. A rejected candidate gets up to two new seeds.": "冻结的四步蒸馏 <b>MiniMax-H3-turbo</b> 读取源 RGB 视频和编辑文本；录制动作绕过生成，仍作为训练标签。没有针对机器人的微调。这个骨干模型、它的源视频输入方式和步数都是由 Verifier 选出的。被拒候选最多换两个新种子重试。",
"Camera, robot-motion, object, ghost-part, start-state, temporal and exposure checks test preservation against the source; a side-by-side VLM checks that the edit was done. A candidate is released only if every applicable check passes, and missing evidence never counts as a pass. Robot-mask IoU, contact, background drift and a real-vs-sim style score are stored with every pair.": "相机、机器人运动、物体、幽灵部件、起始状态、时序和曝光检查与源视频比对保持性；并排比较的 VLM 检查编辑是否完成。只有每项适用检查都通过的候选才会发布，缺失的证据从不算作通过。机器人掩码 IoU、接触、背景漂移和真实-仿真风格分数随每对样本保存。",
"Compositional edits": "组合编辑",
"A request can change two or three families at once. 11,689 such requests were rendered and 6,396 released under the same checks. They are not a seventh family.": "一个请求可以同时改变两到三个类别。共渲染了 11,689 个这样的请求，在同样的检查下发布 6,396 个。它们不是第七个类别。",
"Human audit": "人工审核",
"On sources disjoint from development, reviewers answer four fixed questions per video: action compatibility, start-state leakage, edit completion and overall usability. A primary reviewer labels 100 stratified videos, 60 of them verified, and a second reviewer independently labels 40. With design weights, the action-incompatible rate falls from <b>23.9%</b> for unverified candidates to <b>3.3%</b> for verified ones, and overall unusability from 21.3% to 7.2%. Reviewers agree closely on action compatibility (κ = 0.92) but not on edit completion or overall usability (κ = 0.26); 10.6% of verified videos remain strictly incomplete edits.": "在与开发阶段不相交的数据源上，审核者对每个视频回答四个固定问题：动作兼容性、起始状态泄漏、编辑完成度和整体可用性。一位主审核者标注 100 个分层抽样视频（其中 60 个已验证），另一位审核者独立标注 40 个。按设计权重计算，动作不兼容率从未验证候选的 <b>23.9%</b> 降到已验证样本的 <b>3.3%</b>，整体不可用率从 21.3% 降到 7.2%。两位审核者在动作兼容性上高度一致（κ = 0.92），但在编辑完成度和整体可用性上一致性较低（κ = 0.26）；按严格标准，10.6% 的已验证视频仍属编辑未完成。",
"Model audit: held-out precision and coverage": "模型审核：留出测试上的精度与覆盖率",
"<b>129,272</b> requests (six families × up to three strengths, plus compositional edits)": "<b>129,272</b> 个请求（六个类别 × 最多三个强度，外加组合编辑）",
"Which generator?": "选哪个生成器？",
"The most realistic-looking generator is among the least usable": "看起来最真实的生成器反而几乎最不可用",
"The Generator is exchangeable, so the Verifier chooses it rather than the eye. Four systems render the same 200 RoboCasa source/request units from their native inputs: the robot-trained RoboTransfer looks the most like real footage but passes only 13.0%; Cosmos-Transfer2.5 keeps the motion most often (85.0%) but often ignores the edit; only MiniMax-H3 does both (63.0%). The videos fix one unit and compare systems. Top row: the source-video track (the model sees the source video or controls derived from it). Bottom row: the action track (the model sees only the robot motion rendered from recorded joint states). All panels are frame-aligned to the source; the verdicts in the table come from the scored RoboCasa pilot, not from these examples.": "Generator 可以替换，所以由 Verifier 而不是肉眼来选。四个系统用各自原生的输入渲染同样的 200 个 RoboCasa 源/请求单元：在机器人数据上训练的 RoboTransfer 画面最像真实视频，但只有 13.0% 通过；Cosmos-Transfer2.5 最常保持动作（85.0%），却经常不做要求的编辑；只有 MiniMax-H3 两者兼顾（63.0%）。下面的视频固定一个单元来对比各系统。上排：源视频轨道（模型看到源视频或由它导出的控制信号）。下排：动作轨道（模型只看到由录制关节状态渲染出的机器人运动）。所有画面都与源视频逐帧对齐；表中的结论来自已评分的 RoboCasa 试点，而不是这些示例。",
"Generator comparison": "生成器对比",
"Generators on the same RoboCasa units (simulated sources only; 200 source-video units, 99 action-track units shared by all models of a track). Pres.: camera, keypoint and object checks pass. Pass: Pres. and the side-by-side VLM edit check pass. This benchmark suite is not the release rule: it was scored before that rule was frozen and applies one rule to all models. p_real: real-vs-simulator style score, reported, not gated. Unedited source: a dash means that check is not scored on the source itself; contact F1 is 1 and Q_fid is 0 by definition. Bold: best in track. Class: G general, S sim-to-real, R robot-trained.": "同一批 RoboCasa 单元上的生成器（仅仿真源；源视频轨道 200 个单元、动作轨道 99 个单元，同一轨道的所有模型共用）。保持：相机、关键点和物体检查通过。通过：保持且并排 VLM 编辑检查通过。这套基准不是发布规则：它在发布规则冻结之前评分，并对所有模型使用同一规则。p_real：真实-仿真风格分数，只报告不把关。未编辑源视频：短横表示该检查不在源视频本身上评分；接触 F1 按定义为 1，Q_fid 为 0。",
"Verification, not the generator, sets the quality floor": "决定质量下限的是验证，而不是生成器",
"Releasing unverified outputs would put 15–46% renders that fail a preservation check into the dataset in the source-video track, and 61–100% in the action track.": "若发布未经验证的输出，源视频轨道中会有 15–46% 未通过保持性检查的渲染进入数据集，动作轨道中为 61–100%。",
"Robot finetuning vs. a stronger general model": "机器人数据微调 vs. 更强的通用模型",
"80,894 verified video–action pairs (14.0M frames, 162 hours of video) from 6,414 trajectories over 25 single-arm, bimanual, mobile, humanoid and dexterous embodiments in simulated and real collections: six families at up to three strengths per trajectory, plus compositional edits of two or three families (11,689 requests, 6,396 released), 129,272 requests in total. In production a render attempt takes 60 GPU-seconds with source preparation and its verification 55 GPU-seconds.": "80,894 对已验证的视频–动作数据（14.0M 帧，视频共 162 小时），来自仿真与真机数据集中 25 种单臂、双臂、移动、人形和灵巧手本体的 6,414 条轨迹：每条轨迹六个类别、每类最多三个强度，另有两到三个类别的组合编辑（11,689 个请求，发布 6,396 个），共 129,272 个请求。生产中每次渲染尝试耗时 60 GPU 秒（含源数据准备），验证耗时 55 GPU 秒。",
"<b>Plausible is not usable.</b> Globe: accepted re-renderings. Ring: source datasets (more than shown); each deck is one demonstration with some of its accepted worlds, and icons give their edit families. Bottom right: realistic renders that fail a Verifier check. Bottom left: RoboTwin policy success averaged over six test settings (see the final check below). <span class=\"muted\">(Paper Fig. 1.)</span>": "<b>看起来真实不等于可用。</b>球面：通过验证的重渲染。外圈：源数据集（不止图中这些）；每一叠是一条示教及其部分已通过的世界，图标表示其编辑类别。右下：看起来真实、却未通过某项 Verifier 检查的渲染。左下：RoboTwin 策略在六个测试设置上的平均成功率（见下文的补充验证）。<span class=\"muted\">（论文图 1。）</span>",
"Verified": "已验证",
"Unverified": "未验证",
"Released pairs per collection (simulated first). All checks / Strict: percent of the collection's released pairs with all checks scored, and additionally inside the motion check's validated domain (domain taken from the historical basic + rescue scan of the same attempt).": "各数据集的发布样本对（仿真在前）。全部检查 / 严格分层：该数据集发布样本对中全部检查都有评分的比例，以及另外还落在运动检查验证适用域内的比例（适用域取自同一尝试的历史扫描，即基础 + 补救规则）。",
"A final check · policies trained on the data": "最后的补充验证 · 用这些数据训练策略",
"Verified data also train better policies": "已验证数据也能训练出更好的策略",
"As a last, downstream check we train policies on the data, in simulation and on a real robot, with the recorded actions held fixed. These results complement the audits above.": "最后，我们用这些数据在仿真和真机上训练策略，录制动作保持不变，作为下游验证。这些结果是对上面审核结果的补充。",
"Simulation: RoboTwin 2.0": "仿真：RoboTwin 2.0",
"Diffusion Policy on four tasks with three training seeds. Unverified and Verified draw from one fixed pool of 1,104 first-attempt candidates; Verified keeps only what the Verifier releases. On clean scenes, rejected, unverified and verified candidates reach 37.5%, 41.5% and 56.5%.": "在四个任务上训练 Diffusion Policy，三个训练种子。未验证组和已验证组取自同一个固定候选池（1,104 个首次尝试的候选）；已验证组只保留 Verifier 发布的候选。干净场景下，被拒、未验证和已验证候选分别达到 37.5%、41.5% 和 56.5%。",
"Evaluation setting": "评测设置",
"2D Aug": "2D 增强",
"Clean": "干净场景",
"Strong light": "强光",
"New background": "新背景",
"New robot look": "新机器人外观",
"Mixed": "混合",
"<i>Average (6 settings)</i>": "<i>平均（6 个设置）</i>",
"Success (%), four-task macro mean, 600 evaluation episodes per cell. Simulator domain randomization, which needs a simulator and new trajectories, is stronger in five of six settings.": "成功率（%），四个任务的宏平均，每格 600 个评测回合。仿真器域随机化需要仿真器和新轨迹，在六个设置中有五个更强。",
"Real robot: Franka FR3": "真机：Franka FR3",
"Two tasks (shoes into box, block stacking) from 110 teleoperated demonstrations in one lab setting. Per data arm we train three policies (π0.5, Diffusion Policy, Fast-WAM); augmented arms add 1,481 third-person variants.": "两个任务（把鞋放进鞋盒、叠积木），一个实验室场景里的 110 条遥操作示教。每组数据训练三个策略（π0.5、Diffusion Policy、Fast-WAM）；增强组加入 1,481 个第三人称视角变体。",
"Condition": "条件",
"2D Aug + Verified": "2D 增强 + 已验证",
"Background": "背景",
"Distractors": "干扰物",
"Lighting": "光照",
"Success (%), 60 trials per cell (2 tasks × 10 trials × 3 policies).": "成功率（%），每格 60 次试验（2 个任务 × 10 次 × 3 个策略）。",
"Clean scene, as in the demonstrations; one grasp per block.": "干净场景，和示教时一样；每块积木一次抓起。",
"Phone flashlight and two paper cups; one grasp per block.": "手机闪光灯和两个纸杯；每块积木一次抓起。",
"Phone flashlight beside the blocks; two missed grasps, then recovery.": "积木旁有手机闪光灯；两次没抓住，随后恢复。",
"New background: black table instead of the blue cloth; one grasp per block.": "换背景：蓝布换成黑色桌面；每块积木一次抓起。",
"Rollouts: π0.5 trained on 2D Aug + Verified data stacking blocks, first in a clean scene, then next to a phone flashlight (a point light) and paper cups absent from the demonstrations, and finally on a black table instead of the blue cloth. Left: base camera; right: wrist camera; 4× speed.": "演示视频",
"How well do the judges agree?": "各评判者之间的一致性",
"Pair": "对比",
"Videos": "视频数",
"Agreement": "一致率",
"Reviewer vs. second reviewer": "主审 vs. 第二审核人",
"Action compatibility": "动作兼容性",
"Start-state leakage": "起始状态泄漏",
"Edit completion": "编辑完成度",
"Overall usability": "整体可用性",
"Claude Opus 5.5 vs. GPT-5.6": "Claude Opus 5.5 vs. GPT-5.6",
"Unusable": "不可用",
"Action-invalid": "动作失效",
"Start-state check vs. reviewer": "起始状态检查 vs. 审核人",
"precision 32.0%, recall 88.9%": "精确率 32.0%，召回率 88.9%",
"The Verifier agrees with a human reviewer about as well as the strongest model judge does (overall usability κ 0.39 vs. 0.42 for Claude Opus 5.5) and better than two reviewers agree with each other (κ 0.26). It rejects 92% of the videos the reviewer calls action-incompatible, at the cost of also rejecting 23% of compatible ones. Edit completion is where everyone disagrees, even two people; this is why 10.6% of verified videos are still strictly incomplete edits. Verifier rows: decisions of the released rule, weighted with the frozen design weights; reviewer rows on the human audit, model rows on fresh test 2.": "Verifier 与人工审核人的一致程度和最强的模型评判相当（整体可用性 κ 0.39，Claude Opus 5.5 为 0.42），高于两位审核人之间的一致程度（κ 0.26）。审核人判为动作不兼容的视频，Verifier 拒掉 92%，代价是兼容的视频也会被拒掉 23%。编辑完成度是所有人都有分歧的地方，连两个人之间也是；这也是已验证视频中仍有 10.6% 严格意义上编辑未完成的原因。Verifier 各行是发布规则的决定，按冻结的设计权重加权；审核人各行来自人工审计，模型各行来自全新测试 2。",
"Claude Opus 5.5 vs. reviewer": "Claude Opus 5.5 vs. 审核人",
"GPT-5.6 vs. reviewer": "GPT-5.6 vs. 审核人",
"<b>Verifier vs. reviewer</b>": "<b>Verifier vs. 审核人</b>",
"<b>Verifier vs. Claude Opus 5.5</b>": "<b>Verifier vs. Claude Opus 5.5</b>",
"<b>Verifier vs. GPT-5.6</b>": "<b>Verifier vs. GPT-5.6</b>",
"<b>Why is κ only moderate?</b> The Verifier rejects 39.3% of the audited videos while the reviewer marks 23.9% action-incompatible (21.3% unusable). With such different rates, some disagreement is unavoidable: even if every bad video were rejected, agreement could not exceed 84.6% (82.0%), so κ could not exceed 0.65 (0.59). Nearly all actual disagreement is the Verifier rejecting videos the reviewer accepts: on action compatibility, 17.5% of videos are rejected yet compatible, and only 2.0% are accepted yet incompatible. Half of those rejections come from the edit check, which by design rejects valid actions whose edits are unfinished; without it the action κ is 0.74. The rest of the gap to the reviewers' own agreement (κ 0.92) is the price of conservative rejection, paid in release yield rather than in accepted errors.": "<b>为什么 κ 只是中等？</b>Verifier 拒掉 39.3% 的审计视频，而审核人只判 23.9% 动作不兼容（21.3% 不可用）。两边比例差这么多，一部分分歧无法避免：即使所有坏视频都被拒掉，一致率最高也只有 84.6%（82.0%），κ 最高只有 0.65（0.59）。实际的分歧几乎都是 Verifier 拒掉了审核人认可的视频：在动作兼容性上，17.5% 的视频被拒但动作兼容，只有 2.0% 被放行却动作不兼容。这些误拒中有一半来自编辑检查，它按设计会拒掉动作有效但编辑未完成的视频；去掉它，动作 κ 为 0.74。与审核人之间一致程度（κ 0.92）的剩余差距，是保守拒绝的代价：付出的是发布量，而不是放进错误样本。",
"Does every check earn its place? Ablations against the reviewer": "每项检查都有用吗？消融规则与人工审核人的对比",
"The check ablations below were first measured against development-set model labels. Here each rule re-decides the same human-audited videos from their recorded check failures. Every check that fires contributes: removing any one raises the reviewer-judged unusable share among accepted videos from <b>7.2%</b> to <b>9.0–11.0%</b>, and removing the motion check raises the action-incompatible share from 3.3% to 11.8%.": "下文的检查消融最初只对开发集内的模型标注测量。这里用每个视频记录下的检查失败项，在同一批人工审计视频上重新判定每条规则。每一项实际触发的检查都在起作用：去掉任何一项，放行视频中被审核人判为不可用的比例都会从 <b>7.2%</b> 升到 <b>9.0–11.0%</b>；去掉运动检查，动作不兼容的比例从 3.3% 升到 11.8%。",
"Action κ": "动作 κ",
"Action resid.": "动作残留",
"Usability κ": "可用性 κ",
"Unusable resid.": "不可用残留",
"Usable kept": "可用保留",
"Edit-not-done rejected": "未编辑被拒",
"Opus κ": "Opus κ",
"Opus resid.": "Opus 残留",
"<b>Full screening</b>": "<b>完整筛查</b>",
"Full screening (released)": "完整筛查（发布）",
"− ghost": "− 幽灵部件",
"− temporal": "− 时序",
"− start state": "− 起始状态",
"Only motion": "仅运动",
"Only temporal": "仅时序",
"Only edit": "仅编辑",
"Only start state": "仅起始状态",
"A single question can mislead for a gate with several criteria. Removing the edit check raises action-compatibility κ from 0.56 to 0.74, because that check rejects videos whose actions are valid but whose edits are unfinished; yet it is the only check that catches them (57.9% of edits the reviewer marks as not done are rejected with it, 3.8% without). The start-state check is likewise unrelated to action compatibility and is calibrated against its own question. Opus labels on 295 units move in the same direction for every removal. Human columns: primary reviewer, 100 videos, frozen design weights; resid. is the share of accepted videos judged bad. Rules are re-decided from recorded failures without simulating seed retries; removing the start-state check reproduces the recorded pre-start-state decision on all 100 videos. The object and exposure checks never fire in this sample. Intervals are wide (full screening action κ 0.31–0.79), so most row differences are not significant.": "用单一问题评价多准则的筛选可能产生误导。去掉编辑检查会让动作兼容性 κ 从 0.56 升到 0.74，因为该检查拒掉的是动作有效但编辑未完成的视频；可它是唯一能抓住这类视频的检查（审核人判为完全未编辑的视频，有它时拒掉 57.9%，没有它只拒掉 3.8%）。起始状态检查同样与动作兼容性无关，它按自己对应的问题校准。Opus 在 295 个单元上的标注对每一项去除都给出相同方向。人工各列：主审，100 个视频，冻结的设计权重；残留指放行视频中被判为不合格的比例。规则由记录的失败项重新判定，不模拟换种子重试；去掉起始状态检查后，100 个视频的决定与记录的加起始状态检查之前规则完全一致。物体和曝光检查在这批样本中从未触发。区间很宽（完整筛查的动作 κ 为 0.31–0.79），多数行之间的差异并不显著。",
"agreement of the historical rule (basic checks + motion rescue) with in-sample Claude Opus 5.5 labels on 120 videos; not human judgments": "历史规则（基础检查 + 运动补救）与 120 个视频上开发集内 Claude Opus 5.5 标注的一致率；不是人工判断",
"Historical snapshot of the 30,914 audit-frame requests (36,139 attempts), taken while 2,191 units still awaited the rescue VLM: release rates are lower bounds, and differences between rules are what matter. Reference, label and VLM numbers do not depend on the snapshot.": "历史快照包含 30,914 个审计框架请求（36,139 次尝试），拍摄时仍有 2,191 个单元在等待补救 VLM：发布率是下界，重要的是不同规则之间的差异。参考视频、标注与 VLM 的数值与快照无关。",
"Drop one check from the historical rule, or keep only one, and re-apply it to the 30,914 first-strength requests of the snapshot, the reference videos, and the 120 labeled videos.": "从历史规则中去掉一项检查，或只保留一项，再应用到快照中 30,914 个首个强度的请求、参考视频和 120 个标注视频上。",
"Adaptation does not detectably lower the release rate; the variety it adds is not measured.": "改写没有可检测地降低发布率；它带来的多样性没有被测量。",
"F = 2, 4, 6, 8 or 12 side-by-side pairs on the labeled sets and 600 production units.": "在标注集和 600 个生产单元上使用 F = 2、4、6、8 或 12 对并排帧。",
"F = 6 is on the plateau. F = 4 gives the same decision on 98.7% of production units with two thirds of the image tokens; F = 2 loses two AUROC points. More frames help Qwen3.8-27B slightly (0.79 at F = 2, 0.86 at F = 12) but do not close its gap.": "F = 6 处于平台区。F = 4 在 98.7% 的生产单元上给出相同决定，只需三分之二的图像 token；F = 2 损失两个 AUROC 点。更多帧对 Qwen3.8-27B 略有帮助（F = 2 时 0.79，F = 12 时 0.86），但不能弥补其差距。",
"F = 6 is safe; F = 4 would be a cheaper equivalent.": "F = 6 是稳妥的选择；F = 4 是更便宜的等效方案。",
"Agree with F = 6 (prod.)": "与 F = 6 一致（生产）",
"Edit pass %": "编辑通过 %",
"Object AUROC": "物体 AUROC",
"Model-label AUROC": "模型标注 AUROC",
"Same cut %": "阈值不变 %",
"Edited positives, 75%": "编辑正样本，75%",
"Design choices found by inspecting renders": "通过检查渲染结果发现的设计选择",
"Separate development studies of individual design choices, not one controlled end-to-end comparison; criteria and labels are historical and not human-calibrated. Trim and seed experiments use 41 RoboTwin units of ≥ 120 frames.": "这些是针对单个设计选择的独立开发研究，不是一次受控的端到端对比；判定标准和标注都是历史版本，未经人工校准。裁短与种子实验在 41 个 ≥ 120 帧的 RoboTwin 单元上进行。",
"Ratio to source: rejects night edits of white simulated scenes": "与源视频的亮度比：会拒绝白色仿真场景的夜景编辑",
"Dark renders kept if the robot is readable: 155 / 164 usable, 5 / 15 unusable": "机器人仍可辨认时保留暗场景渲染：可用 155 / 164，不可用 5 / 15",
"Screening (fresh test 2)": "筛查条件（全新测试 2）",
"No screening": "不筛查",
"Basic + motion rescue": "基础 + 运动补救",
"Extended checks": "扩展检查",
"Pre-start-state": "加起始状态检查之前",
"What comes out": "产出什么",
"Released pairs replay the recorded actions in a new world; rejected renders often look just as good.": "发布的样本在新世界里回放录制的动作；被拒的渲染往往看起来一样好。",
"Released samples": "发布样本",
"Rejected samples": "被拒样本",
"Why trust the Verifier": "为什么可以相信 Verifier",
"Human review finds 23.9% of unverified candidates action-incompatible, and 3.3% of verified ones.": "人工审核发现，未验证候选中 23.9% 与动作不兼容，已验证的只有 3.3%。",
"Eight checks": "八项检查",
"Reference videos": "参考视频",
"Check ablations": "检查消融",
"Model audit": "模型审计",
"Verification lowers the human-judged action-incompatible rate from 23.9% to 3.3%, and overall unusability from 21.3% to 7.2%.": "验证把人工判定的动作不兼容率从 23.9% 降到 3.3%，整体不可用率从 21.3% 降到 7.2%。",
"Verifier–reviewer agreement on overall usability (κ 0.39) is on par with the best model judge (0.42) and above the agreement between two reviewers (0.26).": "Verifier 与审核人在整体可用性上的一致性（κ 0.39）与最强的模型评判者相当（0.42），高于两位审核人之间的一致性（0.26）。",
"Method notes and caveats": "方法说明与注意事项",
"The same question against model labels on the development set:": "同一问题在开发集模型标签上的结果：",
"On fresh held-out units, full screening lowers the action-invalid share from 25.0% to 7.0% under Claude Opus 5.5 and from 12.4% to 4.8% under GPT-5.6.": "在全新的留出单元上，完整筛查把动作失效比例从 25.0% 降到 7.0%（Claude Opus 5.5 评判），从 12.4% 降到 4.8%（GPT-5.6 评判）。",
"Why this generator and these settings": "为什么选这个生成器和这些设置",
"The generator is chosen by what passes, not by looks: MiniMax-H3 passes both the motion and the edit checks on 63.0% of units, the most realistic-looking generator on 13.0%.": "生成器按通过率选，不按观感选：MiniMax-H3 在 63.0% 的单元上同时通过动作和编辑检查，看起来最真实的生成器只有 13.0%。",
"Component ablations": "组件消融",
"What is released": "发布了什么",
"80,894 verified video–action pairs from 6,414 source trajectories over 25 embodiments, in LeRobot v2.1 format.": "80,894 对已验证的视频–动作样本，来自 6,414 条源轨迹、25 种本体，LeRobot v2.1 格式。",
"Format and comparison": "格式与对比",
"Check coverage": "检查覆盖率",
"Does the data train better policies": "这些数据能训出更好的策略吗",
"With the recorded actions held fixed, Verified data beat same-pool Unverified data in simulation (38.3% vs. 29.2% on average) and on a real robot (45.0% vs. 35.6% under unseen shifts).": "在录制动作不变的前提下，已验证数据在仿真中（平均 38.3% 对 29.2%）和真机上（未见变化下 45.0% 对 35.6%）都优于同一候选池的未验证数据。",
"Simulation": "仿真",
"Real robot": "真机",
"Over six evaluation settings Verified averages 38.3%, same-pool Unverified 29.2% and 2D augmentation 29.8%.": "六种评测设置的平均成功率：已验证 38.3%，同池未验证 29.2%，2D 增强 29.8%。",
"Per task, Verified beats Unverified in every condition (same candidate pool). Diamonds: difference pooled over three training seeds; dots: per-seed differences, lines span their range.": "逐任务看，已验证在每种条件下都优于未验证（同一候选池）。菱形：三个训练种子合并后的差值；圆点：各种子的差值，线段表示其范围。",
"Under unseen lighting, distractors and background Verified averages 45.0% and Unverified 35.6%; adding 2D augmentation to Verified is best in every row.": "在未见过的光照、干扰物和背景下，已验证平均 45.0%，未验证 35.6%；已验证再加 2D 增强在每一行都最好。",
"Show all rows": "显示全部行",
"Video": "宣传片",
"Overview video · about 2.5 minutes": "宣传片 · 约 2.5 分钟",
"ManyWorlds in under three minutes": "三分钟看懂 ManyWorlds",
"English narration with subtitles; turn the sound on. The sections below give every number and clip in full.": "英文旁白配字幕，请打开声音。下面各节给出全部数字和视频。",
"<b>New background</b> · beat the block with the hammer": "<b>新背景</b> · 用锤子敲积木",
"<b>New robot look</b> · lift the pot": "<b>新机器人外观</b> · 抬起锅",
"RoboTwin rollouts: same test episode, three training sets": "RoboTwin 评测视频：同一测试回合，三种训练数据",
"Diffusion Policy, training seed 0, head camera (the policy input), real time. Each clip replays one test episode of the paper evaluation (same scene seed) for the policies trained on Source data, on Unverified data and on Verified data (Unverified and Verified are drawn from the same candidate pool); a failed rollout runs to the 400-step limit. We show episodes where Source fails and Verified succeeds and the outcome is visible from the head camera; success rates over all episodes are in the table above. Strong light is not shown because that setting redraws the light at every step, so its clips flicker.": "Diffusion Policy，训练种子 0，头部相机画面（即策略输入），原速。每段是论文评测中的同一个测试回合（同一场景种子），依次是用源数据、未验证数据和已验证数据训练的策略（未验证与已验证来自同一候选池）；失败的回合会跑到 400 步上限。展示的是源数据失败、已验证成功、且从头部相机画面能看清结果的回合；全部回合的成功率见上表。强光设置每一步都重新随机光照，画面闪烁，所以不展示。",
"Real rollouts": "真机视频",
"Sim rollouts": "仿真视频",
"<b>Mixed</b> · click the bell": "<b>混合</b> · 按铃",
"<b>Clean</b> · pick up both bottles": "<b>干净场景</b> · 拿起两个瓶子",
"<b>Lighting</b> · beat the block with the hammer": "<b>光照</b> · 用锤子敲积木",
"Real rollouts: π0.5 trained on 2D Aug + Verified data": "真机视频：用 2D 增强 + 已验证数据训练的 π0.5"
},
"re": [
[
"<svg (.*)</svg>Paper \\(PDF\\)",
"<svg $1</svg>论文（PDF）"
],
[
"<svg (.*)</svg>Video gallery",
"<svg $1</svg>视频库"
],
[
"<svg (.*)</svg>Code <small>soon</small>",
"<svg $1</svg>代码 <small>即将</small>"
],
[
"<svg (.*)</svg>Dataset <small>coming soon</small>",
"<svg $1</svg>数据集 <small>即将发布</small>"
],
[
"Simulated source · (.*)",
"仿真源 · $1"
],
[
"Real source · (.*)",
"真机源 · $1"
],
[
"Same recorded actions in all seven panels\\. (\\d+) / (\\d+) worlds released\\.",
"七个画面使用同一段录制动作。$2 个世界中 $1 个已发布。"
],
[
"Simulated <span class=\"muted\" id=\"src-sim-n\">· (\\d+) collections · (\\d+) embodiments · ([\\d,]+) trajectories</span>",
"仿真 <span class=\"muted\" id=\"src-sim-n\">· $1 个数据集 · $2 种具身 · $3 条轨迹</span>"
],
[
"Real <span class=\"muted\" id=\"src-real-n\">· (\\d+) collections · (\\d+) embodiments · ([\\d,]+) trajectories</span>",
"真机 <span class=\"muted\" id=\"src-real-n\">· $1 个数据集 · $2 种具身 · $3 条轨迹</span>"
],
[
"All <small>(\\d+)</small>",
"全部 <small>$1</small>"
],
[
"(<b>.*</b>) released",
"$1 已发布"
],
[
"(<b>.*</b>) first-attempt renders \\(one per request\\)",
"$1 个首次渲染（每个请求一个）"
],
[
"(<b>.*</b>) requests \\(six families × up to three strengths\\)",
"$1 个请求（六个类别 × 最多三个强度）"
],
[
"(<b>.*</b>) frames · (<b>.*</b>) h of video",
"$1 帧 · 视频 $2 小时"
],
[
"Showing (\\d+) of (\\d+) matching samples \\((\\d+) in the gallery\\)\\.",
"显示 $2 个匹配样本中的 $1 个（视频库共 $3 个）。"
],
[
"Show (\\d+) more \\((\\d+) hidden\\)",
"再显示 $1 个（还有 $2 个）"
],
[
"<b>Task</b> · (.*)",
"<b>任务</b> · $1"
],
[
"([\\d,]+) of ([\\d,]+) renders rejected\\.",
"$2 个渲染中 $1 个被拒。"
],
[
"Ref\\. AUROC <b>(.*)</b>",
"参考 AUROC <b>$1</b>"
],
[
"Visual AUROC <b>(.*) \\(object\\)</b>",
"视觉 AUROC <b>$1（物体）</b>"
],
[
"Visual AUROC <b>(.*)</b>",
"视觉 AUROC <b>$1</b>"
],
[
"<span\\ class=\"prov\"\\ title=\"provisional\">23,267</span> gate-passed video-action pairs \\(<span\\ class=\"prov\"\\ title=\"provisional\">3\\.7</span>M frames, <span\\ class=\"prov\"\\ title=\"provisional\">42</span> hours of source trajectory\\) from 5,323 trajectories over 20 single-arm, bimanual, mobile, humanoid and dexterous embodiments in 12 simulated and real collections\\. A render takes 51 GPU-seconds and its verification 43 GPU-seconds\\.",
"<span class=\"prov\" title=\"provisional\">23,267</span> 条通过把关的视频-动作对（<span class=\"prov\" title=\"provisional\">3.7</span>M 帧，源轨迹共 <span class=\"prov\" title=\"provisional\">42</span> 小时），来自 12 个仿真与真机数据集中 20 种单臂、双臂、移动、人形和灵巧手具身的 4,648 条轨迹。每次渲染耗时 51 GPU 秒，验证耗时 43 GPU 秒。"
],
[
"Same recorded actions in all seven panels\\. (\\d) / 6 worlds released by the Verifier\\.",
"七个画面都是同一段录制动作。Verifier 发布了其中 $1 / 6 个世界。"
],
[
"(\\d+) collections, simulated and real",
"$1 个数据集，涵盖仿真与真机"
],
[
"(<svg.*</svg>)arXiv <small>soon</small>",
"$1arXiv <small>即将上线</small>"
],
[
"(<svg.*</svg>)Code",
"$1代码"
],
[
"(<svg.*</svg>)Dataset \\(HF\\)",
"$1数据集（Hugging Face）"
],
[
"(<svg.*</svg>)Dataset \\(ModelScope\\)",
"$1数据集（ModelScope）"
],
[
"Download and code: (<a [^>]*>.*?</a> · <a [^>]*>.*?</a> · <a [^>]*>.*?</a>)",
"下载与代码：$1"
],
[
"(<svg.*</svg>)Overview video",
"$1概览视频"
],
[
"(<svg.*</svg>)Supplementary appendix",
"$1补充附录"
],
[
"<b>Camera\\ view\\ changed</b> — [^<]*<span class=\"muted\">Failed: (.*)</span>",
"<b>相机视角改变</b> — 编辑重新构图、缩放或旋转了视角，录制动作在图像上的投影不再一致。 <span class=\"muted\">未通过：$1</span>"
],
[
"<b>Robot\\ motion\\ drifts</b> — [^<]*<span class=\"muted\">Failed: (.*)</span>",
"<b>机器人运动漂移</b> — 在渲染中跟踪到的机器人运动偏离了源视频中的运动（对称 PCK 低于阈值）：手臂滞后、弯折或被重画。 <span class=\"muted\">未通过：$1</span>"
],
[
"<b>Requested\\ edit\\ missing</b> — [^<]*<span class=\"muted\">Failed: (.*)</span>",
"<b>缺少要求的编辑</b> — VLM 编辑检查没有看到要求的变化：渲染结果（几乎）是源视频的复制。 <span class=\"muted\">未通过：$1</span>"
],
[
"<b>Too\\ dark</b> — [^<]*<span class=\"muted\">Failed: (.*)</span>",
"<b>过暗</b> — 平均亮度低于 15/255：机器人已经看不清。 <span class=\"muted\">未通过：$1</span>"
],
[
"<b>Object\\ off\\ its\\ path</b> — [^<]*<span class=\"muted\">Failed: (.*)</span>",
"<b>物体偏离路径</b> — 被操作物体的跟踪质心偏离了录制轨迹。 <span class=\"muted\">未通过：$1</span>"
],
[
"(<i style=\"[^\"]*\"></i>)Scene( <small>\\d+</small>)?",
"$1场景$2"
],
[
"(<i style=\"[^\"]*\"></i>)Scene · (.*)",
"$1场景 · $2"
],
[
"Scene · mild",
"场景 · 轻度"
],
[
"Scene · moderate",
"场景 · 中度"
],
[
"Scene · strong",
"场景 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Scene</span>",
"$1场景</span>"
],
[
"(<b style=\"[^\"]*\">)Scene</b>",
"$1场景</b>"
],
[
"Scene",
"场景"
],
[
"(<i style=\"[^\"]*\"></i>)Lighting( <small>\\d+</small>)?",
"$1光照$2"
],
[
"(<i style=\"[^\"]*\"></i>)Lighting · (.*)",
"$1光照 · $2"
],
[
"Lighting · mild",
"光照 · 轻度"
],
[
"Lighting · moderate",
"光照 · 中度"
],
[
"Lighting · strong",
"光照 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Lighting</span>",
"$1光照</span>"
],
[
"(<b style=\"[^\"]*\">)Lighting</b>",
"$1光照</b>"
],
[
"Lighting",
"光照"
],
[
"(<i style=\"[^\"]*\"></i>)Material( <small>\\d+</small>)?",
"$1材质$2"
],
[
"(<i style=\"[^\"]*\"></i>)Material · (.*)",
"$1材质 · $2"
],
[
"Material · mild",
"材质 · 轻度"
],
[
"Material · moderate",
"材质 · 中度"
],
[
"Material · strong",
"材质 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Material</span>",
"$1材质</span>"
],
[
"(<b style=\"[^\"]*\">)Material</b>",
"$1材质</b>"
],
[
"Material",
"材质"
],
[
"(<i style=\"[^\"]*\"></i>)Distractors( <small>\\d+</small>)?",
"$1干扰物$2"
],
[
"(<i style=\"[^\"]*\"></i>)Distractors · (.*)",
"$1干扰物 · $2"
],
[
"Distractors · mild",
"干扰物 · 轻度"
],
[
"Distractors · moderate",
"干扰物 · 中度"
],
[
"Distractors · strong",
"干扰物 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Distractors</span>",
"$1干扰物</span>"
],
[
"(<b style=\"[^\"]*\">)Distractors</b>",
"$1干扰物</b>"
],
[
"Distractors",
"干扰物"
],
[
"(<i style=\"[^\"]*\"></i>)Robot\\ appearance( <small>\\d+</small>)?",
"$1机器人外观$2"
],
[
"(<i style=\"[^\"]*\"></i>)Robot\\ appearance · (.*)",
"$1机器人外观 · $2"
],
[
"Robot\\ appearance · mild",
"机器人外观 · 轻度"
],
[
"Robot\\ appearance · moderate",
"机器人外观 · 中度"
],
[
"Robot\\ appearance · strong",
"机器人外观 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Robot\\ appearance</span>",
"$1机器人外观</span>"
],
[
"(<b style=\"[^\"]*\">)Robot\\ appearance</b>",
"$1机器人外观</b>"
],
[
"Robot\\ appearance",
"机器人外观"
],
[
"(<i style=\"[^\"]*\"></i>)Robot( <small>\\d+</small>)?",
"$1机器人$2"
],
[
"(<i style=\"[^\"]*\"></i>)Robot · (.*)",
"$1机器人 · $2"
],
[
"Robot · mild",
"机器人 · 轻度"
],
[
"Robot · moderate",
"机器人 · 中度"
],
[
"Robot · strong",
"机器人 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Robot</span>",
"$1机器人</span>"
],
[
"(<b style=\"[^\"]*\">)Robot</b>",
"$1机器人</b>"
],
[
"Robot",
"机器人"
],
[
"(<i style=\"[^\"]*\"></i>)Object( <small>\\d+</small>)?",
"$1物体$2"
],
[
"(<i style=\"[^\"]*\"></i>)Object · (.*)",
"$1物体 · $2"
],
[
"Object · mild",
"物体 · 轻度"
],
[
"Object · moderate",
"物体 · 中度"
],
[
"Object · strong",
"物体 · 强"
],
[
"(<span class=\"fam\" style=\"[^\"]*\">)Object</span>",
"$1物体</span>"
],
[
"(<b style=\"[^\"]*\">)Object</b>",
"$1物体</b>"
],
[
"Object",
"物体"
],
[
"(<b style=\"[^\"]*\">)Source</b><span class=\"et\">recorded</span>",
"$1源</b><span class=\"et\">录制</span>"
]
]
};
