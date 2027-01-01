export type Level = "入门" | "基础" | "进阶"

export interface Lesson {
  slug: string
  title: string
  summary: string
  level: Level
  minutes: number
  keywords: string[]
}

export interface Chapter {
  id: string
  title: string
  summary: string
  lessons: Lesson[]
}

export interface Stage {
  id: string
  title: string
  summary: string
  chapters: Chapter[]
}

export interface LessonRef extends Lesson {
  key: string
  chapter: Chapter
  stage: Stage
  index: number
}

export const STAGES: Stage[] = [
  {
    id: "basics",
    title: "第一阶段 · 强化学习的基本问题",
    summary: "从试错交互开始，建立智能体、环境、马尔可夫决策过程、折扣回报与贝尔曼方程的直觉与数学框架。",
    chapters: [
      {
        id: "intro",
        title: "问题与术语",
        summary: "把「让机器人自己学会做事」拆成状态、动作、奖励与长期回报。",
        lessons: [
          {
            slug: "what-is-rl",
            title: "从试错中学习：智能体、环境与奖励",
            summary: "用 1D 夹爪对准物体的交互循环，区分强化学习与监督学习，并把灵巧手抓握写成 RL 问题。",
            level: "入门",
            minutes: 10,
            keywords: ["agent", "environment", "state", "action", "reward", "智能体", "环境", "奖励"],
          },
          {
            slug: "bandits",
            title: "多臂老虎机：探索与利用",
            summary: "剥离状态转移，聚焦未知收益下的探索与利用权衡，对比 ε-greedy、UCB 与乐观初值。",
            level: "入门",
            minutes: 12,
            keywords: ["bandit", "exploration", "exploitation", "epsilon-greedy", "UCB", "探索", "利用"],
          },
          {
            slug: "mdp",
            title: "马尔可夫决策过程",
            summary: "引入状态转移概率与马尔可夫性质，理解动作如何同时决定眼前的奖励和下一刻的状态。",
            level: "入门",
            minutes: 12,
            keywords: ["MDP", "transition", "Markov", "马尔可夫", "状态转移"],
          },
          {
            slug: "return-discount",
            title: "回报与折扣",
            summary: "用折扣因子 γ 把未来奖励折算到当前，看清有效视野如何决定短期捷径与长期目标的取舍。",
            level: "入门",
            minutes: 11,
            keywords: ["return", "discount", "gamma", "horizon", "回报", "折扣因子"],
          },
        ],
      },
      {
        id: "dp",
        title: "价值与规划",
        summary: "当环境规律完全已知时，如何用贝尔曼方程精确算出每个状态的长期价值与最优策略。",
        lessons: [
          {
            slug: "value-functions",
            title: "价值函数与贝尔曼方程",
            summary: "定义状态价值 V 与动作价值 Q，通过反复贝尔曼扫描把全局价值从终点反向传播到全图。",
            level: "基础",
            minutes: 14,
            keywords: ["value function", "Bellman", "policy evaluation", "价值函数", "贝尔曼方程"],
          },
          {
            slug: "value-iteration",
            title: "策略迭代与价值迭代",
            summary: "在已知模型下求解最优策略，观察滑动随机性变大时最优路径为何会自动绕开危险区域。",
            level: "基础",
            minutes: 14,
            keywords: ["value iteration", "policy iteration", "Bellman optimality", "价值迭代", "策略迭代"],
          },
        ],
      },
    ],
  },
  {
    id: "learning",
    title: "第二阶段 · 从经验中学习",
    summary: "扔掉环境模型，直接从采样轨迹里学价值，再跨过维度灾难走向深度强化学习。",
    chapters: [
      {
        id: "tabular",
        title: "表格方法",
        summary: "不需要转移矩阵，仅凭一次次试错更新表格里的价值估计。",
        lessons: [
          {
            slug: "monte-carlo",
            title: "蒙特卡洛：用完整回合估价值",
            summary: "跑完整个回合再用实际回报平均，理解无偏估计与高方差的来源。",
            level: "基础",
            minutes: 12,
            keywords: ["Monte Carlo", "MC", "episode", "蒙特卡洛", "完整回合"],
          },
          {
            slug: "td-learning",
            title: "时序差分：边走边学",
            summary: "用一步后的估计值自举更新当前价值，对比 TD(0) 与蒙特卡洛在偏差与方差上的权衡。",
            level: "基础",
            minutes: 13,
            keywords: ["TD", "temporal difference", "bootstrap", "TD error", "时序差分", "自举"],
          },
          {
            slug: "q-learning",
            title: "Q-learning 与 SARSA",
            summary: "在悬崖行走里对照同策略与异策略控制，看清为何 Q-learning 贴边走而 SARSA 绕远路。",
            level: "基础",
            minutes: 15,
            keywords: ["Q-learning", "SARSA", "on-policy", "off-policy", "悬崖行走"],
          },
        ],
      },
      {
        id: "approx",
        title: "函数近似与深度强化学习",
        summary: "状态变成连续高维向量后，表格装不下，必须用参数化函数与神经网络泛化。",
        lessons: [
          {
            slug: "function-approx",
            title: "从表格到函数：特征与线性近似",
            summary: "用径向基特征拟合连续状态价值，理解维度灾难与半梯度 TD 更新。",
            level: "基础",
            minutes: 14,
            keywords: ["function approximation", "RBF", "features", "curse of dimensionality", "函数近似"],
          },
          {
            slug: "neural-nets",
            title: "神经网络：够用就好",
            summary: "亲手调一个小多层感知机拟合带噪曲线，掌握前向传播、反向传播与梯度下降的直觉。",
            level: "基础",
            minutes: 14,
            keywords: ["MLP", "backpropagation", "gradient descent", "PyTorch", "神经网络"],
          },
          {
            slug: "dqn",
            title: "DQN：经验回放与目标网络",
            summary: "把神经网络接进 Q-learning，拆解为何必须加经验回放和目标网络，并看清离散动作在高自由度灵巧手上的组合爆炸。",
            level: "进阶",
            minutes: 16,
            keywords: ["DQN", "replay buffer", "target network", "CartPole", "经验回放", "目标网络"],
          },
        ],
      },
    ],
  },
  {
    id: "policy",
    title: "第三阶段 · 策略优化",
    summary: "直接参数化策略网络，克服高方差与步长失控，掌握现代连续控制的主力算法 PPO。",
    chapters: [
      {
        id: "pg",
        title: "策略梯度",
        summary: "从对数导数技巧出发，一步步加上基线、优势估计、评论家和裁剪目标。",
        lessons: [
          {
            slug: "reinforce",
            title: "策略梯度与 REINFORCE",
            summary: "用对数导数技巧直接对策略参数求梯度，理解按回报加权抬高好动作概率的原理与方差困境。",
            level: "基础",
            minutes: 14,
            keywords: ["policy gradient", "REINFORCE", "log-derivative", "策略梯度"],
          },
          {
            slug: "baseline-gae",
            title: "基线、优势函数与 GAE",
            summary: "减去不依赖动作的基线把梯度方差压下来，并用广义优势估计 GAE 在偏差与方差之间平滑插值。",
            level: "进阶",
            minutes: 16,
            keywords: ["baseline", "advantage", "GAE", "variance reduction", "基线", "优势函数"],
          },
          {
            slug: "actor-critic",
            title: "Actor-Critic",
            summary: "让评论家网络在线估计状态价值，演员网络用 TD 优势即时更新，告别必须等回合结束的瓶颈。",
            level: "进阶",
            minutes: 15,
            keywords: ["Actor-Critic", "A2C", "actor", "critic", "演员评论家"],
          },
          {
            slug: "ppo",
            title: "PPO：每次只走一小步",
            summary: "拆解重要性采样比率与裁剪代理目标，理解为何 PPO 能在复用数据的同时防止策略一步崩盘。",
            level: "进阶",
            minutes: 18,
            keywords: ["PPO", "clip", "importance sampling", "trust region", "近端策略优化"],
          },
        ],
      },
      {
        id: "continuous",
        title: "连续控制",
        summary: "让策略输出连续的关节角度或力矩，并把 PPO 调到稳定收敛。",
        lessons: [
          {
            slug: "gaussian-policy",
            title: "连续动作：高斯策略与 tanh 压缩",
            summary: "用对角高斯分布输出连续动作，掌握 tanh 有界映射的雅可比对数概率修正与动作饱和陷阱。",
            level: "进阶",
            minutes: 15,
            keywords: ["Gaussian policy", "tanh squashing", "continuous action", "高斯策略", "连续控制"],
          },
          {
            slug: "ppo-practice",
            title: "PPO 实战：向量化环境、归一化与调参",
            summary: "解析观测归一化、奖励缩放、优势归一化与诊断曲线，跑通连续控制环境的完整 PPO 训练。",
            level: "进阶",
            minutes: 18,
            keywords: ["observation normalization", "vectorized env", "hyperparameters", "观测归一化", "调参"],
          },
        ],
      },
    ],
  },
  {
    id: "robotics",
    title: "第四阶段 · 机器人与仿真",
    summary: "把抽象的连续控制接到真实物理引擎里，理解刚体接触、关节建模与灵巧手抓握力学。",
    chapters: [
      {
        id: "sim",
        title: "物理仿真基础",
        summary: "读懂仿真器每一步在算什么，自己会写机器人模型并计算指尖运动学。",
        lessons: [
          {
            slug: "rigid-body-sim",
            title: "刚体仿真入门：时间步、积分与接触",
            summary: "理解仿真步长、控制频率与子步的关系，以及接触穿透与求解器迭代如何影响抓握真实性。",
            level: "基础",
            minutes: 14,
            keywords: ["rigid body", "timestep", "contact", "刚体仿真", "时间步"],
          },
          {
            slug: "mujoco-mjcf",
            title: "MuJoCo 与 MJCF：关节、执行器、传感器",
            summary: "用 XML 写一个带多指关节与力触觉传感器的 MJCF 模型，并在 MuJoCo 中加载调试。",
            level: "基础",
            minutes: 16,
            keywords: ["MuJoCo", "MJCF", "joint", "actuator", "sensor"],
          },
          {
            slug: "kinematics",
            title: "运动学：正运动学与雅可比",
            summary: "从关节角算出各指尖在世界坐标系下的位姿，并用雅可比矩阵联系关节速度与指尖速度。",
            level: "进阶",
            minutes: 15,
            keywords: ["forward kinematics", "Jacobian", "运动学", "雅可比"],
          },
        ],
      },
      {
        id: "control",
        title: "机器人控制与接触",
        summary: "选对动作空间与底层控制器，理解手指把物体稳稳捏住的力学条件。",
        lessons: [
          {
            slug: "pd-control",
            title: "执行器与 PD 控制：动作空间怎么选",
            summary: "对比位置目标、增量位置与力矩控制，看清 PD 增益 Kp 与 Kd 如何决定抓握柔顺性与稳定性。",
            level: "进阶",
            minutes: 15,
            keywords: ["PD control", "torque", "position control", "动作空间", "力矩控制"],
          },
          {
            slug: "grasp-theory",
            title: "接触、摩擦锥与力闭合",
            summary: "用库仑摩擦锥和力闭合解释为什么三指对捏比两指侧夹更稳，以及滑落是如何发生的。",
            level: "进阶",
            minutes: 16,
            keywords: ["friction cone", "force closure", "grasp", "摩擦锥", "力闭合"],
          },
        ],
      },
    ],
  },
  {
    id: "dexterous",
    title: "第五阶段 · 灵巧手抓握",
    summary: "把前面所有知识拼在一起：从零搭建三指抓握环境，在 CPU 上亲手训出能抓起方块的策略。",
    chapters: [
      {
        id: "grasp",
        title: "抓握任务与训练",
        summary: "设计观测、动作、塑形奖励与课程，在真实物理仿真里训练并排错。",
        lessons: [
          {
            slug: "grasp-env",
            title: "搭一个抓握环境：观测、动作、终止",
            summary: "用 Gymnasium + MuJoCo 封装三指抓握环境，精确对齐关节、物体位姿、接触观测与提前终止条件。",
            level: "进阶",
            minutes: 16,
            keywords: ["grasp env", "observation", "termination", "抓握环境"],
          },
          {
            slug: "reward-shaping",
            title: "奖励设计：接近、接触、抬起",
            summary: "把稀疏的「抓起来」拆成密集引导项，识别并堵住蹭物体得分、弹飞物体等奖励作弊漏洞。",
            level: "进阶",
            minutes: 16,
            keywords: ["reward shaping", "reward hacking", "奖励设计", "奖励作弊"],
          },
          {
            slug: "train-grasp",
            title: "用 PPO 训练三指手抓方块（CPU）",
            summary: "把第三阶段的 PPO 接到三指 MuJoCo 环境上，在多核 CPU 上跑通端到端抓握训练并渲染回放。",
            level: "进阶",
            minutes: 20,
            keywords: ["PPO", "three-finger hand", "grasp training", "三指手抓握"],
          },
          {
            slug: "curriculum-dr",
            title: "课程学习与域随机化",
            summary: "先易后难拉起成功率，再对摩擦系数、物体质量、尺寸与执行器延迟做域随机化增强鲁棒性。",
            level: "进阶",
            minutes: 16,
            keywords: ["curriculum learning", "domain randomization", "课程学习", "域随机化"],
          },
          {
            slug: "evaluate-debug",
            title: "评估与调试：成功率、失败模式、可视化",
            summary: "按掉落、打飞、手指打结等失败类型做统计归因，用渲染视频和轨迹指标定位瓶颈。",
            level: "进阶",
            minutes: 15,
            keywords: ["evaluation", "failure modes", "debugging", "评估", "排错"],
          },
        ],
      },
    ],
  },
  {
    id: "real",
    title: "第六阶段 · 走向真机",
    summary: "用 GPU 把并行仿真拉到数千环境，换上高自由度真实灵巧手模型，跨越仿真到现实的鸿沟。",
    chapters: [
      {
        id: "scale",
        title: "规模化训练与真机部署",
        summary: "在 5070 笔记本调试、4090 48GB 台式机主力规模化训练，解决感知受限与真机安全落地。",
        lessons: [
          {
            slug: "gpu-parallel",
            title: "GPU 大规模并行：MJX / MuJoCo Playground 与 Isaac Lab",
            summary: "用 4090 48GB 一次并行数千个灵巧手环境把训练从小时缩到分钟，对比 MJX 与 Isaac Lab 的工程取舍。",
            level: "进阶",
            minutes: 18,
            keywords: ["MJX", "MuJoCo Playground", "Isaac Lab", "GPU", "大规模并行"],
          },
          {
            slug: "real-hands",
            title: "换上真实灵巧手：Shadow、Allegro、LEAP",
            summary: "对比 16 至 24 自由度灵巧手的传动、自碰撞、欠驱动与观测差异，迁移你的抓握管线。",
            level: "进阶",
            minutes: 16,
            keywords: ["Shadow Hand", "Allegro Hand", "LEAP Hand", "灵巧手"],
          },
          {
            slug: "asymmetric-distill",
            title: "非对称 Actor-Critic 与师生蒸馏",
            summary: "训练时给 Critic 看仿真特权信息，再通过 DAgger / 师生蒸馏把策略压缩到仅依赖真机可测传感器的学生网络。",
            level: "进阶",
            minutes: 18,
            keywords: ["asymmetric actor-critic", "teacher-student", "privileged info", "非对称", "师生蒸馏"],
          },
          {
            slug: "sim2real",
            title: "Sim-to-Real：系统辨识、延迟与安全部署",
            summary: "校准真机执行器参数与控制延迟，加上力矩限幅、滤波与急停保护，把抓握策略安全落到真手。",
            level: "进阶",
            minutes: 18,
            keywords: ["sim2real", "system identification", "latency", "safety", "真机部署"],
          },
        ],
      },
    ],
  },
]

export const CHAPTERS: Chapter[] = STAGES.flatMap((s) => s.chapters)

export const LESSONS: LessonRef[] = (() => {
  const out: LessonRef[] = []
  let index = 0
  for (const stage of STAGES) {
    for (const chapter of stage.chapters) {
      for (const lesson of chapter.lessons) {
        out.push({
          ...lesson,
          key: `${chapter.id}/${lesson.slug}`,
          chapter,
          stage,
          index: index++,
        })
      }
    }
  }
  return out
})()

const LESSON_MAP = new Map(LESSONS.map((l) => [l.key, l]))
const CHAPTER_MAP = new Map(CHAPTERS.map((c) => [c.id, c]))

export function findLesson(key: string): LessonRef | undefined {
  return LESSON_MAP.get(key)
}

export function findChapter(id: string): Chapter | undefined {
  return CHAPTER_MAP.get(id)
}

export function findStageByChapter(chapterId: string): Stage | undefined {
  return STAGES.find((s) => s.chapters.some((c) => c.id === chapterId))
}

export function lessonPath(key: string): string {
  return `/learn/${key}`
}

export function chapterPath(id: string): string {
  return `/learn/${id}`
}

export function prevNext(key: string): { prev?: LessonRef; next?: LessonRef } {
  const cur = LESSON_MAP.get(key)
  if (!cur) return {}
  return {
    prev: LESSONS[cur.index - 1],
    next: LESSONS[cur.index + 1],
  }
}
