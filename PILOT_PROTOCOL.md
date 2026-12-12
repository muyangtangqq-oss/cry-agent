# Cry-Agent 家庭试点协议（3–5 户，2 周）

## 1. 目的与边界

验证三件事：

1. 真实家庭噪声、麦克风摆放、婴儿个体差异下，音频分类是否仍可用。
2. 多模态融合（哭声 + 姿态 + 喂养/睡眠上下文 + 温度/噪声）是否比单音频更稳。
3. 家长能否在 10 分钟内给出可用的“原因反馈”，形成自学习闭环。

**边界：本系统不是医疗器械，不提供诊断或治疗建议。** 输出只表示“可能原因”，
不能替代喂养、安抚、就医。出现发热、呼吸异常、抽搐、意识异常、持续尖叫等情况，
立即联系儿科医生或急救，不要等待系统判断。

## 2. 招募与知情同意

- 3–5 个家庭，婴儿 0–12 个月，监护人自愿参加。
- 每户指定一名主要反馈人，确保能稳定使用 14 天。
- 入组前由监护人确认：
  - 已阅读并理解试点目的、数据范围和退出方式；
  - 允许本地保存匿名事件记录；
  - **音频留存单独勾选**，不勾选也能参加；
  - 可随时退出，退出后删除该家庭音频和可识别信息。
- 不收集姓名、住址、电话、婴儿真实姓名。家庭只用 `fam_xxxxxxxx`  pseudonym。
- 设备建议放在家庭自有网络内，默认不上传云端。

## 3. 设备与摆放

| 项目 | 要求 |
|------|------|
| 计算设备 | Mac mini / Jetson Orin Nano / 带摄像头的笔记本 |
| 麦克风 | USB 麦克风，距离婴儿 1–2 m，避免正对空调/风扇 |
| 摄像头 | 俯拍或侧上方，画面包含婴儿手臂和腿部；不用时可遮挡 |
| 温度 | 同一房间，离婴儿 1 m 以上，避免阳光直射 |
| 网络 | 仅用于本地 dashboard；云端 judge 可关闭，国内可切 DeepSeek/Qwen/GLM/Kimi 或本地 Ollama |

首日做一次 5 分钟校准：正常房间噪声、开关门、空调、白噪音机各录 30 秒，
确认没有持续削波（音频峰值长期贴 1.0）。

## 4. 两周流程

### 每天

- 婴儿哭闹时，系统自动或手动触发一次判断。
- 家长在 10 分钟内反馈：
  - 判断正确 → `--correct`
  - 判断错误 → `--cause <真实原因>`
  - 不确定 → 不反馈，不要猜。
- 记录特殊事件：疫苗后、发烧、出牙、旅行、换奶粉、异常长时间哭闹。

### 每周

- 导出一次 `report`，检查反馈覆盖率是否 ≥ 60%。
- 与家长做 10 分钟访谈：误判场景、是否被错误建议干扰、设备是否碍事。
- 不根据单次误判改模型；累计 ≥ 20 条反馈后再看趋势。

## 5. 反馈协议

允许的原因标签：

`hungry`, `sleepy`, `discomfort`, `pain`, `burp`, `lonely`, `startle`,
`temperature`, `unknown`

规则：

- 家长只在有把握时选具体原因；否则选 `unknown`。
- “哭了但喂奶就好了”优先记为 `hungry`；“拍嗝后停止”记为 `burp`。
- 同一事件只记一次，不反复修改。
- 若系统高置信度判断与家长判断冲突，标记为 `high_conflict`，周会重点复盘。

## 6. OOD、非哭声与域漂移处理

- 单条音频被判为 OOD：音频从融合中移除，不再让文本 judge 猜；如果视觉/上下文/
  环境有强证据，输出会标为 `fusion-nonaudio` 且 `trusted=false`。
- 最近 12 条里 8 条 OOD：整个 session 标记为 domain shift，所有事件写入
  `trusted=0`，dashboard/报告显示 `DOMAIN-SHIFT`。
- 家长端文案固定为：“当前环境/麦克风与训练数据差异较大，系统无法可靠判断，
  请按日常经验处理或咨询医生。” 不能输出一个自信的原因。
- 处理动作：检查麦克风距离和增益、换房间复测、补 5–10 条家长反馈；仍然漂移就
  暂停该户的自动判断，只记录事件。
- OOD 门控是止损，不是修复。它只能避免自信错误，不能把跨语料准确率变好。
- Cry Gate 的低阈值只负责发现“可能有哭声”，不能单独证明具体原因。只有
  音频、且哭声概率低于 `audio_only_cause_certainty` 时，系统返回 `unknown`，
  并等待姿态、喂养/睡眠上下文或环境信号补充证据。
- 独立 ExtraTrees 非哭声分类器作为第二道门禁。仅当
  `P(non-cry) >= 0.560` 且主 Cry Gate 的 `P(cry) < 0.60` 时，系统返回
  `unknown`（`model=non-cry-gate`，`trusted=false`），避免风扇、电视低语、
  开门等环境音被当成哭声。高声压或高置信哭声不会被该门禁单独拦截。
- 分组验证中，非哭声 AUC 为 0.9898、哭声误拦率 1.00%、非哭声召回率
  81.95%。这来自公开语料、设备录制和合成/ESC-50 环境混合测试，不能替代
  真实家庭盲测；试点期间仍要记录漏报、误报及其发生场景。
- 当 OOD 门禁判定音频通道陌生或噪声明显时，可使用独立噪声增强 SVM
  辅助具体原因判断。该模型用 ESC-50 fold 2 背景训练、fold 3 背景验证，
  外部环境挑战所属的 fold 1 和挑战源哭声录音均未参与训练。主分类器和
  两道门控也使用同一 source-disjoint 排除契约。8 类独立噪声验证中，
  扩充模型达到 63.4% / 33.2%（总体 / 平衡准确率）；在 source-disjoint
  环境混合测试中，直接原因判断为 3/12，端到端经过 OOD/可信度门禁后为
  3/12，环境片拒绝 14/16。旧的 5/12、4/12 和 16/16 结果受训练泄漏影响，
  不再作为外部泛化证据。
- 新增数据来自 InfantCry-DBL Tier-2：按 SHA-256 去重后使用 1,002 条录音，
  为 `pain` 增加 107 个片段。Tier-2 标签未经来源确认，只作为跨设备辅助域
  数据，不能当作已核实哭因。训练噪声覆盖 3–15 dB。
- 低 SNR `pain` 使用 728 条独立混合片段、3/5/8/10 dB 四个等级、5 折按录音
  分组验证。核心数据与 Tier-2 联合训练把总体识别率从 31.3% 提升到 38.9%；
  再对核心 `pain` 使用 2 倍权重后提升到 43.4%，其中 3 dB 为 37.4%、5 dB
  为 44.5%。Donate 从 8.3% 提升到 11.7%，Dynamic 从 19.1% 提升到 29.4%。
  这些仍是合成/公开语料证据，必须继续用真实家庭反馈验证。
- 噪声原因路径只用于 OOD 音频，置信度阈值 `0.70`，结果仍标记
  `trusted=false`。主模型的 `pain` 结果不会被低边际噪声模型覆盖。
  这一提升仍不足以支持家庭自动干预，真实家庭中的漏报和错因必须继续收集。

## 6.5 每户校准（few-shot）

全局模型在跨语料测试里会塌到多数类基线附近；每户只要提供少量已确认的
录音，就能把判断拉回可用范围。校准在本地完成，不上传原始音频。

评估方式：留一语料当“新家庭”，用该语料 30% 的录音（按录音切分，不按
片段）做校准，其余做测试，5 个随机种子取平均。

| 语料（模拟家庭） | 全局 acc / bal | 每户自动选择 acc / bal | 选中的适配器 |
|---|---:|---:|---|
| Donate-a-Cry | 79.9% / 23.0% | 71.3% / 47.2% | CORAL |
| InfantCry-DBL | 20.5% / 19.6% | 40.8% / 43.4% | 原型 / CORAL+原型 |
| DynamicSuperb | 21.2% / 36.3% | 60.7% / 41.7% | CORAL |
| **三语料均值** | **40.5% / 26.3%** | **57.6% / 44.1%** | — |

注意 Donate 上准确率从 79.9% 降到 71.3%，但平衡准确率从 23.0% 升到
47.2%：校准会把偏向 hungry 的预测拉回少数类，这是监控场景想要的取舍。
CORAL 用到该户未标注音频的均值和协方差（transductive），原型法只用家长
确认过的片段。

```bash
# 至少 10 条“有音频留存 + 家长确认原因”的事件后
python pilot.py calibrate --family fam_xxxxxxxx
# 默认写到 ~/.config/cry-agent/pilot/adapters/<family>.joblib

# 之后的 run 会自动加载；也可显式指定或临时关闭
python pilot.py run --family fam_xxxxxxxx --audio clip.wav
python pilot.py run --family fam_xxxxxxxx --audio clip.wav --no-adapter
```

每户校准仍是研究原型：样本量小、标签来自家长主观判断，可能把个别家庭的
偏差学进去。报告里要同时看 `validation_balanced_accuracy` 和后续真实反馈。

## 7. 指标与成功标准

| 指标 | 目标 | 说明 |
|------|------|------|
| 反馈覆盖率 | ≥ 60% | 有反馈事件 / 总事件 |
| Top-1 准确率 | ≥ 60% | 仅统计有反馈事件 |
| 高置信度误判率 | ≤ 10% | confidence ≥ 0.85 且反馈错误 |
| 延迟 p95 | ≤ 1.5 s | 单次端到端（warm；不含 451 重试） |
| 崩溃/丢事件 | 0 | 连续 7 天无崩溃 |
| 家长主观有用度 | ≥ 3/5 | 周问卷 |
| OOD 误报率 | ≤ 20% | 正常家庭 session 被误标 |

注意：2 周、3–5 户只能发现明显问题，不能证明临床有效性。样本量不足以做
亚组统计，也不应当作疗效证据。

## 8. 安全与退出

- Dashboard 和 API 输出必须带“非诊断”声明。
- 高风险信号（持续尖叫、呼吸异常、面色异常、抽搐）不进入普通分类，
  直接提示联系医生。
- 家长可随时执行 `pilot.py withdraw`：
  - 标记退出；
  - 删除该家庭音频；
  - 保留的匿名事件不再接收新数据。
- 项目结束默认删除原始音频，只保留匿名特征和反馈表；如需保留音频用于训练，
  必须再次征得同意。

## 9. 工程操作

Mac mini 服务启动后，家长可在家用手机打开
`http://<mini-ip>:8000/parent`。页面提供家庭代号选择、待反馈事件、正确/
真实原因/不确定三类反馈；浏览器接口不会返回原始音频或个人可识别信息。

```bash
# 入组（音频留存需单独加 --audio-retention）
python pilot.py init --consent --age-days 42 --audio-retention

# 记录一次判断
python pilot.py run --family fam_xxxxxxxx \
  --audio clip.wav --postures rooting,sucking_fingers \
  --temp 22 --noise 38 --feed-gap 3.0 --sleep-gap 2.0

# 重新训练独立非哭声分类器（不播放音频）
python train_non_cry_gate.py

# 训练 OOD 专用噪声鲁棒原因模型（不播放音频）
python train_noise_robust_cause.py

# 家长反馈
python pilot.py feedback --event 12 --cause hungry
python pilot.py feedback --event 13 --correct

# 周报
python pilot.py report
python pilot.py report --family fam_xxxxxxxx --json

# 匿名导出（默认不带音频）
python pilot.py export --out pilot_export_week1

# 把“有反馈 + 同意留存音频”的事件导出成按原因分目录的训练集
python pilot.py export-training --out pilot_training_set

# 用该户已确认的录音做每户校准（需要音频留存）
python pilot.py calibrate --family fam_xxxxxxxx

# 退出并删除音频
python pilot.py withdraw --family fam_xxxxxxxx
```

`pilot.py` 默认把数据放在 `~/.config/cry-agent/pilot/`，可用
`CRY_AGENT_PILOT_DIR` 或 `--root` 改写。导出时家庭 ID 会做 HMAC 假名化，
CSV 不包含姓名、地址和原始音频路径。

非哭声门禁可用 `CRY_AGENT_NON_CRY_GATE=0` 临时关闭，或用
`CRY_AGENT_NON_CRY_GATE_PATH`、`CRY_AGENT_NON_CRY_THRESHOLD`、
`CRY_AGENT_NON_CRY_PRIMARY_MAX` 覆盖模型路径和两个阈值。调整阈值后必须重新
运行 `test_non_cry_gate.py` 与 `test_environment_audio.py`，并在报告中记录
改动前后的环境误报和哭声拦截数。

噪声原因路径可用 `CRY_AGENT_NOISE_ROBUST_CAUSE=0` 关闭，或用
`CRY_AGENT_NOISE_ROBUST_CAUSE_PATH`、`CRY_AGENT_NOISE_ROBUST_LABEL_PATH`
指定模型和标签编码器。OOD 最低置信度配置在
`fusion.ood_gate.noise_robust_ood_min_confidence`。

## 10. 分析计划

每周导出后看四张表：

1. **混淆矩阵**：哪些原因被稳定混淆（例如 hungry ↔ burp）。
2. **置信度分层**：0.85 以上误判有多少，是否需要调整直出阈值。
3. **信号贡献**：音频错但视觉/上下文对的案例占比。
4. **家庭差异**：是否有某一户显著更差，优先排查麦克风摆放。

只有在跨家庭方向一致时，才考虑改融合权重或重训模型；单户单次误判只进
misjudgment notes，不直接改模型。
