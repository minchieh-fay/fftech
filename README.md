# FFTech: Real-time AI Electronic Teacher

> **Vision**: 创建一个像真人一样自然交流的 AI 老师，不仅能"听"和"说"，还能**边说话边演示** HTML 内容，实现视听同步的沉浸式教学体验。

---

## 1. 产品核心理念 (Core Philosophy)

我们正在构建的是一个**实时交互 (Real-time Interaction)** 的电子老师系统。与传统的"一问一答"式助手不同，FFTech 强调：

*   **沉浸式交流 (Immersive Flow)**: 用户点击"开始"后，连接持续保持。就像打视频电话一样，不需要每次说话都按按钮。
*   **多模态教学 (Multi-modal Teaching)**:
    *   **听 (Audio Input)**: 实时接收孩子的语音。
    *   **说 (Audio Output)**: 像真人老师一样，用亲切、自然的语气回应。
    *   **看 (Dynamic UI)**: **核心差异点**。AI 边说话边在屏幕上生成 HTML 元素、图示、动画或文字板书，实现**音画同步**。

---

## 2. 核心架构设计 (Core Architecture)

### 2.1 LLM 结构化输出 (Structured Output)

每次 LLM 的响应必须是**结构化的 JSON**，包含三部分：

```json
{
  "mode": "replace",
  "segments": [
    {
      "id": "seg_001",
      "text": "从前有一座大山"
    },
    {
      "id": "seg_002", 
      "text": "太阳从山顶升起"
    },
    {
      "id": "seg_003",
      "text": "照亮了整个森林"
    }
  ],
  "html": "<div class='story-scene'><div class='mountain'></div><div class='sun hidden' data-trigger='seg_002'></div><div class='forest hidden' data-trigger='seg_003'></div><div class='audio-controls'><audio id='seg_001' src='seg_001.mp3' onended='playNext(this)'></audio><audio id='seg_002' src='seg_002.mp3' onplay='reveal(\"sun\")' onended='playNext(this)'></audio><audio id='seg_003' src='seg_003.mp3' onplay='reveal(\"forest\")'></audio></div></div>",
  "summary": "讲述了太阳升起照亮森林的故事开头"
}
```

**字段说明**:
- **`mode`**: 更新模式，决定前端如何处理 HTML
  - `"replace"`: 全量替换（场景切换，如从加法题切换到故事）
  - `"append"`: 增量追加（只添加新音频，视觉层不变，如继续讲解同一道题）
- **`segments`**: LLM 想说的话，分段/分句，每段都有唯一 `id`
- **`html`**: 完整的 HTML 片段，包含：
  - **视觉元素**：图片、动画、文字等（可用 `hidden` 类隐藏，等待触发）
  - **音频元素**：`<audio id="{seg_id}" src="{seg_id}.mp3">` 标签
  - **同步脚本**：`onplay`、`onended` 事件绑定，实现音画联动
- **`summary`**: 本轮对话的简短摘要（用于历史压缩，见 2.3 节）

**设计原则**:
- **单一 HTML 源**：所有内容（视觉 + 音频）都在一个 HTML 中，便于 LLM 生成和联动控制
- **智能更新**：通过 `mode` 字段让 LLM 控制是"整体刷新"还是"局部追加"
- **事件驱动同步**：利用 `<audio>` 的原生事件（`onplay`、`onended`）触发视觉变化

### 2.2 后端处理流程 (Backend Pipeline)

```
用户语音 → ASR → 文本 → [History + 新文本] → LLM
                                                ↓
                                    结构化输出 (JSON)
                                                ↓
                        ┌───────────────────────┴───────────────────┐
                        ↓                                           ↓
                TTS 生成音频                                  HTML 直接转发
            (seg_001.mp3, seg_002.mp3...)                          ↓
                        ↓                                      客户端渲染
                保存到静态文件目录
                        ↓
                客户端通过 <audio src="seg_001.mp3"> 加载
```

**关键步骤**:
1. **LLM 输出**: 后端调用 LLM，强制要求返回上述 JSON 格式（使用 Function Calling 或 Structured Output API）。
2. **TTS 批量生成**: 遍历 `segments`，将每段 `text` 丢给 TTS 引擎，生成 `{id}.mp3` 文件。
3. **HTML 转发**: 将 `html` 字段通过 WebSocket 发送给客户端。
4. **音频同步**: 客户端加载 HTML 后，DOM 中的 `<audio>` 标签会自动请求对应的 `.mp3` 文件。

### 2.2.1 语音端点检测 (VAD - Voice Activity Detection)

**核心问题**: 实时对话中，如何判断小孩说完了？

**推荐方案**: **基于音频能量的 VAD + 静音阈值**

使用 `webrtcvad`（Google 开源库）实时分析音频流，检测连续静音来判定说话结束。

#### 实现代码

```python
import webrtcvad
import collections

class SpeechEndpointDetector:
    def __init__(self, 
                 sample_rate=16000,
                 frame_duration_ms=30,
                 silence_threshold_ms=600,
                 vad_aggressiveness=2):
        """
        Args:
            sample_rate: 采样率（Hz）
            frame_duration_ms: 每帧时长（ms），可选 10/20/30
            silence_threshold_ms: 静音阈值（ms），超过此时长判定为说完
            vad_aggressiveness: VAD 灵敏度 0-3，3 最激进
        """
        self.vad = webrtcvad.Vad(vad_aggressiveness)
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.silence_threshold_ms = silence_threshold_ms
        
        self.is_speaking = False
        self.silence_frames = 0
        self.frames_per_threshold = silence_threshold_ms // frame_duration_ms
    
    def process_frame(self, audio_frame):
        """
        处理一帧音频
        
        Args:
            audio_frame: bytes, 音频数据
            
        Returns:
            str: "SPEAKING" | "SILENCE" | "SPEECH_END"
        """
        has_speech = self.vad.is_speech(audio_frame, self.sample_rate)
        
        if has_speech:
            self.is_speaking = True
            self.silence_frames = 0
            return "SPEAKING"
        else:
            if self.is_speaking:
                self.silence_frames += 1
                
                if self.silence_frames >= self.frames_per_threshold:
                    # 检测到说完
                    self.is_speaking = False
                    self.silence_frames = 0
                    return "SPEECH_END"
                
                return "SPEAKING"  # 还在说话，只是短暂停顿
            else:
                return "SILENCE"  # 还没开始说话
```

#### 使用示例

```python
detector = SpeechEndpointDetector(
    sample_rate=16000,
    frame_duration_ms=30,
    silence_threshold_ms=600,  # 儿童建议 600ms
    vad_aggressiveness=2       # 中等灵敏度
)

audio_buffer = []

for frame in audio_stream:
    status = detector.process_frame(frame)
    
    if status == "SPEAKING":
        audio_buffer.append(frame)
    
    elif status == "SPEECH_END":
        # 用户说完了，处理完整音频
        full_audio = b''.join(audio_buffer)
        text = asr_model.transcribe(full_audio)
        response = llm.generate(text)
        
        # 清空缓冲区，准备下一轮
        audio_buffer = []
```

#### 参数调优建议

| 场景 | `silence_threshold_ms` | `vad_aggressiveness` |
|------|----------------------|---------------------|
| **儿童对话**（推荐） | 600-800ms | 2 (中等) |
| 成人快速对话 | 400-500ms | 3 (激进) |
| 嘈杂环境 | 800-1000ms | 1 (保守) |
| 安静环境 | 400-600ms | 3 (激进) |

**为什么选 600ms？**
- ✅ **快速响应**：比"等 3 秒"快 5 倍
- ✅ **容错性好**：允许小孩短暂停顿思考（< 600ms）
- ✅ **误触率低**：不会因为呼吸、咳嗽等噪音误判

**优势**:
- 基于音频信号，不依赖 ASR 速度
- 实时性强，延迟低（< 1 秒）
- 适合儿童的说话节奏（允许停顿思考）

### 2.3 历史管理与压缩 (History Management)

**问题**: 如果一个应用题纠缠很久，历史数据会非常大。

**解决方案**: **滑动窗口 + 摘要压缩**

```python
class SessionHistory:
    def __init__(self):
        self.summary = ""  # 旧对话的摘要
        self.recent_messages = []  # 最近 N 轮的完整对话
        self.max_recent = 5  # 保留最近 5 轮
    
    def add_message(self, role, content, summary=None):
        self.recent_messages.append({"role": role, "content": content})
        
        # 如果超过窗口大小，压缩最旧的一轮
        if len(self.recent_messages) > self.max_recent * 2:
            # 将最旧的 2 条消息（1 轮对话）合并到摘要中
            old_pair = self.recent_messages[:2]
            self.summary += f"\n- 用户问了关于 {old_pair[0]['content'][:20]}... 的问题，AI 回答了 {summary or '相关内容'}。"
            self.recent_messages = self.recent_messages[2:]
    
    def get_context_for_llm(self):
        """返回给 LLM 的上下文"""
        context = []
        if self.summary:
            context.append({"role": "system", "content": f"历史摘要: {self.summary}"})
        context.extend(self.recent_messages)
        return context
```

**优势**:
- **最近的对话保留完整细节**（用户刚说的话，AI 能精确回忆）。
- **旧对话压缩成摘要**（节省 Token，突破上下文窗口限制）。
- **利用 LLM 自己生成的 `summary` 字段**，无需额外请求。

---

## 3. 前端设计 (Frontend Design)

### 3.1 预加载依赖库 (Preload Dependencies)

为了保证动态 HTML 的快速渲染，初始页面需要预加载所有可能用到的库：

```html
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>FFTech - AI 电子老师</title>
  
  <!-- CSS 框架 -->
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/element-plus/dist/index.css" />
  
  <!-- 动画库 -->
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/animate.css/4.1.1/animate.min.css" />
  
  <!-- JavaScript 框架 -->
  <script src="https://cdn.jsdelivr.net/npm/vue@3/dist/vue.global.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/element-plus"></script>
  
  <!-- SVG 动画库 -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.2/gsap.min.js"></script>
  
  <!-- WebSocket 库 -->
  <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
</head>
<body>
  <div id="app">
    <div id="lesson-container">
      <!-- 动态内容将插入这里 -->
    </div>
  </div>
  
  <script>
    const socket = io('ws://localhost:8000');
    
    socket.on('render', (data) => {
      // 接收到 HTML，直接插入
      document.getElementById('lesson-container').innerHTML = data.html;
      
      // 可选：自动播放第一段音频
      const firstAudio = document.querySelector('audio');
      if (firstAudio) firstAudio.play();
    });
  </script>
</body>
</html>
```

### 3.2 智能更新与音画同步 (Intelligent Updates & Audio-Visual Sync)

#### 3.2.1 前端渲染逻辑

根据 LLM 返回的 `mode` 字段，前端采用不同的更新策略：

```javascript
const socket = io('ws://localhost:8000');

socket.on('render', (data) => {
  const container = document.getElementById('lesson-container');
  
  if (data.mode === 'replace') {
    // 场景切换：全量替换
    container.innerHTML = data.html;
    initAudioChain();  // 初始化音频播放链
  } else if (data.mode === 'append') {
    // 继续讲解：只追加新内容
    container.insertAdjacentHTML('beforeend', data.html);
    initAudioChain();  // 重新绑定音频链
  }
  
  // 自动开始播放第一段音频
  const firstAudio = container.querySelector('audio:not([data-played])');
  if (firstAudio) {
    firstAudio.play();
    firstAudio.dataset.played = 'true';
  }
});
```

**更新策略说明**:
- **`replace` 模式**：适用于场景切换（如从数学题切换到讲故事）。整个 DOM 树被替换，旧内容完全清除。
- **`append` 模式**：适用于同一场景的延续（如继续讲解同一道题的下一步）。新 HTML 追加到容器末尾，旧内容保留。

#### 3.2.2 音频自动播放链

实现音频的顺序播放（seg_001 播完自动播 seg_002）：

```javascript
function initAudioChain() {
  const audios = document.querySelectorAll('audio');
  
  audios.forEach((audio, index) => {
    audio.onended = () => {
      // 播完当前音频，自动播放下一个
      if (index + 1 < audios.length) {
        audios[index + 1].play();
      }
    };
  });
}
```

**或者在 LLM 生成的 HTML 中直接嵌入**（推荐，更灵活）：
```html
<audio id="seg_001" src="seg_001.mp3" onended="document.getElementById('seg_002').play()"></audio>
<audio id="seg_002" src="seg_002.mp3" onended="document.getElementById('seg_003').play()"></audio>
<audio id="seg_003" src="seg_003.mp3"></audio>
```

#### 3.2.3 视觉元素的渐进式显示

**场景：讲故事时，说到"太阳升起"，画面上才出现太阳**

**HTML 结构**（LLM 生成）：
```html
<div class="story-scene">
  <div class="mountain"></div>
  <div class="sun hidden" data-trigger="seg_002"></div>
  <div class="forest hidden" data-trigger="seg_003"></div>
  
  <audio id="seg_001" src="seg_001.mp3" onended="playNext(this)"></audio>
  <audio id="seg_002" src="seg_002.mp3" 
         onplay="reveal('sun')" 
         onended="playNext(this)"></audio>
  <audio id="seg_003" src="seg_003.mp3" 
         onplay="reveal('forest')"></audio>
</div>
```

**CSS 样式**：
```css
.hidden {
  opacity: 0;
  transform: scale(0);
  transition: all 0.8s ease-out;
}

.visible {
  opacity: 1;
  transform: scale(1);
}

.sun {
  /* 太阳的样式 */
  animation: rise 2s ease-out;
}

@keyframes rise {
  from { transform: translateY(100px); }
  to { transform: translateY(0); }
}
```

**JavaScript 辅助函数**：
```javascript
function reveal(className) {
  const element = document.querySelector(`.${className}`);
  if (element) {
    element.classList.remove('hidden');
    element.classList.add('visible');
  }
}

function playNext(currentAudio) {
  const nextId = parseInt(currentAudio.id.split('_')[1]) + 1;
  const nextAudio = document.getElementById(`seg_${String(nextId).padStart(3, '0')}`);
  if (nextAudio) nextAudio.play();
}
```

#### 3.2.4 文字高亮跟随音频（可选）

**场景：当前播放哪段话，对应的文字就高亮显示**

**HTML 结构**：
```html
<div class="transcript">
  <p data-audio="seg_001">从前有一座大山</p>
  <p data-audio="seg_002">太阳从山顶升起</p>
  <p data-audio="seg_003">照亮了整个森林</p>
</div>

<audio id="seg_001" src="seg_001.mp3" 
       onplay="highlight('seg_001')" 
       onended="unhighlight('seg_001')"></audio>
```

**JavaScript**：
```javascript
function highlight(segId) {
  document.querySelectorAll('.transcript p').forEach(p => {
    p.classList.remove('active');
  });
  document.querySelector(`[data-audio="${segId}"]`)?.classList.add('active');
}
```

**CSS**：
```css
.transcript p {
  color: #666;
  transition: all 0.3s;
}

.transcript p.active {
  color: #000;
  font-weight: bold;
  background: linear-gradient(120deg, #ffd700 0%, #ffd700 100%);
  background-size: 100% 30%;
  background-position: 0 90%;
  background-repeat: no-repeat;
}
```

---

**总结**：
- **智能更新**：`mode` 字段让 LLM 控制是"刷新场景"还是"追加内容"
- **自动播放**：`onended` 事件链式触发下一段音频
- **音画同步**：`onplay` 事件触发视觉元素的显示/动画
- **文字跟随**：实时高亮当前播放的文本段落

---

## 4. 技术栈选型 (Tech Stack)

| 模块 | 技术选型 | 说明 |
|------|---------|------|
| **ASR** | Whisper / SenseVoice | 支持中英文混合，适合儿童语音 |
| **LLM** | Qwen2.5-7B-Instruct (GGUF) | 支持 Function Calling，可强制结构化输出 |
| **TTS** | sherpa-onnx / CosyVoice | 情感化语音，亲切自然 |
| **后端** | Python + FastAPI + WebSocket | 异步处理，支持长连接 |
| **前端** | Vue 3 + Element Plus | 组件化开发，快速渲染 |

---

## 5. 下一步实现计划 (Implementation Plan)

### Phase 1: 核心验证 (POC)
1. ✅ 确认 LLM 能否稳定输出结构化 JSON（测试 Function Calling）。
2. ✅ 实现 TTS 批量生成脚本（输入 `segments`，输出 `.mp3` 文件）。
3. ✅ 搭建简单的 WebSocket 服务，能推送 HTML 到前端。

### Phase 2: 完整流程
1. 集成 ASR → LLM → TTS 的完整管道。
2. 实现 `SessionHistory` 类，验证滑动窗口压缩效果。
3. 前端实现音画同步（文字高亮 + 自动播放）。

### Phase 3: 优化与打磨
1. 优化 TTS 生成速度（并行生成 or 流式生成）。
2. 添加错误处理（LLM 输出格式错误时的降级方案）。
3. UI 美化（动画效果、过渡动画）。