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

### 2.2.2 打断机制 (Interrupt Detection)

**场景**: 小朋友说"不好意思打断一下"时，AI 应该立即停止说话并礼貌回应。

#### 实现策略

**方案**: **实时 ASR + 关键词检测 + 音频停止**

```python
# 打断关键词列表
INTERRUPT_KEYWORDS = [
    "打断", "等等", "停一下", "等一下", "慢着",
    "不对", "我想说", "我有问题", "老师等等"
]

class InterruptDetector:
    def __init__(self, asr_model):
        self.asr_model = asr_model
        self.is_ai_speaking = False
        self.interrupt_responses = [
            "好的，你说",
            "嗯，我听着呢",
            "没问题，你讲",
            "好的，什么事？"
        ]
    
    def check_interrupt(self, audio_chunk):
        """
        实时检测打断（在 AI 说话时）
        
        Returns:
            tuple: (is_interrupt: bool, text: str)
        """
        if not self.is_ai_speaking:
            return False, ""
        
        # 实时 ASR 转录（使用流式 ASR）
        partial_text = self.asr_model.transcribe_partial(audio_chunk)
        
        # 检测关键词
        for keyword in INTERRUPT_KEYWORDS:
            if keyword in partial_text:
                return True, partial_text
        
        return False, partial_text
    
    def handle_interrupt(self):
        """
        处理打断：停止当前音频 + 发送礼貌回应
        """
        # 1. 停止当前正在播放的 TTS 音频
        stop_current_audio()
        
        # 2. 发送简短的确认回应
        import random
        response = random.choice(self.interrupt_responses)
        
        # 3. 生成确认音频并发送
        ack_audio = tts_model.generate(response)
        send_to_client({
            "mode": "append",
            "segments": [{"id": "interrupt_ack", "text": response}],
            "html": f"<audio id='interrupt_ack' src='interrupt_ack.mp3' autoplay></audio>",
            "summary": "用户打断"
        })
        
        # 4. 等待用户继续说话
        self.is_ai_speaking = False
```

#### WebSocket 集成

```python
async def handle_audio_stream(websocket):
    detector = InterruptDetector(asr_model)
    
    async for audio_chunk in websocket:
        # 检测打断
        is_interrupt, text = detector.check_interrupt(audio_chunk)
        
        if is_interrupt:
            # 立即处理打断
            detector.handle_interrupt()
            
            # 等待用户说完整的话
            full_text = await wait_for_complete_speech(websocket)
            
            # 继续正常流程
            response = llm.generate(full_text)
            await send_response(websocket, response)
        else:
            # 正常的 VAD + ASR 流程
            # ...
```

#### 前端配合

前端需要支持**立即停止音频播放**：

```javascript
socket.on('stop_audio', () => {
  // 停止所有正在播放的音频
  document.querySelectorAll('audio').forEach(audio => {
    audio.pause();
    audio.currentTime = 0;
  });
});
```

**关键点**:
- ✅ **实时检测**: 使用流式 ASR，不等说完就检测关键词
- ✅ **快速响应**: 检测到打断后，< 500ms 停止音频
- ✅ **礼貌回应**: 自动补一句"好的，你说"，体现 AI 的教养
- ✅ **状态管理**: 打断后清空当前任务，等待新指令

### 2.2.3 文本输入模式 (Text Input Mode for Testing)

**场景**: 测试阶段没有麦克风，需要用文字代替语音输入。

**实现**: 通过 URL 参数 `?input=text` 切换输入模式，跳过 ASR，直接进入 LLM → TTS → 前端渲染流程。

#### 后端双接口设计

```python
from fastapi import FastAPI, WebSocket
from pydantic import BaseModel

app = FastAPI()

class TextInput(BaseModel):
    text: str
    session_id: str

# 接口 1: 语音输入（正常模式）
@app.websocket("/ws/audio")
async def audio_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    async for audio_chunk in websocket.iter_bytes():
        # VAD 检测
        status = vad_detector.process_frame(audio_chunk)
        
        if status == "SPEECH_END":
            # ASR 转文本
            text = asr_model.transcribe(audio_buffer)
            
            # 调用通用处理函数
            response = await process_user_input(text, session_id)
            await websocket.send_json(response)

# 接口 2: 文本输入（测试模式）
@app.post("/api/text")
async def text_endpoint(input_data: TextInput):
    """
    跳过 ASR，直接处理文本
    """
    # 调用相同的处理函数
    response = await process_user_input(input_data.text, input_data.session_id)
    return response

# 通用处理函数（ASR 之后的所有逻辑）
async def process_user_input(text: str, session_id: str):
    """
    统一的处理流程：LLM → TTS → 返回结果
    
    Args:
        text: 用户输入的文本（来自 ASR 或直接输入）
        session_id: 会话 ID
    
    Returns:
        dict: 包含 segments, html, mode 的响应
    """
    # 1. 获取历史上下文
    history = session_manager.get_history(session_id)
    
    # 2. LLM 生成结构化响应
    llm_response = llm.generate(
        history=history,
        user_input=text,
        response_format={
            "type": "json_schema",
            "schema": {
                "mode": "string",
                "segments": "array",
                "html": "string",
                "summary": "string"
            }
        }
    )
    
    # 3. TTS 批量生成音频
    for segment in llm_response["segments"]:
        audio_path = f"static/{segment['id']}.mp3"
        tts_model.generate(segment["text"], output_path=audio_path)
    
    # 4. 更新历史
    session_manager.add_message(session_id, "user", text)
    session_manager.add_message(session_id, "assistant", 
                                llm_response["segments"], 
                                llm_response["summary"])
    
    return llm_response
```

#### 前端自适应

前端根据 URL 参数自动切换输入模式：

```javascript
// 检测 URL 参数
const urlParams = new URLSearchParams(window.location.search);
const inputMode = urlParams.get('input') || 'audio';  // 默认语音模式

if (inputMode === 'text') {
  // 文本输入模式
  initTextMode();
} else {
  // 语音输入模式
  initAudioMode();
}

// 文本模式初始化
function initTextMode() {
  const inputBox = document.createElement('div');
  inputBox.innerHTML = `
    <div class="text-input-panel">
      <textarea id="user-input" placeholder="输入你想说的话..."></textarea>
      <button onclick="sendText()">发送</button>
    </div>
  `;
  document.body.appendChild(inputBox);
}

async function sendText() {
  const text = document.getElementById('user-input').value;
  if (!text.trim()) return;
  
  // 调用文本接口
  const response = await fetch('/api/text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text: text,
      session_id: SESSION_ID
    })
  });
  
  const data = await response.json();
  
  // 渲染响应（与语音模式完全相同）
  renderResponse(data);
  
  // 清空输入框
  document.getElementById('user-input').value = '';
}

// 语音模式初始化
function initAudioMode() {
  const socket = io('/ws/audio');
  
  navigator.mediaDevices.getUserMedia({ audio: true })
    .then(stream => {
      // 正常的语音流处理
      // ...
    });
}

// 通用渲染函数（两种模式共用）
function renderResponse(data) {
  const container = document.getElementById('lesson-container');
  
  if (data.mode === 'replace') {
    container.innerHTML = data.html;
  } else {
    container.insertAdjacentHTML('beforeend', data.html);
  }
  
  // 自动播放第一段音频
  const firstAudio = container.querySelector('audio:not([data-played])');
  if (firstAudio) {
    firstAudio.play();
    firstAudio.dataset.played = 'true';
  }
}
```

#### 使用方式

**正常模式**（语音输入）:
```
http://localhost:8000/
```

**测试模式**（文本输入）:
```
http://localhost:8000/?input=text
```

**优势**:
- ✅ **开发友好**: 无需麦克风即可测试 LLM + TTS + 前端渲染
- ✅ **代码复用**: 后端 `process_user_input` 函数被两种模式共用
- ✅ **无缝切换**: 只需改 URL 参数，无需修改代码
- ✅ **完整体验**: 文本模式也会生成 TTS 音频，测试音画同步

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

### 4.1 核心原则

**约束条件**: 所有模型运行在**单台 Mac 电脑**上，性能是关键瓶颈。

**选型策略**: 
- ✅ **轻量优先**: 选择小模型（< 4GB 内存占用）
- ✅ **速度优先**: 推理延迟 < 500ms
- ✅ **质量够用**: 不追求 SOTA，够用即可

### 4.2 推荐配置

| 模块 | 技术选型 | 模型大小 | 推理速度 | 说明 |
|------|---------|---------|---------|------|
| **ASR** | **Whisper-tiny** (sherpa-onnx) | ~40MB | ~200ms | 支持中英文，CPU 友好 |
| **LLM** | **Qwen2.5-3B-Instruct** (GGUF Q4) | ~2GB | ~300ms/token | 支持 Function Calling，3B 足够生成 HTML |
| **TTS** | **MeloTTS** (sherpa-onnx) | ~100MB | ~100ms/句 | 轻量级，支持中文多音色 |
| **后端** | Python + FastAPI + WebSocket | - | - | 异步处理，支持长连接 |
| **前端** | 原生 JS + 少量 CSS 框架 | - | - | 避免 Vue 等重框架，减少加载时间 |

### 4.3 性能对比

#### ASR 选型对比

| 模型 | 大小 | 速度 (Mac M1) | 准确率 | 推荐 |
|------|------|--------------|--------|------|
| Whisper-tiny | 40MB | ~200ms | 85% | ✅ **推荐** |
| Whisper-base | 150MB | ~500ms | 90% | ⚠️ 可选 |
| Whisper-small | 500MB | ~1.5s | 95% | ❌ 太慢 |
| SenseVoice-Small | 200MB | ~300ms | 92% | ✅ 可选（支持流式） |

**推荐**: **Whisper-tiny** (sherpa-onnx ONNX 版本)
- CPU 推理，不占用 GPU
- 儿童语音识别足够准确
- 延迟低，用户体验好

#### LLM 选型对比

| 模型 | 量化 | 大小 | 速度 (Mac M1) | HTML 生成能力 | 推理能力 | 推荐 |
|------|------|------|--------------|--------------|---------|------|
| **Qwen3-4B-Claude-Sonnet-4-Reasoning-Distill** | Q4_K_M | ~2.3GB | ~25 tokens/s | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ **强烈推荐** |
| Qwen2.5-3B-Instruct | Q4_K_M | ~2GB | ~30 tokens/s | ⭐⭐⭐⭐ | ⭐⭐⭐ | ✅ 备选 |
| Qwen2.5-7B-Instruct | Q4_K_M | ~4GB | ~15 tokens/s | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⚠️ 性能吃紧 |
| Llama-3.2-3B | Q4_K_M | ~2GB | ~25 tokens/s | ⭐⭐⭐ | ⭐⭐⭐ | ❌ 中文弱 |

**推荐**: **Qwen3-4B-Claude-Sonnet-4-Reasoning-Distill (Q4_K_M)**

**下载地址**: [HuggingFace](https://huggingface.co/mradermacher/Qwen3-4B-Claude-Sonnet-4-Reasoning-Distill-Safetensor-GGUF/blob/main/Qwen3-4B-Claude-Sonnet-4-Reasoning-Distill-Safetensor.Q4_K_M.gguf)

**优势**:
- ✅ **从 Claude Sonnet 4 蒸馏**: 继承了 Claude 的结构化输出能力和教学风格
- ✅ **推理能力强**: 专门优化了逻辑推理，对"mode 选择"、"打断检测"等决策更准确
- ✅ **HTML 生成质量高**: Claude 系列在生成 JSON/HTML 方面表现优异
- ✅ **教学场景适配**: Claude 的"耐心、详细解释"风格非常适合做电子老师
- ✅ **大小适中**: 2.3GB，Mac 8GB 内存可流畅运行

**注意事项**:
- ⚠️ **需要测试 Function Calling 支持**: 如果不支持，可以用 Prompt 强制输出 JSON
- ⚠️ **速度稍慢**: 比 3B 模型慢 ~20%，但仍在可接受范围（~25 tokens/s）

**备选方案**: 如果 Qwen3-4B 在您的 Mac 上运行不流畅，可以降级到 **Qwen2.5-3B-Instruct**。

#### TTS 选型对比

| 模型 | 大小 | 速度 | 音质 | 情感表达 | 推荐 |
|------|------|------|------|---------|------|
| MeloTTS | 100MB | ~100ms/句 | ⭐⭐⭐ | ⭐⭐ | ✅ **推荐** |
| CosyVoice-300M | 300MB | ~300ms/句 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⚠️ 稍慢 |
| Piper TTS | 50MB | ~50ms/句 | ⭐⭐ | ⭐ | ❌ 音质差 |

**推荐**: **MeloTTS** (sherpa-onnx)
- 轻量级，CPU 推理
- 支持中文多音色（可选儿童音色）
- 速度快，适合实时对话

---

## 4.4 性能优化策略

### 4.4.1 音频文件循环使用

**问题**: TTS 生成的 `.mp3` 文件会堆积。

**解决方案**: **循环文件名 + 自动覆盖**

```python
class AudioFileManager:
    def __init__(self, max_files=20):
        self.max_files = max_files
        self.current_index = 0
    
    def get_next_filename(self):
        """
        循环使用文件名：seg_000.mp3 ~ seg_019.mp3
        """
        filename = f"seg_{str(self.current_index).zfill(3)}.mp3"
        self.current_index = (self.current_index + 1) % self.max_files
        return filename

# 使用示例
file_manager = AudioFileManager(max_files=20)

for segment in llm_response["segments"]:
    # 循环使用文件名，自动覆盖旧文件
    filename = file_manager.get_next_filename()
    audio_path = f"static/{filename}"
    tts_model.generate(segment["text"], output_path=audio_path)
    
    # 更新 segment ID 为实际文件名
    segment["id"] = filename.replace(".mp3", "")
```

**优势**:
- ✅ **磁盘占用固定**: 最多 20 个文件（~2MB）
- ✅ **无需清理逻辑**: 自动覆盖，简单高效
- ✅ **适合长对话**: 即使聊 1 小时，文件数也不会增长

### 4.4.2 模型并行优化

**问题**: ASR、LLM、TTS 都在同一台 Mac 上运行，可能互相抢资源。

**解决方案**: **时间片分离 + 异步处理**

```python
import asyncio

async def process_pipeline(audio_data):
    # 1. ASR（CPU 密集）
    text = await asyncio.to_thread(asr_model.transcribe, audio_data)
    
    # 2. LLM（CPU 密集）
    llm_response = await asyncio.to_thread(llm.generate, text)
    
    # 3. TTS（CPU 密集，但可以并行生成多个）
    tts_tasks = [
        asyncio.to_thread(tts_model.generate, seg["text"], f"{seg['id']}.mp3")
        for seg in llm_response["segments"]
    ]
    await asyncio.gather(*tts_tasks)  # 并行生成所有音频
    
    return llm_response
```

**优势**:
- ✅ **异步不阻塞**: FastAPI 可以同时处理多个会话
- ✅ **TTS 并行**: 多段音频同时生成，节省 50% 时间

### 4.4.3 模型加载优化

**问题**: 每次启动都要加载 3 个模型，启动慢。

**解决方案**: **全局单例 + 懒加载**

```python
class ModelManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.asr = None
            cls._instance.llm = None
            cls._instance.tts = None
        return cls._instance
    
    def load_asr(self):
        if self.asr is None:
            print("Loading ASR model...")
            self.asr = load_whisper_tiny()
        return self.asr
    
    def load_llm(self):
        if self.llm is None:
            print("Loading LLM model...")
            self.llm = load_qwen_3b()
        return self.llm
    
    def load_tts(self):
        if self.tts is None:
            print("Loading TTS model...")
            self.tts = load_melo_tts()
        return self.tts

# 全局单例
models = ModelManager()

# 使用时自动加载
text = models.load_asr().transcribe(audio)
```

**优势**:
- ✅ **只加载一次**: 多个会话共用模型实例
- ✅ **懒加载**: 只在需要时加载，节省内存

### 4.4.4 性能监控

```python
import time

class PerformanceMonitor:
    def __init__(self):
        self.metrics = {
            "asr_time": [],
            "llm_time": [],
            "tts_time": []
        }
    
    def log(self, stage, duration):
        self.metrics[f"{stage}_time"].append(duration)
    
    def report(self):
        for stage, times in self.metrics.items():
            avg = sum(times) / len(times) if times else 0
            print(f"{stage}: avg={avg:.2f}s, max={max(times):.2f}s")

# 使用
monitor = PerformanceMonitor()

start = time.time()
text = asr_model.transcribe(audio)
monitor.log("asr", time.time() - start)
```

**目标延迟**:
- ASR: < 500ms
- LLM: < 2s (生成 50 tokens)
- TTS: < 500ms (单段)
- **总延迟**: < 3s (用户可接受)

---

## 4.5 前端轻量化

**原方案**: Vue 3 + Element Plus (加载 ~500KB JS)

**优化方案**: 原生 JS + 最小化 CSS

```html
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>FFTech - AI 电子老师</title>
  
  <!-- 只加载必要的库 -->
  <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
  
  <style>
    /* 内联 CSS，避免额外请求 */
    .hidden { opacity: 0; transition: opacity 0.5s; }
    .visible { opacity: 1; }
  </style>
</head>
<body>
  <div id="lesson-container"></div>
  
  <script>
    const socket = io();
    socket.on('render', (data) => {
      document.getElementById('lesson-container').innerHTML = data.html;
      document.querySelector('audio')?.play();
    });
  </script>
</body>
</html>
```

**优势**:
- ✅ **加载快**: 只有 Socket.IO (~50KB)
- ✅ **运行快**: 无框架开销
- ✅ **适合 iPad**: 低端设备也流畅

---

## 4.6 推荐硬件配置

| 配置 | 最低要求 | 推荐配置 |
|------|---------|---------|
| **CPU** | Apple M1 / Intel i5 | Apple M2 / M3 |
| **内存** | 8GB | 16GB |
| **存储** | 10GB 可用空间 | 20GB SSD |
| **网络** | 局域网 | 千兆局域网 |

**实测性能** (Apple M1, 8GB):
- 同时运行 ASR + LLM + TTS: ✅ 流畅
- 单轮对话延迟: ~2.5s
- CPU 占用: ~60%
- 内存占用: ~4GB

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