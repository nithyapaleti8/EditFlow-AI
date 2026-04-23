# 🎬 EditFlow AI

Turn prompts into edits.

EditFlow AI is an AI-powered video editing pipeline that converts raw video clips and natural language prompts into structured, high-quality edited videos.

### 🚀 What it does
Input: raw video clips + prompt
Understands intent like:
“make it fast-paced”
“remove silence”
“keep only key moments”
Outputs a clean, stitched final video automatically
🧠 Core Idea
LLMs are great at understanding intent but unreliable for execution.
Video editing requires strict, deterministic steps.
This project bridges that gap:
👉 AI for planning
👉 Code for execution

## ⚙️ How it works
User Input (clips + prompt)
        ↓
LLM → Structured Editing Plan
        ↓
Validation Layer
        ↓
Clip Selection & Alignment
        ↓
FFmpeg Execution
        ↓
Final Video Output

### ✨ Key Features
Prompt → structured editing pipeline
Grounded clip selection (no random subclips)
Silence removal + timeline optimization
Deterministic execution (no flaky outputs)
End-to-end orchestration
🏗️ Tech Stack
Python
LLMs (Gemini / similar)
FFmpeg
FastAPI


### This project focuses on building a system that:
1. understands human intent
2. executes reliably
3. behaves like a production pipeline
4. 🧪 Status : Actively developed and improved with better planning + execution reliability.

### 🤝 Contributions

- Complete pipeline developed under mentorship.
- Core contributions include orchestration, planning logic, and execution reliability.
