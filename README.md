# Yeti AI — Local Web UI for Ollama

A sleek, ChatGPT-style web interface for chatting with local LLMs via [Ollama](https://ollama.com). Features multi-model support, vision pipelines, TavernAI character cards, and granular parameter control — all running 100% offline on localhost.

![Yeti AI](https://img.shields.io/badge/Yeti_AI-Local_LLM-8b5cf6?style=for-the-badge)

## Features

- **Multi-Model Selector** — Switch between Dolphin, Qwen (vision), Gemma, and more
- **Vision Pipeline** — Qwen3-VL analyzes images → Dolphin responds with context
- **Direct Vision Mode** — Send images straight to Qwen for native vision
- **Chat-Only Mode** — Use Qwen as a pure text model (no vision pipeline)
- **TavernAI Character Cards** — Import PNG/JPEG/JSON character cards
- **Character Creator** — Build characters from scratch with AI-assisted generation
- **Character Library** — Save, edit, and manage your characters
- **User Persona** — Set your name and description for personalized interactions
- **Granular Parameters** — Full control over temperature, top_p, top_k, context window, mirostat, and more
- **Think Mode** — Enable reasoning with collapsible thought process blocks
- **Temporary Chat** — Ephemeral conversations that aren't saved
- **Continue Generation** — Resume interrupted or cut-off responses
- **Clipboard Paste** — Paste images directly from clipboard
- **Drag & Drop** — Drop images anywhere to attach them
- **Markdown Rendering** — Code blocks, tables, lists, and more
- **Responsive Design** — Works on desktop and mobile
- **Fully Offline** — No external CDNs or API calls

## Prerequisites

- [Python 3.8+](https://python.org)
- [Ollama](https://ollama.com) running locally
- Required models pulled in Ollama:
  ```bash
  ollama pull dolphin3:8b
  ollama pull qwen3-vl:4b
  # Optional:
  ollama pull gemma4:e4b
  ```

## Quick Start

```bash
# Clone the repo
git clone https://github.com/deeyeti/yeti-webui.git
cd yeti-webui

# Install dependencies
pip install -r requirements.txt

# Make sure Ollama is running
ollama serve

# Start the web UI
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

## Project Structure

```
yeti-webui/
├── app.py              # Flask backend — API routes, vision pipeline, character parsing
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Main HTML template
├── static/
│   ├── style.css       # Full stylesheet (dark theme, responsive)
│   └── script.js       # Frontend logic — chat, settings, characters
└── characters/         # Saved character JSON files
```

## License

MIT
