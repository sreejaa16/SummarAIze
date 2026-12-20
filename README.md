# ✨ SummarAIze

Upload a video or paste a YouTube link and get a quick, structured read on what's in it: the transcript, key phrases, sentiment, a toxicity check, translations, a rough timeline and the main scene changes.

Built with Streamlit, Whisper and Hugging Face models.

<!-- Add a screenshot or GIF here: ![SummarAIze demo](docs/demo.gif) -->

## What it does

Give it a video (`.mp4`, `.mkv`, `.webm`) or a YouTube URL, and it produces:

| Output | How |
|---|---|
| 📄 **Transcript** | Speech-to-text with OpenAI Whisper (`small` model) |
| 🔑 **Keywords** | Top 10 key phrases with KeyBERT on `all-MiniLM-L6-v2` embeddings |
| 🙂 **Sentiment** | DistilBERT fine-tuned on SST-2 |
| ☢️ **Toxicity** | Detoxify (`original`), flags any category scoring above 0.5 |
| 📝 **Translations** | English, Hindi and Telugu via `deep-translator` |
| 🕒 **Timeline** | The transcript split into 5 evenly spaced chapters |
| 🖼️ **Scene frames** | Frames where the picture changes sharply (OpenCV frame differencing), up to 10 shown |

## How it works

```mermaid
flowchart LR
    A[Upload or YouTube URL] --> B[yt-dlp / file save]
    B --> C[FFmpeg: extract audio]
    C --> D[Whisper: transcript]
    D --> E[KeyBERT keywords]
    D --> F[Sentiment]
    D --> G[Toxicity]
    D --> H[Translations]
    D --> I[Timeline]
    B --> J[OpenCV: scene frames]
```

## Run it locally

**You'll need:** Python 3.10 or 3.11 (best compatibility with Whisper and PyTorch) and [FFmpeg](https://ffmpeg.org/download.html) installed on your system.

```bash
# 1. Clone
git clone https://github.com/sreejaa16/SummarAIze.git
cd SummarAIze

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

Then open **http://localhost:8501**.

> **First run is slow.** The models download on first use (roughly 1 GB or more in total), and Whisper runs much faster on a GPU. It uses CUDA automatically if available.

On Streamlit Community Cloud, `packages.txt` installs FFmpeg for you.

## Project layout

```
SummarAIze/
├── app.py               # The whole Streamlit app: UI + processing pipeline
├── requirements.txt     # Python dependencies
├── packages.txt         # System packages for Streamlit Cloud (ffmpeg)
└── .streamlit/config.toml
```

## Honest limitations

I'd rather be upfront about what this does and doesn't do:

- The **timeline** is a simple even split of the transcript, not a topic-aware chapter detection.
- **Sentiment** only looks at the first 512 characters of the transcript.
- **Translations** use a free translation service, so very long transcripts may be slow or truncated.
- Models load on every click of *Summarize*, which makes repeated runs slower than they need to be.

## Roadmap

- [ ] Cache models between runs (`st.cache_resource`)
- [ ] Real summary using an LLM, plus topic-based chapters
- [ ] Pin dependency versions and add a Dockerfile
- [ ] Add a live demo link

## Tech stack

Python · Streamlit · PyTorch · OpenAI Whisper · Hugging Face Transformers · Sentence-Transformers · KeyBERT · Detoxify · OpenCV · FFmpeg · yt-dlp
