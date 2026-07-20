# 📺 YouTube Summarizer & QA

Extract a YouTube video's transcript, generate a concise summary, and ask
questions about its content — powered by Google Gemini and a local
[Milvus Lite](https://milvus.io/docs/milvus_lite.md) vector store, wrapped in a
[Gradio](https://www.gradio.app/) UI.

## How it works

1. **Transcript** — fetches the English transcript with `youtube-transcript-api`.
2. **Chunk & embed** — splits the text and embeds it with Gemini
   (`gemini-embedding-001`) via LangChain.
3. **Store** — writes the vectors to a local Milvus Lite file (`milvus_demo.db`).
4. **Summarize / ask** — retrieves the most relevant chunks and passes them to
   `gemini-2.5-flash` for a summary or a RAG-based answer.

## Requirements

- **Python 3.12**
- A **Google Gemini API key** — get one at
  [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

## Setup

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd YouTube_Summarizer

# 2. Create a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# then edit .env and set GOOGLE_API_KEY=...
```

## Run

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

1. Paste a YouTube URL and click **Process Video**.
2. Use the **Summary** tab to generate a summary.
3. Use the **Q&A** tab to ask questions about the video.

### Optional: public sharing

By default the app runs **local-only**. To expose a temporary public Gradio
tunnel to your machine, launch with:

```bash
GRADIO_SHARE=1 python app.py
```

## Project layout

```
app.py                    # Gradio UI and app entrypoint
src/youtube_extractor.py  # Transcript fetching
src/vector_store.py       # Chunking, embeddings, Milvus Lite storage
src/rag_chain.py          # Gemini LLM, summary + RAG Q&A chains
requirements.txt          # Pinned, verified-working dependency set
.env.example              # Template for your API key
```

## Notes

- Dependency versions in `requirements.txt` are pinned to a known-working set;
  see the comments there before upgrading (gradio, pymilvus/milvus-lite, and
  fastapi/starlette are compatibility-sensitive).
- `milvus_demo.db` is a local cache and is recreated on each **Process Video**;
  it is intentionally gitignored.
- Only English transcripts are fetched; videos without captions will error.

## License

[MIT](LICENSE)
