import os
import gradio as gr
from dotenv import load_dotenv

# Compatibility shim for a known gradio 4.44.1 / gradio_client bug 
# Building the API schema fails with "argument of type 'bool' is not iterable"
# when a JSON schema uses a boolean (e.g. `additionalProperties: true`), which
# 500s every page load. Treat non-dict schemas as `Any`.
import gradio_client.utils as _gc_utils

_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs):
    if not isinstance(schema, dict):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils._json_schema_to_python_type = _safe_json_schema_to_python_type
#  end shim 

from src.youtube_extractor import get_transcript
from src.vector_store import chunk_text, store_in_milvus
from src.rag_chain import answer_question, generate_summary

# Load environment variables (e.g. GOOGLE_API_KEY)
load_dotenv()

def process_video(url):
    """Processes the YouTube video and stores its transcript in Milvus."""
    if not url:
        return "Please enter a valid YouTube URL."
        
    try:
        # 1. Get Transcript
        yield "Extracting transcript..."
        transcript = get_transcript(url)
        
        # 2. Chunk Text
        yield "Chunking text..."
        documents = chunk_text(transcript)
        
        # 3. Store in Milvus
        yield f"Generating embeddings and storing {len(documents)} chunks in Milvus..."
        store_in_milvus(documents)
        
        yield "Video processed successfully! You can now generate a summary or ask questions."
    except Exception as e:
        yield f"Error processing video: {str(e)}"

def get_summary():
    """Generates a summary of the processed video."""
    try:
        return generate_summary()
    except Exception as e:
        return f"Error generating summary: {str(e)}"

def ask_question(question, history):
    """Answers a user question based on the video context."""
    if not question:
        return history
    try:
        answer = answer_question(question)
        history.append((question, answer))
        return history, ""
    except Exception as e:
        history.append((question, f"Error: {str(e)}"))
        return history, ""

with gr.Blocks(title="YouTube Summarizer & QA") as demo:
    gr.Markdown("# 📺 YouTube Summarizer & QA Tool")
    gr.Markdown("Extract transcripts, generate summaries, and ask questions using Gemini and Milvus Lite.")
    
    with gr.Row():
        url_input = gr.Textbox(label="YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...", scale=4)
        process_btn = gr.Button("Process Video", variant="primary", scale=1)
    
    status_output = gr.Textbox(label="Status", interactive=False)
    
    process_btn.click(
        fn=process_video,
        inputs=[url_input],
        outputs=[status_output]
    )
    
    with gr.Tabs():
        with gr.TabItem("Summary"):
            summary_btn = gr.Button("Generate Summary")
            summary_output = gr.Markdown()
            summary_btn.click(fn=get_summary, inputs=[], outputs=[summary_output])
            
        with gr.TabItem("Q&A"):
            chatbot = gr.Chatbot(label="Ask about the video")
            msg_input = gr.Textbox(label="Your Question", placeholder="Type your question and press Enter...")
            clear_btn = gr.ClearButton([chatbot, msg_input])
            
            msg_input.submit(
                fn=ask_question,
                inputs=[msg_input, chatbot],
                outputs=[chatbot, msg_input]
            )

if __name__ == "__main__":
    # share=True publishes a public tunnel to your machine on every launch.
    # Set GRADIO_SHARE=1 to enable it explicitly; defaults to local-only.
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(server_name="0.0.0.0", server_port=7860, share=share)
