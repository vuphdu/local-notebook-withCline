"""
Local Notebook RAG - Gradio UI Application
A simple interface for document upload and RAG querying
"""
import gradio as gr
from pathlib import Path
import tempfile
import shutil

from src.rag_service import RAGService
import config


# Initialize RAG service (lazy loading for embedding model)
rag_service = None


def get_rag_service():
    """Get or create the RAG service instance."""
    global rag_service
    if rag_service is None:
        rag_service = RAGService()
    return rag_service


def process_uploaded_files(files):
    """Process uploaded files and add to knowledge base."""
    if not files:
        return "⚠️ No files uploaded"
    
    rag = get_rag_service()
    results = []
    
    for file in files:
        try:
            result = rag.process_file(file.name)
            results.append(f"✅ {Path(file.name).name}: {result['chunks_created']} chunks created")
        except Exception as e:
            results.append(f"❌ {Path(file.name).name}: {str(e)}")
    
    # Get updated stats
    stats = rag.get_stats()
    summary = f"\n\n📊 **Knowledge Base Stats:**\n- Total chunks: {stats['total_chunks']}\n- Sources: {len(stats['sources'])}"
    
    return "\n".join(results) + summary


def query_knowledge_base(question, top_k, auto_copy):
    """Query the knowledge base and return formatted context."""
    if not question.strip():
        return "⚠️ Please enter a question", "", ""
    
    rag = get_rag_service()
    
    if auto_copy:
        result = rag.query_and_copy(question, top_k=int(top_k))
    else:
        result = rag.query(question, top_k=int(top_k))
    
    if result['status'] == 'no_results':
        return "⚠️ No relevant documents found. Please upload some documents first.", "", ""
    
    # Format sources display
    sources = "\n".join([f"• {s}" for s in result.get('sources', [])])
    
    # Clipboard status
    clipboard_msg = ""
    if auto_copy:
        if result.get('clipboard') == 'copied':
            clipboard_msg = "\n\n✅ **Context copied to clipboard!** Paste into Cline to use."
        else:
            clipboard_msg = f"\n\n⚠️ Clipboard: {result.get('clipboard', 'unknown')}"
    
    return (
        f"📚 **Found {result['results_count']} relevant chunks**{clipboard_msg}",
        result['formatted_prompt'],
        sources
    )


def copy_to_clipboard(text):
    """Copy text to clipboard."""
    try:
        import pyperclip
        pyperclip.copy(text)
        return "✅ Copied to clipboard!"
    except Exception as e:
        return f"❌ Failed to copy: {str(e)}"


def get_current_stats():
    """Get current knowledge base statistics."""
    try:
        rag = get_rag_service()
        stats = rag.get_stats()
        
        sources_list = "\n".join([f"• {Path(s).name}" for s in stats['sources']]) or "No documents yet"
        
        return f"""
### 📊 Knowledge Base Statistics

| Metric | Value |
|--------|-------|
| Total Chunks | {stats['total_chunks']} |
| Documents | {len(stats['sources'])} |
| Embedding Model | {stats['embedding_model'].split('/')[-1]} |
| Storage | {stats['persist_directory']} |

### 📁 Indexed Documents
{sources_list}
"""
    except Exception as e:
        return f"Error loading stats: {str(e)}"


def clear_knowledge_base():
    """Clear all documents from the knowledge base."""
    rag = get_rag_service()
    result = rag.clear_all()
    return "🗑️ Knowledge base cleared successfully!"


# Create Gradio interface
with gr.Blocks(
    title="Local Notebook RAG",
    theme=gr.themes.Soft(),
    css="""
    .container { max-width: 1200px; margin: auto; }
    .header { text-align: center; margin-bottom: 20px; }
    .formatted-output { font-family: monospace; white-space: pre-wrap; }
    """
) as app:
    
    gr.Markdown("""
    # 📚 Local Notebook RAG for Developers
    
    **Enhance your Cline + GaussO workflow with team-specific technical documentation**
    
    1. **Upload** your technical documents (PDF, Markdown, Word, Text)
    2. **Query** to find relevant information
    3. **Copy** the formatted context to Cline
    """)
    
    with gr.Tabs():
        # Tab 1: Document Upload
        with gr.TabItem("📄 Upload Documents"):
            with gr.Row():
                with gr.Column(scale=2):
                    file_upload = gr.File(
                        label="Upload Documents",
                        file_count="multiple",
                        file_types=[".pdf", ".md", ".txt", ".docx"],
                        type="filepath"
                    )
                    upload_btn = gr.Button("🚀 Process Documents", variant="primary")
                
                with gr.Column(scale=1):
                    upload_result = gr.Markdown(label="Processing Result")
            
            upload_btn.click(
                fn=process_uploaded_files,
                inputs=[file_upload],
                outputs=[upload_result]
            )
        
        # Tab 2: Query
        with gr.TabItem("🔍 Query"):
            with gr.Row():
                with gr.Column(scale=2):
                    question_input = gr.Textbox(
                        label="Your Question",
                        placeholder="Enter your question about the documentation...",
                        lines=3
                    )
                    
                    with gr.Row():
                        top_k_slider = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=5,
                            step=1,
                            label="Number of results"
                        )
                        auto_copy_checkbox = gr.Checkbox(
                            label="Auto-copy to clipboard",
                            value=True
                        )
                    
                    query_btn = gr.Button("🔍 Search", variant="primary")
                
                with gr.Column(scale=1):
                    query_status = gr.Markdown(label="Status")
                    sources_output = gr.Markdown(label="Sources")
            
            formatted_output = gr.Textbox(
                label="📋 Formatted Context for Cline (Copy this to Cline)",
                lines=15,
                show_copy_button=True
            )
            
            copy_btn = gr.Button("📋 Copy to Clipboard")
            copy_status = gr.Markdown()
            
            query_btn.click(
                fn=query_knowledge_base,
                inputs=[question_input, top_k_slider, auto_copy_checkbox],
                outputs=[query_status, formatted_output, sources_output]
            )
            
            copy_btn.click(
                fn=copy_to_clipboard,
                inputs=[formatted_output],
                outputs=[copy_status]
            )
        
        # Tab 3: Settings & Stats
        with gr.TabItem("⚙️ Settings"):
            stats_display = gr.Markdown()
            
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refresh Stats")
                clear_btn = gr.Button("🗑️ Clear All Documents", variant="stop")
            
            clear_result = gr.Markdown()
            
            refresh_btn.click(
                fn=get_current_stats,
                outputs=[stats_display]
            )
            
            clear_btn.click(
                fn=clear_knowledge_base,
                outputs=[clear_result]
            )
            
            # Load stats on tab load
            app.load(
                fn=get_current_stats,
                outputs=[stats_display]
            )
    
    gr.Markdown("""
    ---
    **Usage Tips:**
    - Upload technical documentation specific to your team
    - Query with natural language questions
    - Copy the formatted context and paste into Cline
    - GaussO will use the context to provide accurate answers
    """)


if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )
