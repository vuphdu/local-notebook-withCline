"""
Startup script - Run both RAG Proxy and Gradio UI
"""
import subprocess
import sys
import time
import threading
import webbrowser


def run_proxy():
    """Run the RAG Proxy server."""
    subprocess.run([sys.executable, "-m", "src.rag_proxy"])


def run_ui():
    """Run the Gradio UI."""
    subprocess.run([sys.executable, "app.py"])


def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║         Local Notebook RAG System Launcher                   ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Choose what to run:                                         ║
║                                                              ║
║    1. RAG Proxy Server (for Cline integration)               ║
║    2. Gradio UI (for document upload & manual query)         ║
║    3. Both (recommended for first-time setup)                ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        print("\n🚀 Starting RAG Proxy Server...")
        print("   Configure Cline: Base URL = http://127.0.0.1:8000/v1")
        run_proxy()
    
    elif choice == "2":
        print("\n🚀 Starting Gradio UI...")
        print("   Open http://127.0.0.1:7860 in your browser")
        run_ui()
    
    elif choice == "3":
        print("\n🚀 Starting both servers...")
        print("   RAG Proxy: http://127.0.0.1:8000/v1")
        print("   Gradio UI: http://127.0.0.1:7860")
        
        # Run proxy in background thread
        proxy_thread = threading.Thread(target=run_proxy, daemon=True)
        proxy_thread.start()
        
        time.sleep(2)  # Wait for proxy to start
        
        # Run UI in main thread
        run_ui()
    
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)


if __name__ == "__main__":
    main()
