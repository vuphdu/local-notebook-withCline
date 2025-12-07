"""
RAG Proxy Server Entry Point
Run this script to start the proxy server
"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    # Import and run uvicorn
    import uvicorn
    import config
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           Local Notebook RAG Proxy Server                    ║
╠══════════════════════════════════════════════════════════════╣
║  Proxy URL:    http://{config.PROXY_HOST}:{config.PROXY_PORT}/v1                       ║
║  GaussO:       {config.GAUSSO_BASE_URL:<40} ║
║  RAG Enabled:  {str(config.RAG_ENABLED):<40} ║
╚══════════════════════════════════════════════════════════════╝

Configure Cline to use:
  Base URL: http://{config.PROXY_HOST}:{config.PROXY_PORT}/v1
  API Key:  not-needed
""")
    
    uvicorn.run(
        "src.rag_proxy:app",
        host=config.PROXY_HOST,
        port=config.PROXY_PORT,
        log_level="info",
        reload=False
    )
