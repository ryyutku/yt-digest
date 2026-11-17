"""MCP server exposing yt-digest as a tool for Claude, Gemini, Cursor, etc.

Run with:  yt-digest-mcp
"""
from mcp.server import MCPServer

from yt_digest.pipeline import run

mcp = MCPServer("yt-digest")


@mcp.tool()
def digest_video(url: str) -> str:
    """Turn a YouTube video into a study document (PDF + DOCX).

    Returns the absolute path to the generated PDF. The document contains:
    - An overview and detailed walkthrough summary
    - Key moments with clickable timestamps
    - A full timestamped transcript
    - Verified screenshots embedded inline

    Args:
        url: YouTube video URL (e.g. https://www.youtube.com/watch?v=...)
    """
    result, docx_path = run(url)
    pdf_path = docx_path.with_suffix(".pdf")
    return str(pdf_path if pdf_path.exists() else docx_path)


def main() -> None:
    """Console entry point for `yt-digest-mcp`."""
    mcp.run()


if __name__ == "__main__":
    main()