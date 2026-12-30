# src/yt_digest/mcp_server.py

"""MCP server exposing yt-digest as tools for Claude, Gemini, Cursor, etc.

Run with:  yt-digest-mcp
"""
from __future__ import annotations

import sys
from contextlib import redirect_stdout

try:
    from mcp.server import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from yt_digest.pipeline import run

mcp = MCPServer("yt-digest")


def _run(url: str, **kwargs):
    # stdout carries the MCP protocol, so progress messages must not go there.
    with redirect_stdout(sys.stderr):
        return run(url, **kwargs)


@mcp.tool()
def summarize_video(url: str) -> str:
    """Quickly summarize a YouTube video and return the summary as markdown.

    Use this to answer questions about a video or say what it covers.

    Args:
        url: YouTube video URL (e.g. https://www.youtube.com/watch?v=...)
    """
    result, _ = _run(url, quick=True)
    lines = [f"# {result.ref.title or result.ref.video_id}", "", result.analysis.summary]
    if result.analysis.key_moments:
        lines += ["", "## Worth watching"]
        lines += [
            f"- [{m.title}](https://www.youtube.com/watch?v={result.ref.video_id}"
            f"&t={int(m.timestamp)}s): {m.reason}"
            for m in result.analysis.key_moments
        ]
    return "\n".join(lines)


@mcp.tool()
def digest_video(url: str) -> str:
    """Turn a YouTube video into a study document (PDF + DOCX).

    Takes longer than summarize_video. Returns the absolute path to the PDF, or
    to the DOCX if no PDF could be made. The document contains:
    - An overview and detailed walkthrough summary
    - Key moments with clickable timestamps
    - A full timestamped transcript
    - Verified screenshots embedded inline

    Args:
        url: YouTube video URL (e.g. https://www.youtube.com/watch?v=...)
    """
    _, docx_path = _run(url)
    pdf_path = docx_path.with_suffix(".pdf")
    return str((pdf_path if pdf_path.exists() else docx_path).resolve())


def main() -> None:
    """Console entry point for `yt-digest-mcp`."""
    mcp.run()


if __name__ == "__main__":
    main()
