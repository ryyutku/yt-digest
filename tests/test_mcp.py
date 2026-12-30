"""Start the real MCP server and talk to it over stdio."""
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parent.parent / "src"

# Replaces the pipeline with one that prints, as the real one does.
SERVER = """
import yt_digest.mcp_server as m
from yt_digest.models import *
def fake(url, **kw):
    print("progress message that must not reach stdout")
    if url == "bad":
        raise ValueError("No API key for groq")
    r = DigestResult(ref=VideoRef(video_id="abcdefghijk", url=url, title="T"),
        transcript=Transcript(segments=[], language="en", duration=1), analysis=Analysis(summary="the summary"))
    return r, None
m.run = fake
m.main()
"""


def test_tools_over_stdio():
    proc = subprocess.Popen(
        [sys.executable, "-c", SERVER], text=True, encoding="utf-8",
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": str(SRC)},
    )

    def send(method, msg_id=None, **params):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if msg_id is not None:
            msg["id"] = msg_id
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        # Every line on stdout must be protocol, or json.loads fails here.
        return json.loads(proc.stdout.readline()) if msg_id is not None else None

    try:
        send("initialize", 1, protocolVersion="2025-06-18", capabilities={},
             clientInfo={"name": "test", "version": "1"})
        send("notifications/initialized")
        tools = {t["name"] for t in send("tools/list", 2)["result"]["tools"]}
        assert tools == {"summarize_video", "digest_video"}
        reply = send("tools/call", 3, name="summarize_video", arguments={"url": "x"})
        assert "the summary" in reply["result"]["content"][0]["text"]
        reply = send("tools/call", 4, name="summarize_video", arguments={"url": "bad"})
        assert reply["result"]["isError"]
        assert "No API key for groq" in reply["result"]["content"][0]["text"]
    finally:
        proc.kill()
