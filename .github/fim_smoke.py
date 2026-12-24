import http.server
import json
import os
import subprocess
import tempfile
import threading

model = "JetBrains/Mellum-4b-base"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        print(self.path, body)
        assert self.path == "/v1/completions" and body["model"] == model
        assert (
            body["prompt"]
            == "<fim_prefix>def add(a, b):\n    return <fim_suffix>\n<fim_middle>"
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"choices":[{"text":"a + b"}]}')


server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as home:
    p = subprocess.Popen(
        ["target/release/llm-ls"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=dict(os.environ, HOME=home),
    )

    def send(method, params, id=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if id:
            msg["id"] = id
        buf = json.dumps(msg).encode()
        p.stdin.write(b"Content-Length: %d\r\n\r\n" % len(buf) + buf)
        p.stdin.flush()
        while id:
            header = p.stdout.readline()
            assert header
            n = int(header.split(b":")[1])
            while (line := p.stdout.readline()) != b"\r\n":
                assert line
            r = json.loads(p.stdout.read(n))
            print(r)
            assert r.get("method") != "window/showMessage"
            if r.get("id") == id:
                return r["result"]

    try:
        send("initialize", {"capabilities": {}}, 1)
        send("initialized", {})
        uri = "file:///smoke.py"
        send(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "version": 1,
                    "languageId": "python",
                    "text": "def add(a, b):\n    return \n",
                }
            },
        )
        result = send(
            "llm-ls/getCompletions",
            {
                "textDocument": {"uri": uri},
                "position": {"line": 1, "character": 11},
                "backend": "llamacpp",
                "url": f"http://127.0.0.1:{server.server_port}",
                "tokensToClear": [],
                "contextWindow": 1024,
                "tlsSkipVerifyInsecure": False,
                "fim": {
                    "enabled": True,
                    "prefix": "<fim_prefix>",
                    "suffix": "<fim_suffix>",
                    "middle": "<fim_middle>",
                },
            },
            2,
        )
        assert result["completions"][0]["generated_text"] == "a + b"
    finally:
        p.terminate()
        p.wait(timeout=5)
        server.shutdown()
