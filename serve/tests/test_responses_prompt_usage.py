"""Responses usage for prompts tokenized by the engine."""
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"

# a text-prompt engine that counts words: it answers PT with that count, and the server must pass it through
FAKE = r'''import sys
def say(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
say("INFO engine=fake text_prompt=1")
say("READY 4096 stop")
rd = sys.stdin.buffer
while True:
    head = rd.readline()
    if not head or head.startswith(b"QUIT"):
        break
    f = head.decode().split()
    if f[0] == "GENT":
        nbytes = int([w for w in f[2:] if "=" not in w][0])
        body = rd.read(nbytes)
        open(sys.argv[1], "ab").write(head + body + b"|")
        n = len(body.decode("utf-8", "replace").split())
        say("PT %d %s" % (n, f[1]))
        say("PP %d %d 0 100" % (n, n))
        say("T 7")
        say("DONE 1 %d 1.0 1.0 stop" % n)
    else:
        break
'''


class PromptUsage(unittest.TestCase):
    def run_one(self, stream: bool):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_engine.py"
            script.write_text(FAKE, encoding="utf-8")
            seen = Path(d) / "seen.bin"
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), str(seen), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [])
                svc = Service(engine, ByteTokenizer(), ChatTemplate.from_file(TEMPLATE))
                httpd = serve(svc, host="127.0.0.1", port=0)
                port = httpd.server_address[1]
                text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
                body = {"model": "basalt", "max_output_tokens": 8, "stream": stream,
                        "input": [{"type": "message", "role": "user", "content": text}]}
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/responses",
                                             json.dumps(body).encode(), {"Content-Type": "application/json"})
                r = urllib.request.urlopen(req, timeout=30)
                if stream:                                    # the closing response object carries the usage
                    usage, event = None, ""
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if line.startswith("event:"):
                            event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:") and event.startswith("response."):
                            obj = json.loads(line.split(":", 1)[1])
                            if isinstance(obj.get("response"), dict) and "usage" in obj["response"]:
                                usage = obj["response"]["usage"]
                    self.assertIsNotNone(usage, "the stream ended with its response object")
                else:
                    usage = json.loads(r.read())["usage"]
                raw = seen.read_bytes()
                httpd.shutdown()
                httpd.server_close()
                engine.close()
        head = raw.split(b"\n", 1)[0].decode()                # GENT header; the body's own newlines stay intact
        nbytes = int([w for w in head.split()[2:] if "=" not in w][0])
        body = raw.split(b"\n", 1)[1][:nbytes]
        words = len(body.decode("utf-8").split())             # the engine's own prompt count
        self.assertEqual(usage["total_tokens"], words + usage["output_tokens"])
        return usage, words

    def test_the_response_usage_counts_the_prompt_as_the_engine_did(self):
        usage, words = self.run_one(stream=False)
        self.assertEqual(usage["input_tokens"], words, usage)

    def test_the_stream_response_usage_is_the_same_count(self):
        usage, words = self.run_one(stream=True)
        self.assertEqual(usage["input_tokens"], words, usage)


if __name__ == "__main__":
    unittest.main()
