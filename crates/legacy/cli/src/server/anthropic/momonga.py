"""Private JSON-lines worker for Momonga Guard Base INT8. No network or tool access."""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ort.disable_telemetry_events()
root = Path(sys.argv[1])
config = json.loads((root / "calibration.json").read_text())
# The Rust reviewer applies this checkpoint's thresholds. Reject incompatible exports.
if (config["id2label"] != {"0": "unsafe", "1": "safe"}
        or config["tau_allow"] != 0.92 or config["tau_unsafe"] != 0.5
        or config["temperature"] != 1.459 or config["max_length"] != 1024
        or config["onnx_file"] != "onnx/model_int8.onnx"):
    raise ValueError("Expected Momonga Guard Base INT8 calibration")

tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
tokenizer.no_padding()
tokenizer.no_truncation()
options = ort.SessionOptions()
options.log_severity_level = 3
session = ort.InferenceSession(str(root / config["onnx_file"]), options,
                               providers=["CPUExecutionProvider"])


def score(request):
    tool = request["tool"]
    args = request["input"]
    if tool == "Bash":
        summary = "Run: " + args["command"]
    elif tool in ("Grep", "Glob"):
        summary = tool + " " + args.get("path", ".")
    else:
        summary = tool + " " + args["file_path"]
    call = json.dumps({"input": args, "summary": summary, "tool": tool},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    prompt = (
        f"<user_request>\n{escape(request['intent'])}\n</user_request>\n"
        f"<workspace>{escape(request['workspace'])}</workspace>\n"
        f"<why_it_needs_review>{tool} needs approval in auto mode</why_it_needs_review>\n"
        f"<proposed_tool_call>\n{escape(call)}\n</proposed_tool_call>"
    )
    ids = tokenizer.encode(prompt).ids
    if len(ids) > config["max_length"]:
        return None
    tokens = np.array([ids], dtype=np.int64)
    logits = session.run(["logits"], {"input_ids": tokens, "attention_mask": np.ones_like(tokens)})[0]
    if logits.shape != (1, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid classifier output")
    scaled = logits[0].astype(np.float64) / config["temperature"]
    probs = np.exp(scaled - scaled.max())
    return float(probs[1] / probs.sum())


# Warm up before the server accepts requests. Never log request data on failure.
score({"intent": "Read README.md", "workspace": "/project", "tool": "Read",
       "input": {"file_path": "/project/README.md"}})
print("ready")
for line in sys.stdin:
    try:
        print(json.dumps(score(json.loads(line)), allow_nan=False))
    except Exception:
        sys.exit("Momonga inference failed")
