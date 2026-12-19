"""Call the official generator and retain its actual output IDs for repeated n-grams."""

import sys, hashlib, json
from pathlib import Path

if __name__ == "__main__":
    import vllm, numpy as np
    from eval import generate as gen

    original = vllm.LLM.generate
    write = gen.write_text_atomic
    saved = []

    def record(self, *args, **kw):
        outputs = original(self, *args, **kw)
        saved.append(outputs)
        return outputs

    def export(path, content):
        if path.parent.name == "raw":
            rows = json.loads(content)
            outputs = saved.pop(0)
            ids = []
            for row, out in zip(rows, outputs, strict=True):
                assert len(out.outputs) == row["n"]
                for i, x in enumerate(out.outputs):
                    assert (
                        len(x.token_ids) == row["token_counts"][i]
                        and x.text == row["responses"][i]
                    )
                    ids.extend(x.token_ids)
            d = path.parent.parent / "token_ids"
            d.mkdir(exist_ok=True)
            tmp = d / (path.stem + ".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    ids=np.asarray(ids, dtype=np.int32),
                    sha256=hashlib.sha256(content.encode()).hexdigest(),
                )
            tmp.replace(d / (path.stem + ".npz"))
        return write(path, content)

    vllm.LLM.generate = record
    gen.write_text_atomic = export
    sys.exit(gen.main())
