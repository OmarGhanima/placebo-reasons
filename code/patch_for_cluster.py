"""Two changes to placebo.py, both logged: the judge reads one answer at a time, and fp16 is kept as on Kaggle's T4."""
import hashlib
s = open("placebo.py", encoding="utf-8").read()
if hashlib.sha256(s.encode()).hexdigest() == "dbc1706f1626c85b7a0523722d1f23ba2fcfbcab310f43f3fd06d4239cfc8693":
    open("placebo_original.py", "w", encoding="utf-8").write(s)
    for a, b in (("range(0, len(order), 12)", "range(0, len(order), 1)"), ("order[k:k + 12]", "order[k:k + 1]"),
                 ("return torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)", "return False  # fp16, as on Kaggle's T4")):
        assert s.count(a) == 1, a; s = s.replace(a, b)
    open("placebo.py", "w", encoding="utf-8").write(s)
assert "return False  # fp16" in s and "range(0, len(order), 1)" in s; print("patched: one answer at a time, fp16")
