import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

if __name__ == "__main__":
    from app.rag.chat import answer

    q = "What portion of total sales did analytics account for at PDF Solutions in 2024?"
    res = answer(q, owner_id="local")
    print("Status:", res.get("status"))
    print("Abstained:", res.get("abstained"))
    print("Answer:", res.get("answer"))
    print("Numeric validation:", res.get("numeric_claim_validation"))
    print("\nSources:")
    for i, s in enumerate(res.get("sources", []), 1):
        txt = s.get("supporting_text") or s.get("text", "")
        print(f"[{i}] {s.get('filename')} (len={len(txt)}): {txt[:100]}... Has 94%: {'94%' in txt}")

