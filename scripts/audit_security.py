"""Static security and code quality audit script."""

import re
from pathlib import Path

patterns = {
    "hardcoded_secret": re.compile(r"""(?i)(api_key|secret_key|private_key|password|jwt_secret)\s*=\s*['"][a-zA-Z0-9_\-]{8,}['"]"""),
    "unsafe_eval": re.compile(r"\b(eval|exec)\s*\("),
    "command_injection": re.compile(r"subprocess\.(Popen|call|run|check_output)\s*\([^)]*shell\s*=\s*True"),
    "sql_raw_format": re.compile(r"""execute\s*\(\s*f['"]"""),
}

def scan():
    findings = []
    for p in Path("src").rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        for name, pat in patterns.items():
            for i, line in enumerate(text.splitlines()):
                if pat.search(line):
                    if "BaseModel" in line or "Field(" in line or "os.getenv" in line or "default=" in line:
                        continue
                    findings.append((str(p), i + 1, name, line.strip()[:100]))
    print(f"Total static security findings: {len(findings)}")
    for f in findings:
        print(f)

if __name__ == "__main__":
    scan()
