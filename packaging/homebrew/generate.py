"""Generate a tap-ready formula from the exact release asset being uploaded."""
import hashlib
import re
import sys
from pathlib import Path

repo, tag, output = sys.argv[1:]
if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
    raise SystemExit("Expected owner/repo")
if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?", tag):
    raise SystemExit("Expected a version tag such as v2.0.0")
folder = Path(output)
archive = folder / f"glossub-{tag}-source.tar.gz"
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
template = Path(__file__).with_name("glossub.rb.in").read_text()
formula = (template.replace("@HOMEPAGE@", f"https://github.com/{repo}")
           .replace("@TAG@", tag).replace("@SHA256@", digest))
(folder / "glossub.rb").write_text(formula)
