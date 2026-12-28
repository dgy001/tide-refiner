"""Rebuild the pinned, portable solver source archive from this checkout."""
from pathlib import Path
import hashlib
import io
import re
import zipfile
import sys

def build():
    base = Path(__file__).resolve().parent
    src = base / "solver"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for f in sorted(src.rglob('*')):
            if not f.is_file() or (f.suffix not in ('.py', '.hpp', '.cpp') and f.name not in ('ref', 'LICENSE')):
                continue
            x = zipfile.ZipInfo(f.relative_to(src).as_posix())
            x.create_system = 3
            x.external_attr = 0o100644 << 16
            z.writestr(x, f.read_bytes())
    payload = buf.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    backend = (base / 'vc3d-sentry' / 'backend.py').read_text(encoding='utf-8')
    pinned = re.search(r'^FIRST = "([a-f0-9]{64})"$', backend, re.M)[1]
    if digest != pinned:
        sys.exit(f'Unexpected solver digest {digest}. Use a clean checkout with LF line endings.')
    out = base / "Sentry-First-0.4-runtime.zip"
    if out.exists():
        if out.read_bytes() != payload:
            sys.exit('Another runtime is present. Choose a clean checkout.')
    else:
        with out.open('xb') as f:
            f.write(payload)
    print(digest, out.name)

if __name__ == '__main__':
    build()
