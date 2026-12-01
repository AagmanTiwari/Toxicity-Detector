import secrets
from pathlib import Path
path=Path('.env')
if path.exists():raise SystemExit('.env already exists; left unchanged')
source=Path('.env.example').read_text()
source=source.replace('replace-with-unique-random-key-at-least-24-chars',secrets.token_urlsafe(32))
source=source.replace('replace-with-different-random-key-at-least-24-chars',secrets.token_urlsafe(32))
with path.open('x') as f:f.write(source)
path.chmod(0o600)
print('Created private .env with distinct random keys. Keys are not printed here.')
