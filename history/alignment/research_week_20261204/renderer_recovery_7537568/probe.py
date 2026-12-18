import hashlib
import json
from pathlib import Path
from wand.image import Image
from wand.version import MAGICK_VERSION
with Image(width=2, height=2) as image:
    blob = image.make_blob(format='PNG')
with Image(blob=blob) as image:
    assert (image.width, image.height) == (2, 2)
libs = {Path(line.split()[-1]).resolve() for line in Path('/proc/self/maps').read_text().splitlines() if '/libMagick' in line}
assert len(libs) == 2 and all(path.is_relative_to(Path.cwd()/'alignment/env_overlay') for path in libs)
print(json.dumps({'version': MAGICK_VERSION,'roundtrip_png_bytes':len(blob),'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(libs)}},indent=2))
