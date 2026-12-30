"""Draw the app icon. Run once after changing it: python packaging/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((40, 40, 984, 984), 210, fill="#1F8A6B")
d.polygon([(230, 250), (230, 560), (490, 405)], fill="white")
for y, right in ((280, 800), (405, 800), (530, 800), (655, 800), (780, 610)):
    left = 560 if y < 600 else 230
    d.rounded_rectangle((left, y - 32, right, y + 32), 32, fill="white")
out = Path(__file__).parent.parent / "src" / "yt_digest" / "assets" / "icon.ico"
img.resize((256, 256), Image.LANCZOS).save(
    out, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)]
)
