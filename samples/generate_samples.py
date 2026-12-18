"""Generate synthetic sample plate images for testing (PIL).

Creates a car-like scene (dark background, plate with border) plus a clean
plate close-up, for an Indian plate and a Bangladesh plate. These are
synthetic test images, not photos of real vehicles.
Run: python samples/generate_samples.py
"""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def plate_image(text_lines, width=900, height=300):
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, width - 9, height - 9], outline=(15, 23, 42),
                   width=10)
    y = 30
    for line, size in text_lines:
        f = font(size)
        box = draw.textbbox((0, 0), line, font=f)
        while box[2] - box[0] > width - 70 and size > 20:  # auto-fit
            size -= 6
            f = font(size)
            box = draw.textbbox((0, 0), line, font=f)
        draw.text(((width - (box[2] - box[0])) / 2, y), line,
                  fill=(15, 23, 42), font=f)
        y += size + 26
    return img


def scene(plate, path):
    img = Image.new("RGB", (1280, 800), (30, 41, 59))
    draw = ImageDraw.Draw(img)
    draw.rectangle([140, 120, 1140, 700], fill=(15, 23, 42))       # car body
    draw.rectangle([300, 170, 980, 380], fill=(51, 65, 85))         # windshield
    draw.ellipse([200, 430, 360, 520], fill=(254, 249, 195))        # headlights
    draw.ellipse([920, 430, 1080, 520], fill=(254, 249, 195))
    img.paste(plate.resize((620, 207)), (330, 470))
    img.save(path, quality=92)
    print("wrote", path)


def main():
    india = plate_image([("KA01MJ7284", 150)])
    india.save(os.path.join(HERE, "plate_india_KA01MJ7284.png"))
    scene(india, os.path.join(HERE, "car_india_KA01MJ7284.jpg"))

    bd = plate_image([("DHAKA METRO-GA", 92), ("11-1234", 130)])
    bd.save(os.path.join(HERE, "plate_bd_dhaka_metro_ga.png"))
    scene(bd, os.path.join(HERE, "car_bd_dhaka_metro_ga.jpg"))
    print("done")


if __name__ == "__main__":
    main()
