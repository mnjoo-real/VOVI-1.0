"""See both screens without requiring ESP32 hardware."""
from pathlib import Path
from .protocol import bitunpack_ssd1306
from .render import render_caption, render_emotion_direction

def main():
    here = Path(__file__).resolve().parent.parent / "preview"
    here.mkdir(exist_ok=True)
    a = bitunpack_ssd1306(render_caption("이 부분은 정말 중요합니다!", [{"text":"이 부분은 ", "weight":400}, {"text":"정말 중요합니다!", "weight":700}], True))
    b = bitunpack_ssd1306(render_emotion_direction("happiness", "RIGHT", -4.5))
    a.resize((512, 256), resample=0).save(here / "oled1_caption.png")
    b.resize((512, 256), resample=0).save(here / "oled2_emotion.png")
    print(f"Preview images saved to {here}")

if __name__ == "__main__":
    main()
