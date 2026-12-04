# تجهيز الجهاز

مونتاجي يحتاج:
- **ffmpeg**
- **Python 3.10 أو أحدث**، ومعه هالحزم:
```bash
python3 -m pip install numpy opencv-python uharfbuzz freetype-py openai-whisper yt-dlp
```

- **ماك:** ثبّت ffmpeg بـ `brew install ffmpeg`. الرندر يستخدم ترميز الجهاز `h264_videotoolbox` عشان يطلع نسخ المراجعة بسرعة.
- **ويندوز:** ثبّت ffmpeg بـ `winget install ffmpeg`.
  - شغّل الأمر بـ `python -m engine.cli` من داخل مجلد السكل.
  - ترميز `h264_videotoolbox` موجود بس في الماك، فلازم تستخدم `--final` حتى لنسخة المراجعة.

أول تفريغ ينزّل موديل وِسبر `turbo`، حجمه تقريباً 1.5GB، ومرة وحدة بس.
بعدها كل تفريغ ينحفظ في `~/.cache/montaji`، فإذا شغّلت نفس الفيديو مرة ثانية ما يعيد التفريغ.

الخطوط في `assets/fonts` كلها رخصتها مفتوحة (OFL).
موديل كشف الوجه في `assets/models` هو YuNet من OpenCV.
