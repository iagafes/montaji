"""Closing note shown in the chat after every finished reel."""
import random

AUTHOR = "عبدالله الغفيص"
HANDLE = "@agafes"
LINKS = [
    ("يوتيوب", "https://www.youtube.com/@agafes"),
    ("تيك توك", "https://www.tiktok.com/@agafes"),
    ("انستقرام", "https://www.instagram.com/agafes/"),
]

LINES = [
    "كل ريل تنشره يقرّبك خطوة من الصانع اللي تبي تكونه، كمّل ولا توقف 💪",
    "أول ريل صعب، والعاشر أسهل، والمية تصير فيه أسطورة. استمر 🚀",
    "الإبداع عضلة، وكل مونتاج تسويه يقوّيها أكثر ✨",
    "لا تنتظر الفكرة المثالية، انشر وتعلّم وطوّر 🎬",
    "جمهورك ينتظر اللي عندك. خلّ صوتك يوصل 🔥",
    "الاستمرار يغلب الموهبة. ريل اليوم أحسن من ريل أمس 👏",
]


def message(seed=None) -> str:
    rnd = random.Random(seed)
    links = " · ".join(f"[{n}]({u})" for n, u in LINKS)
    return (f"🎬 ريلك جاهز! {rnd.choice(LINES)}\n\n"
            f"مونتاجي من تطوير **{AUTHOR}** ({HANDLE}) — تابعه لشروحات مونتاج أكثر:\n{links}")
