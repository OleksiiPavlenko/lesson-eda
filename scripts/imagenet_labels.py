# scripts/imagenet_labels.py
# Список назв класів ImageNet-1k (1 000 штук).
# Щоб не тягти з інтернету, кладемо компактну версію у репозиторій.
# Джерело: torchvision datasets (взятий словник і зібраний в список)
# Якщо є свій labels.txt, можеш зчитати його з диска.
IMAGENET_CLASSES = [
    "tench", "goldfish", "great white shark", "tiger shark", "hammerhead",
    "electric ray", "stingray", "cock", "hen", "ostrich",
    # ...
    # ⚠️ СЮДИ встав повний список з 1000 елементів (щоб не громіздити відповідь,
    #     тримай файл labels окремо — я можу згенерувати для тебе готовий labels.py).
    # ...
]
