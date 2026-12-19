@if exist "%~dp0.venv\Scripts\python.exe" ("%~dp0.venv\Scripts\python.exe" -X utf8 -x "%~f0") else if exist "%~dp0.venv313\Scripts\python.exe" ("%~dp0.venv313\Scripts\python.exe" -X utf8 -x "%~f0") else (echo Put this file next to the volley folder and the .venv folder. & pause) & exit /b
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
os.chdir(root)

def run(*args):
    print()
    return subprocess.run([sys.executable, "-m", "volley", *map(str, args)]).returncode == 0

def pick(prompt):
    try:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        window.attributes("-topmost", True)
        try:
            result = filedialog.askopenfilename(title=prompt)
            return Path(result) if result else None
        finally:
            window.destroy()
    except Exception:
        result = input(prompt + " — путь к файлу (Enter для отмены): ").strip().strip('"')
        return Path(result) if result else None

def output(prefix):
    base = root / "out"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix + "-", dir=base) as name:
        return Path(name)

def show(folder, video=None):
    if video and run("preview", video, folder, folder / "preview.mp4"):
        print("Размеченное видео:", folder / "preview.mp4")
    print("Результаты:", folder)
    if os.name == "nt":
        os.startfile(folder)

def main():
    if not (root / "volley" / "__main__.py").is_file():
        print("Положи этот файл в папку проекта рядом с папками volley, examples и models.")
        input("Enter для выхода")
        return
    print("VolleyLab / Python", sys.version.split()[0])
    while True:
        print("""
1. Проверить установку на готовом примере
2. Найти мяч на своём видео и посмотреть треки
3. Измерить скорость мяча на своём видео
4. Найти кандидатов на прыжки и посмотреть разметку
0. Выход
""")
        try:
            choice = input("Выбери пункт: ").strip()
            if choice == "0":
                return
            if choice == "1":
                folder = output("demo")
                if run("ball", "--tracks", "examples/demo_tracks.json", "--camera",
                       "examples/demo_camera.json", "--intervals", "examples/demo_intervals.json",
                       "--out", folder):
                    rows = json.loads((folder / "flights.json").read_text(encoding="utf-8"))
                    for row in rows:
                        speed = row["mean_kmh"]
                        print(f"Дуга {row['segment']}: {f'{speed} км/ч' if speed is not None else 'скорость не определена'}")
                    show(folder)
                continue
            if choice not in ("2", "3", "4"):
                continue
            if not all(shutil.which(exe) for exe in ("ffmpeg", "ffprobe")):
                print("Установи FFmpeg командой winget install --id Gyan.FFmpeg -e")
                print("После установки закрой этот файл и запусти его снова.")
                continue
            video = pick("Выбери видео")
            if video is None:
                continue
            if choice == "4":
                folder = output("jumps")
                if run("jumps", video, "--out", folder):
                    print("Кандидаты на прыжки записаны в jumps.json.")
                    show(folder, video)
                continue
            camera_args = []
            if choice == "3":
                print("1. Создать калибровку мышкой  2. Загрузить готовую  0. Назад")
                mode = input("Выбери пункт: ").strip()
                if mode == "1":
                    print("Enter использует стандартные ориентиры из examples/court.json.")
                    if input("Использовать свои координаты ориентиров? (д/Enter): ").lower() == "д":
                        layout = pick("Выбери JSON с координатами ориентиров")
                        if layout is None:
                            continue
                    else:
                        layout = Path("examples/court.json")
                        print("В шаблоне высота сетки 2,43 м, высота кончика антенны 3,23 м.")
                    frame = input("Номер кадра, где видны ориентиры (Enter — 0): ").strip() or "0"
                    work = output("camera")
                    work.mkdir()
                    points, camera = work / "points.json", work / "camera.json"
                    print("Кликай по указанным в терминале ориентирам. U отменяет клик. Enter завершает.")
                    if not run("points", video, layout, points, "--frame", frame):
                        continue
                    if not run("calibrate", points, camera):
                        continue
                    print("Калибровка:", camera)
                elif mode == "2":
                    camera = pick("Выбери camera.json для этого видео")
                    if camera is None:
                        continue
                else:
                    continue
                camera_args = ["--camera", camera]
            folder = output("ball")
            if run("ball", "--video", video, *camera_args, "--out", folder):
                show(folder, video)
        except (EOFError, KeyboardInterrupt):
            return
        except (OSError, ValueError, KeyError) as error:
            print("Ошибка:", error)

if __name__ == "__main__":
    main()
