import tkinter as tk
from tkinter import ttk
from autotrader.inventory import CENTERS, route, simulate


def main():
    root = tk.Tk()
    root.title("Инвентарь • симулятор")
    box = ttk.Frame(root, padding=18)
    box.pack()
    ttk.Label(box, text="Маршрут по ячейкам", font=("Segoe UI", 16, "bold")).pack(anchor="w")
    controls = ttk.Frame(box)
    controls.pack(fill="x", pady=10)
    count = tk.StringVar(value="5")
    separate, fail = tk.BooleanVar(), tk.BooleanVar()
    ttk.Label(controls, text="Частей").pack(side="left")
    ttk.Combobox(controls, textvariable=count, state="readonly", width=3,
                 values=list(range(1, 7))).pack(side="left", padx=8)
    ttk.Checkbutton(controls, text="Нет обычного рецепта", variable=separate).pack(side="left")
    ttk.Checkbutton(controls, text="Сбой блокировки", variable=fail).pack(side="left", padx=8)
    extra = ttk.Frame(box)
    extra.pack(fill="x", pady=4)
    hidden, missing, unchanged = tk.BooleanVar(), tk.BooleanVar(), tk.BooleanVar()
    for text, var in (("Свиток ниже экрана", hidden), ("Не найден", missing), ("Столбец не сменился", unchanged)):
        ttk.Checkbutton(extra, text=text, variable=var).pack(side="left", padx=3)
    path = ttk.Label(box)
    path.pack(anchor="w")
    grid = tk.Canvas(box, width=540, height=326, bg="#111926", highlightthickness=0)
    grid.pack(pady=10)
    status = ttk.Label(box, font=("Segoe UI", 10, "bold"), wraplength=530)
    status.pack(anchor="w")
    buttons = ttk.Frame(box)
    buttons.pack(pady=10)
    frames, timer = [], None

    def draw(message, cursor, items):
        status.config(text=message)
        grid.delete("all")
        for i, (cx, cy) in CENTERS.items():
            x, y = 90 + (cx-1150)*2.75, 55 + (cy-962)*2.3
            color = "#20554e" if i in items else "#293650" if i < 7 else "#423658"
            grid.create_rectangle(x-81, y-45, x+81, y+45, fill=color,
                                  outline="#ffc653" if cursor == i else color, width=3)
            grid.create_text(x, y-23, text=f"{'Рюкзак' if i > 6 else 'Слот'} {i}", fill="#b7c6df")
            grid.create_text(x, y, text=items.get(i, "Свободно"), font=("Segoe UI",11,"bold"), fill="white")
            grid.create_text(x, y+24, text=f"{cx}, {cy}", fill="#b7c6df")
            if cursor == i:
                grid.create_polygon(x+52,y-15,x+54,y+10,x+60,y+5,x+66,y+17,x+71,y+14,
                                    x+65,y+2,x+76,y+1,fill="#ffc653",outline="#101010")

    def pause():
        nonlocal timer
        if timer is not None:
            root.after_cancel(timer)
            timer = None

    def reset(*_):
        pause()
        n = int(count.get())
        frames[:] = simulate(n, separate.get(), not fail.get(),
                             hidden=hidden.get() or missing.get(),
                             reveal=not missing.get(), changed=not unchanged.get())
        path.config(text="План продажи    " + " → ".join(map(str, route(n))))
        draw("Готово к запуску. Курсор виртуальный", None, {})

    def tick():
        nonlocal timer
        timer = None
        if frames:
            draw(*frames.pop(0))
            if frames:
                timer = root.after(850, tick)

    def start():
        if not frames:
            reset()
        if timer is None:
            tick()

    def step():
        pause()
        if frames:
            draw(*frames.pop(0))

    def visit():
        pause()
        frames[:] = [(f"Проверка центра ячейки {i}", i, {}) for i in CENTERS]
        path.config(text="Проверка девяти координат без покупок и продаж")
        tick()

    for label, action in (("Запуск", start), ("Шаг", step), ("Пауза F8", pause),
                          ("Сброс", reset), ("Обход 1–9", visit)):
        ttk.Button(buttons, text=label, command=action).pack(side="left", padx=3)
    count.trace_add("write", lambda *_: hidden.set(int(count.get()) > 4))
    for var in (count, separate, fail, hidden, missing, unchanged):
        var.trace_add("write", reset)
    hidden.set(int(count.get()) > 4)
    root.bind("<F8>", lambda _: pause())
    reset()
    root.mainloop()


if __name__ == "__main__":
    main()
