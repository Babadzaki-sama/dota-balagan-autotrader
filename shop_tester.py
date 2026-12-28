import tkinter as tk
from tkinter import ttk
from autotrader.shop import Offer, choose, purchase_for
from autotrader.catalog import suggestion

RECIPE = {"Неизвестно": None, "Есть": True, "Нет": False}


def main():
    root = tk.Tk()
    root.title("Магазин • локальный тест")
    box = ttk.Frame(root, padding=20)
    box.pack()
    ttk.Label(box, text="Выбор предложения", font=("Segoe UI", 16, "bold")).grid(row=0, columnspan=7, sticky="w")
    gold = tk.StringVar(value="1040")
    ttk.Label(box, text="Золото").grid(row=1, column=0, sticky="w")
    ttk.Entry(box, textvariable=gold, width=10).grid(row=1, column=1, sticky="w", pady=12)
    for j, title in enumerate(("Брать", "Название", "Всего", "Частей без свитка", "Есть у вас", "Обычный рецепт", "Решение")):
        ttk.Label(box, text=title).grid(row=2, column=j, sticky="w", padx=5)
    rows = []
    for i, data in enumerate((("Sange",2500,2), ("Mask of Madness",2050,2),
                              ("Armlet of Mordiggian",2388,3), ("Vanguard",1950,2)), 3):
        enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, variable=enabled).grid(row=i, column=0)
        fields = [tk.StringVar(value=v) for v in data]
        for j, field in enumerate(fields, 1):
            ttk.Entry(box, textvariable=field, width=24 if j == 1 else 10).grid(row=i, column=j, padx=5, pady=4, sticky="w")
        owned = tk.BooleanVar()
        ttk.Checkbutton(box, variable=owned).grid(row=i, column=4)
        mode = tk.StringVar(value="Неизвестно")
        ttk.Combobox(box, textvariable=mode, values=list(RECIPE), state="readonly", width=14).grid(row=i, column=5)
        label = ttk.Label(box, width=22)
        label.grid(row=i, column=6)
        rows.append((enabled, fields, owned, mode, label))
    result = ttk.Label(box, font=("Segoe UI", 11, "bold"))
    result.grid(row=7, columnspan=7, sticky="w", pady=12)

    def refresh(*_):
        offers = []
        for enabled, fields, owned, mode, _label in rows:
            name, price, count = (v.get().replace(" ", "") if j else v.get() for j,v in enumerate(fields))
            try:
                offers.append(Offer(name, int(price), int(count), enabled.get(), owned.get(), RECIPE[mode.get()]))
            except ValueError:
                offers.append(Offer(name, 0, 0, enabled.get()))
        try:
            balance = int(gold.get().replace(" ", ""))
            selected = choose(offers, balance)
        except ValueError:
            result.config(text="Проверьте баланс")
            for *_, label in rows:
                label.config(text="")
            return
        for i, (*_, label) in enumerate(rows):
            label.config(text="Выбран" if i == selected else offers[i].reason(balance))
        result.config(text="Нет доступных предложений" if selected is None else
                      f"Столбец {selected+1} • {offers[selected].name} • частей без свитка {offers[selected].parts}"
                      f" • {purchase_for(offers[selected].has_recipe).value}")

    def example():
        gold.set("4000")
        for row, data in zip(rows, (("Pipe of Insight",3975,3,"Есть",False), ("Phase Boots",0,3,"Нет",True),
                                    ("Consecrated Wraps",2088,3,"Есть",True), ("",0,0,"Неизвестно",False))):
            enabled, fields, owned, mode, _ = row
            enabled.set(bool(data[0]))
            owned.set(data[4])
            for field, value in zip(fields, data):
                field.set(value)
            mode.set(data[3])

    ttk.Button(box, text="Примеры со снимков", command=example).grid(row=1, column=2, columnspan=2)
    def lookup(fields, mode):
        count, scroll = suggestion(fields[0].get())
        fields[2].set(count if count is not None else "")
        mode.set({True: "Есть", False: "Нет", None: "Неизвестно"}[scroll])

    for enabled, fields, owned, mode, _ in rows:
        lookup(fields, mode)
        fields[0].trace_add("write", lambda *_, f=fields, m=mode: lookup(f, m))
        for var in [enabled, owned, mode, *fields]:
            var.trace_add("write", refresh)
    gold.trace_add("write", refresh)
    ttk.Label(box, text="Ручные данные • цена строго ниже баланса • сначала самый дешёвый").grid(row=8, columnspan=5, sticky="w")
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
