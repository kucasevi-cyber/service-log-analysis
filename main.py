import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_logs(filename):
    # Шаблон для поиска нужных данных в строках лог-файла
    pattern = re.compile(
        r"(.+?)\s+\|\s+([A-Z]+)\s+\|\s+service=(\w+)\s+\|\s+latency_ms=(\d+)\s+\|\s+status=(\w+)"
    )

    records = []
    broken_lines = 0

    try:
        # Читаю файл построчно и сразу извлекаю нужные значения
        with open(filename, "r", encoding="utf-8") as file:
            for line in file:

                match = pattern.match(line.strip())

                # Если строка не подходит под формат лога, считаю ее поврежденной
                if not match:
                    broken_lines += 1
                    continue

                timestamp, level, service, latency, status = match.groups()

                records.append({
                    "timestamp": timestamp,
                    "level": level,
                    "service": service,
                    "latency": int(latency),
                    "status": status
                })

    except FileNotFoundError:
        print("Файл не найден.")
        return None, 0

    # Перевожу данные в DataFrame
    df = pd.DataFrame(records)

    # Меняю формат времени для сортировки и построения графиков
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Сортирую записи по времени, чтобы видеть события в правильном порядке
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df, broken_lines



def calculate_statistics(df, broken_lines):

    print("\nОбщая информация")

    print(f"Всего записей: {len(df)}")
    print(f"Поврежденных строк: {broken_lines}")

    print("\nКоличество записей по сервисам:")
    print(df["service"].value_counts())

    print("\nРаспределение статусов:")
    print(df["status"].value_counts())

    # Считаю общий процент ошибок среди всех запросов
    error_percent = (df["status"] != "ok").mean() * 100

    print(f"\nПроцент ошибок: {error_percent:.2f}%")


def find_anomalies(df):

    anomalies = []

    # Проверяю каждый сервис отдельно, так как у разных сервисов разная нормальная задержка
    for service in df["service"].unique():

        service_df = df[df["service"] == service].copy()

        mean = service_df["latency"].mean()
        std = service_df["latency"].std()

        # Если разброса нет, искать аномалии бессмысленно
        if std == 0:
            continue

        # Считаю z-score, чтобы найти значения, которые сильно отличаются от нормы
        service_df["z_score"] = (service_df["latency"] - mean) / std

        # Значения > 3 стандартных отклонений считаю аномальными
        result = service_df[
            np.abs(service_df["z_score"]) > 3
        ]

        anomalies.append(result)

    # Объединяю найденные проблемы по всем сервисам
    if anomalies:
        return pd.concat(anomalies)

    return pd.DataFrame()



def plot_latency(df, anomalies):

    # Строю график изменения задержки сервисов во времени
    plt.figure(figsize=(14, 6))

    for service in df["service"].unique():

        service_df = df[df["service"] == service]

        plt.plot(
            service_df["timestamp"],
            service_df["latency"],
            label=service,
            alpha=0.7
        )

    # Выделяю найденные аномалии на графике
    if not anomalies.empty:

        plt.scatter(
            anomalies["timestamp"],
            anomalies["latency"],
            color="red",
            s=25,
            label="Аномалии"
        )

    plt.title("Задержка сервисов")
    plt.xlabel("Время")
    plt.ylabel("Latency (мс)")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    # Сохраняю график для дальнейшего просмотра
    plt.savefig("latency_plot.png")

    plt.show()



def plot_errors(df):

    # Оставляю только записи, где произошли ошибки
    errors = df[df["status"] != "ok"].copy()

    if errors.empty:
        print("\nОшибок не найдено.")
        return

    # Группирую ошибки по времени, чтобы увидеть проблемные периоды
    errors["hour"] = errors["timestamp"].dt.floor("h")

    error_stats = (
        errors
        .groupby("hour")
        .size()
    )

    plt.figure(figsize=(14, 5))

    # Строю график количества ошибок по времени
    plt.bar(
        error_stats.index.astype(str),
        error_stats.values
    )

    plt.xticks(rotation=45)

    plt.title("Количество ошибок")
    plt.xlabel("Время")
    plt.ylabel("Количество")

    plt.tight_layout()

    plt.savefig("errors_plot.png")

    plt.show()



def main():

    # загрузка логов--анализ данных--поиск аномалий--построение графиков
    df, broken_lines = read_logs("service_log.txt")

    if df is None:
        return

    calculate_statistics(df, broken_lines)

    # Ищу значения задержки, которые сильно отличаются от обычных
    anomalies = find_anomalies(df)

    print("\nАномалии")

    if anomalies.empty:
        print("Аномалии не обнаружены.")

    else:
        print(f"Найдено аномалий: {len(anomalies)}")
        print(
            anomalies[
                [
                    "timestamp",
                    "service",
                    "latency",
                    "z_score"
                ]
            ].head(10)
        )

    # Строю графики
    plot_latency(df, anomalies)

    plot_errors(df)

    print("\nАнализ завершен.")



# Запуск программы только при запуске этого файла напрямую
if __name__ == "__main__":
    main()